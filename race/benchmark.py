import re
import json
import os
import sys
import random
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import pandas as pd
import argparse
import glob
from tqdm import tqdm
from .agent.CurationAgent import CurationAgent
from .agent.model import BaseModel, LocalModel, APIModel
from .playbook_utils import is_effectively_empty_playbook
from .prompts import DIRECT_GENERATOR_PROMPT
from .score import GDVScorer
from .train import build_messages_with_playbook


def create_playbook_prompt_section(playbook: str) -> str:
    """Format a non-empty playbook for the legacy direct-evaluation mode."""
    if is_effectively_empty_playbook(playbook):
        return ""
    return f"""

## PLAYBOOK (Accumulated Curation Experience)
The following is a dynamically-evolving set of strategies and common mistakes learned from previous curation attempts. Use these insights to improve your accuracy.
IMPORTANT: When you use a strategy or rule from the PLAYBOOK, you MUST explicitly record its ID (e.g., [rule-001]) in your reasoning trace.

{playbook}

--- END OF PLAYBOOK ---
"""

class EvaluationPipeline:
    """评估流程 - 负责数据加载、prompt构建和评测"""

    def __init__(self, csv_path: str, sop_dir: str, model: BaseModel = None,
                 task: str = "case_level_variants", construct_prompt_fn=None,
                 img_dir: str = None, content_base_dir: str = None,
                 use_llm_judge: bool = True,
                 input_type: str = "image",
                 playbook: str = None):
        self.task = task
        self.sop_dir = sop_dir
        self.model = model
        self.img_dir = img_dir
        self.content_base_dir = content_base_dir or "./GDVbench/documents/content"
        self.input_type = input_type  # 'image' or 'text'
        self.construct_prompt = construct_prompt_fn
        self.playbook = playbook  # RACE playbook text (None = disabled)

        self.df = pd.read_csv(csv_path)
        print(f"Loaded {len(self.df)} records from {csv_path}")

        # 初始化 GDVScorer 用于评分
        task_map = {
            'case_level_variants': 'variants',
            'case_level_segregation': 'segregation',
            'experimental_evidence': 'experiment'
        }
        scorer_task = task_map.get(task, 'variants')
        self.scorer = GDVScorer(
            task=scorer_task,
            results_path="",
            gt_path=csv_path,
            use_llm_judge=use_llm_judge
        )
        self.scorer.gt_df = self.df.copy()
        self.scorer._normalize_pmid()

        if 'PMID' not in self.df.columns:
            alt_names = ['Reference_PMID', 'Reference PMID', 'ReferencePMID', 'PMID ']
            found = next((name for name in alt_names if name in self.df.columns), None)
            if not found:
                found = next((name for name in self.df.columns
                             if name.replace(' ', '').lower() in ('pmid', 'reference_pmid', 'referencepmid')), None)

            if found:
                def _extract_pmid(val):
                    if pd.isna(val):
                        return None
                    s = str(val)
                    m = re.search(r'(\d+)', s)
                    return m.group(1) if m else s.strip()

                self.df['PMID'] = self.df[found].apply(_extract_pmid)
                print(f"Normalized PMID from column '{found}'")
            else:
                print("Warning: No PMID-like column found in CSV")

    def _construct_messages(self, gene: str, disease: str, moi: str, sop: str) -> List[Dict]:
        """Build the base prompt messages from the task prompt constructor."""
        if not self.construct_prompt:
            raise RuntimeError("No construct_prompt function provided")

        return self.construct_prompt(
            gene=gene,
            disease=disease,
            moi=moi,
            sop_version=sop,
            context="",
            config_dir=self.sop_dir
        )

    def build_messages(self, gene: str, disease: str, moi: str, sop: str) -> List[Dict]:
        """Build messages for direct-mode evaluation."""
        messages = self._construct_messages(gene=gene, disease=disease, moi=moi, sop=sop)

        # Direct mode keeps the legacy system-prompt playbook injection behavior.
        if self.playbook:
            playbook_section = create_playbook_prompt_section(self.playbook)
            if playbook_section:
                for msg in messages:
                    if msg['role'] == 'system':
                        msg['content'] = msg['content'] + playbook_section
                        break

        return messages

    def build_agent_messages(self, gene: str, disease: str, moi: str, sop: str) -> List[Dict]:
        """Build agent-mode messages that exactly match current race validation prompt layout."""
        if not self.playbook:
            return self._construct_messages(gene=gene, disease=disease, moi=moi, sop=sop)

        sample = {
            'Gene': gene,
            'Disease': disease,
            'MOI': moi,
            'SOP': sop,
        }
        return build_messages_with_playbook(
            construct_prompt_fn=self.construct_prompt,
            sample=sample,
            sop_dir=self.sop_dir,
            playbook=self.playbook,
            reflection="(empty)",
        )

    def get_images(self, doc_id: str) -> List[str]:
        """根据 doc_id 获取图片列表"""
        image_paths = []

        if self.content_base_dir:
            json_path = os.path.join(self.content_base_dir, doc_id, "hybrid_auto", f"{doc_id}_content_list.json")
            if os.path.exists(json_path):
                try:
                    with open(json_path, 'r', encoding='utf-8') as f:
                        content_list = json.load(f)

                    for item in content_list:
                        item_type = item.get('type')
                        if item_type in ('image', 'table'):
                            img_rel_path = item.get('img_path', '')
                            if img_rel_path:
                                img_abs_path = os.path.join(os.path.dirname(json_path), img_rel_path)
                                if os.path.exists(img_abs_path):
                                    image_paths.append(img_abs_path)
                except Exception as e:
                    print(f"Error reading {json_path}: {e}")

        if self.img_dir:
            img_path = os.path.join(self.img_dir, doc_id)
            if os.path.exists(img_path):
                images = sorted(glob.glob(os.path.join(img_path, "*.jpg")))
                if images:
                    return images

        return []

    def get_md_text(self, doc_id: str) -> str:
        """从 MinerU 解析的 .md 文件读取文章内容

        Args:
            doc_id: PMID of the article

        Returns:
            Markdown text content, or empty string if file not found
        """
        if not self.content_base_dir:
            return ""

        md_path = os.path.join(self.content_base_dir, doc_id, "hybrid_auto", f"{doc_id}.md")
        if not os.path.exists(md_path):
            return ""

        try:
            with open(md_path, 'r', encoding='utf-8') as f:
                return f.read().strip()
        except Exception as e:
            print(f"Error reading {md_path}: {e}")
            return ""

    def get_content_from_json(self, doc_id: str) -> str:
        """从 content_list.json 提取所有条目的文本内容"""
        if not self.content_base_dir:
            return ""

        json_path = os.path.join(self.content_base_dir, doc_id, "hybrid_auto", f"{doc_id}_content_list.json")
        if not os.path.exists(json_path):
            return ""

        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                content_list = json.load(f)

            text_parts = []
            for item in content_list:
                item_type = item.get('type')

                if item_type == 'text':
                    text = item.get('text', '').strip()
                    if text:
                        text_parts.append(text)
                elif item_type == 'image':
                    captions = item.get('image_caption', [])
                    if captions:
                        text_parts.append(f"[Image Caption]: {' '.join(captions)}")
                elif item_type == 'table':
                    table_body = item.get('table_body', '').strip()
                    if table_body:
                        text_parts.append(f"[Table]: {table_body}")
                    captions = item.get('table_caption', [])
                    if captions:
                        text_parts.append(f"[Table Caption]: {' '.join(captions)}")
                elif item_type in ('page_footnote', 'aside_text'):
                    text = item.get('text', '').strip()
                    if text:
                        text_parts.append(f"[{item_type.replace('_', ' ')}]: {text}")
                elif item_type == 'list':
                    items = item.get('list_item', [])
                    if items:
                        text_parts.append(f"[List]: {' '.join(items)}")
                elif item_type in ('header', 'footer'):
                    text = item.get('text', '').strip()
                    if text:
                        text_parts.append(f"[{item_type.capitalize()}]: {text}")

            return '\n'.join(text_parts)
        except Exception as e:
            print(f"Error reading {json_path}: {e}")
            return ""

    def score_result(self, gene: str, disease: str, doc_id: str, response: str,
                     row: Optional[pd.Series] = None) -> Dict:
        """对单条结果进行评分"""
        print(f"\n[DEBUG score_result] Gene={gene}, Disease={disease}, doc_id={doc_id}")

        score_result = {
            'score': 0.0,
            'details': [],
            'component_scores': {},
            'gt_data': [],
            'parse_failed': False,
            'score_status': 'unscored',
        }

        if not response:
            print(f"[DEBUG] Response is empty")
            if self.task == 'experimental_evidence':
                score_result['component_scores'] = {
                    'Experimental Category IoU': 0.0,
                    'Experimental Category Precision': 0.0,
                    'Experimental Category Recall': 0.0,
                }
                score_result['details'] = ['Empty response; core category metrics set to 0.0']
                score_result['score_status'] = 'empty_response_scored'
            else:
                score_result['details'] = ['Empty response']
                score_result['score_status'] = 'empty_response'
            return score_result

        prediction = self.scorer.extract_structure(response)
        print(f"[DEBUG] extract_structure result: {prediction}")

        if prediction is None:
            print(f"  Failed to parse JSON response.")
            score_result['parse_failed'] = True
            # Parse-failure policy: core metrics count as 0.0; points-like
            # metrics remain skipped (not added).
            if self.task == 'experimental_evidence':
                score_result['component_scores'] = {
                    'Experimental Category IoU': 0.0,
                    'Experimental Category Precision': 0.0,
                    'Experimental Category Recall': 0.0,
                }
                score_result['details'] = ['Failed to parse JSON response; core category metrics set to 0.0']
                score_result['score_status'] = 'parse_failed_scored'
            elif self.task == 'case_level_variants':
                score_result['component_scores'] = {
                    'variant_match_precision': 0.0,
                    'variant_match_recall': 0.0,
                    'variant_type_accuracy': 0.0,
                    'func_data_status': 0.0,
                    'denovo_status': 0.0,
                }
                score_result['details'] = ['Failed to parse JSON response; core variant metrics set to 0.0 (points metrics skipped)']
                score_result['score_status'] = 'parse_failed_scored'
            else:
                score_result['details'] = ['Failed to parse JSON response']
                score_result['score_status'] = 'parse_failed_unscored'
            return score_result

        gt_data = self.scorer.extract_gt_data(gene, disease, doc_id)
        print(f"[DEBUG] Found {len(gt_data) if gt_data else 0} GT records")

        if gt_data:
            print(f"\n[DEBUG] ========== GT Data ==========")
            for i, gt_item in enumerate(gt_data):
                print(f"[DEBUG] GT Record {i+1}:")
                for k, v in gt_item.items():
                    print(f"  {k}: {v}")
            print(f"[DEBUG] ================================\n")

        if not gt_data:
            print(f"[DEBUG] No GT data found")
            if self.task == 'experimental_evidence':
                score_result['component_scores'] = {
                    'Experimental Category IoU': 0.0,
                    'Experimental Category Precision': 0.0,
                    'Experimental Category Recall': 0.0,
                }
                score_result['details'] = ['No GT data found; core category metrics set to 0.0']
                score_result['score_status'] = 'no_gt_scored'
            else:
                score_result['details'] = ['No GT data found']
                score_result['score_status'] = 'no_gt'
            return score_result

        # Save GT data for debugging
        score_result['gt_data'] = gt_data

        try:
            if self.task == 'case_level_variants':
                result = self.scorer.score_variants(prediction, gt_data)
            elif self.task == 'case_level_segregation':
                result = self.scorer.score_segregation(prediction, gt_data)
            elif self.task == 'experimental_evidence':
                result = self.scorer.score_experiment(prediction, gt_data)
            else:
                result = {}
            # Merge scored results but keep gt_data
            score_result.update(result)
            score_result['gt_data'] = gt_data
            score_result['score_status'] = 'scored' if score_result.get('component_scores') else 'unscored'
        except Exception as e:
            print(f"[DEBUG] Scoring error: {e}")
            if self.task == 'experimental_evidence':
                score_result['component_scores'] = {
                    'Experimental Category IoU': 0.0,
                    'Experimental Category Precision': 0.0,
                    'Experimental Category Recall': 0.0,
                }
                score_result['details'] = [f"Invalid prediction structure during scoring; core category metrics set to 0.0 ({e})"]
                score_result['score_status'] = 'invalid_prediction_scored'
            elif self.task == 'case_level_variants':
                score_result['component_scores'] = {
                    'variant_match_precision': 0.0,
                    'variant_match_recall': 0.0,
                    'variant_type_accuracy': 0.0,
                    'func_data_status': 0.0,
                    'denovo_status': 0.0,
                }
                score_result['details'] = [f"Invalid prediction structure during scoring; core variant metrics set to 0.0 ({e})"]
                score_result['score_status'] = 'invalid_prediction_scored'
            else:
                import traceback
                traceback.print_exc()
                score_result['details'] = [f"Scoring error: {e}"]
                score_result['score_status'] = 'scoring_error'

        return score_result

    def _apply_score_result(self, result: Dict, score_result: Dict):
        """Merge a score_result payload into a stored benchmark result."""
        result['score'] = score_result.get('score', 0.0)
        result['scoring_details'] = score_result.get('details', [])
        result['component_scores'] = score_result.get('component_scores', {})
        result['gt_data'] = score_result.get('gt_data', [])
        result['parse_failed'] = score_result.get('parse_failed', False)
        result['score_status'] = score_result.get(
            'score_status',
            'scored' if result.get('component_scores') else 'unscored',
        )

    def _mark_result_unscored(self, result: Dict, score_status: str, details: List[str],
                              *, error: Optional[str] = None, parse_failed: bool = False):
        """Standardize unscored result payloads."""
        result['score'] = 0.0
        result['scoring_details'] = details
        result['component_scores'] = {}
        result['gt_data'] = []
        result['parse_failed'] = parse_failed
        result['score_status'] = score_status
        if self.task == 'experimental_evidence' and score_status == 'empty_response':
            result['component_scores'] = {
                'Experimental Category IoU': 0.0,
                'Experimental Category Precision': 0.0,
                'Experimental Category Recall': 0.0,
            }
            result['scoring_details'] = ['Empty response; core category metrics set to 0.0']
            result['score_status'] = 'empty_response_scored'
        if error is not None:
            result['error'] = error

    def _score_result_record(self, result: Dict) -> Dict[str, bool]:
        """Score a stored result dict in place, including pass@ trajectories."""
        gene = result.get('Gene', '')
        disease = result.get('Disease', '')
        pmid = str(result.get('PMID', ''))
        per_traj = result.get('pass_at_trajectories', []) if result.get('pass_at_k', 1) > 1 else []

        if not per_traj:
            if result.get('response') == '__API_CALL_FAILED__' or result.get('error') == 'api_call_failed':
                result['response'] = ''
                self._mark_result_unscored(
                    result,
                    'api_failed',
                    ['Skipped: API call failed after all retries'],
                    error='api_call_failed',
                )
                return {'api_failed': True, 'scored': False}

            if not result.get('response'):
                self._mark_result_unscored(result, 'empty_response', ['Empty response'])
                return {'api_failed': False, 'scored': bool(result.get('component_scores'))}

            score_result = self.score_result(
                gene=gene,
                disease=disease,
                doc_id=pmid,
                response=result.get('response', ''),
            )
            self._apply_score_result(result, score_result)
            return {'api_failed': False, 'scored': bool(result.get('component_scores'))}

        trajectory_scores = []
        metric_lists = {}
        gt_data_ref = []
        parse_failed_seen = False
        api_failed_count = 0
        any_nonempty_response = False

        for tr in per_traj:
            tid = tr.get('trajectory_id', 0)
            prefix = f"traj{tid}_"
            response = tr.get('response', '')
            result[f"{prefix}response"] = response

            if response == '__API_CALL_FAILED__' or tr.get('error') == 'api_call_failed':
                tr['response'] = ''
                self._mark_result_unscored(
                    tr,
                    'api_failed',
                    ['Skipped: API call failed after all retries'],
                    error='api_call_failed',
                )
                result[f"{prefix}score"] = 0.0
                api_failed_count += 1
                continue

            if not response:
                self._mark_result_unscored(tr, 'empty_response', ['Empty response'])
                result[f"{prefix}score"] = 0.0
                continue

            any_nonempty_response = True
            score_result = self.score_result(
                gene=gene,
                disease=disease,
                doc_id=pmid,
                response=response,
            )
            self._apply_score_result(tr, score_result)
            result[f"{prefix}score"] = tr['score']
            if tr.get('parse_failed'):
                parse_failed_seen = True

            if tr.get('component_scores'):
                trajectory_scores.append(tr['score'])
                if not gt_data_ref:
                    gt_data_ref = tr.get('gt_data', [])
                for metric, val in tr['component_scores'].items():
                    if val is not None:
                        metric_lists.setdefault(metric, []).append(val)
                        result[f"{prefix}{metric}"] = val

        result['pass_at_trajectories'] = per_traj
        result['scoring_details'] = [f"pass@{result.get('pass_at_k', len(per_traj))} sampled trajectories"]

        if metric_lists:
            result['score'] = sum(trajectory_scores) / len(trajectory_scores) if trajectory_scores else 0.0
            result['component_scores'] = {
                metric: sum(vals) / len(vals) for metric, vals in metric_lists.items() if vals
            }
            result['gt_data'] = gt_data_ref
            result['parse_failed'] = parse_failed_seen
            result['score_status'] = 'parse_failed_scored' if parse_failed_seen else 'scored'
            for metric, vals in metric_lists.items():
                if vals:
                    result[f"traj_mean_{metric}"] = sum(vals) / len(vals)
            return {'api_failed': False, 'scored': True}

        if api_failed_count == len(per_traj):
            self._mark_result_unscored(
                result,
                'api_failed',
                [f"pass@{result.get('pass_at_k', len(per_traj))} sampled trajectories"],
                error='api_call_failed',
            )
            return {'api_failed': True, 'scored': False}

        parse_status = 'parse_failed_unscored' if (any_nonempty_response or parse_failed_seen) else 'empty_response'
        self._mark_result_unscored(
            result,
            parse_status,
            [f"pass@{result.get('pass_at_k', len(per_traj))} sampled trajectories"],
            parse_failed=(parse_status == 'parse_failed_unscored'),
        )
        return {'api_failed': False, 'scored': bool(result.get('component_scores'))}

    def _build_evaluation_summary(self, results: List[Dict], total_inputs: int,
                                  skipped_resume: int = 0, verbose: bool = True,
                                  mode_label: str = "") -> Dict[str, Any]:
        """Aggregate final metrics from scored results and print a consistent summary."""
        component_accum: Dict[str, List[float]] = {}
        token_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
        scored_inputs = 0
        api_failed_count = 0
        parse_success_count = 0
        parse_fail_scored_count = 0
        parse_fail_unscored_count = 0
        invalid_prediction_scored_count = 0
        empty_response_count = 0
        empty_response_zeroed_count = 0
        no_gt_count = 0
        no_gt_zeroed_count = 0
        scoring_error_count = 0
        other_unscored_count = 0

        for result in results:
            usage = result.get('token_usage', {}) or {}
            for key in token_usage:
                token_usage[key] += usage.get(key, 0)

            component_scores = result.get('component_scores', {}) or {}
            score_status = result.get('score_status')
            parse_failed = bool(result.get('parse_failed', False))
            has_response = bool(result.get('response'))
            error = result.get('error')

            if component_scores:
                scored_inputs += 1
                if parse_failed or score_status == 'parse_failed_scored':
                    parse_fail_scored_count += 1
                elif score_status == 'invalid_prediction_scored':
                    invalid_prediction_scored_count += 1
                    parse_success_count += 1
                elif score_status == 'empty_response_scored':
                    empty_response_count += 1
                    empty_response_zeroed_count += 1
                elif score_status == 'no_gt_scored':
                    no_gt_count += 1
                    no_gt_zeroed_count += 1
                    parse_success_count += 1
                else:
                    parse_success_count += 1
                for metric, val in component_scores.items():
                    if val is not None:
                        component_accum.setdefault(metric, []).append(val)
                continue

            if error == 'api_call_failed' or score_status == 'api_failed':
                api_failed_count += 1
            elif score_status == 'no_gt':
                no_gt_count += 1
            elif score_status == 'scoring_error':
                scoring_error_count += 1
            elif score_status == 'empty_response' or not has_response:
                empty_response_count += 1
            elif parse_failed or score_status == 'parse_failed_unscored' or has_response:
                # Legacy results may not carry score_status/parse_failed; if they have
                # a response but no component scores, treat them as unscored parse failures.
                parse_fail_unscored_count += 1
            else:
                other_unscored_count += 1

        parse_fail_count = parse_fail_scored_count + parse_fail_unscored_count
        parse_attempted = parse_success_count + parse_fail_count
        parse_success_rate = parse_success_count / parse_attempted if parse_attempted > 0 else 0.0

        evaluation_summary = {
            'total_inputs': total_inputs,
            'scored_inputs': scored_inputs,
            'skipped_resume': skipped_resume,
            'skipped_api_failure': api_failed_count,
            'parse_success_count': parse_success_count,
            'parse_fail_count': parse_fail_count,
            'parse_fail_scored_count': parse_fail_scored_count,
            'parse_fail_unscored_count': parse_fail_unscored_count,
            'invalid_prediction_scored_count': invalid_prediction_scored_count,
            'empty_response_count': empty_response_count,
            'empty_response_zeroed_count': empty_response_zeroed_count,
            'no_gt_count': no_gt_count,
            'no_gt_zeroed_count': no_gt_zeroed_count,
            'scoring_error_count': scoring_error_count,
            'other_unscored_count': other_unscored_count,
            'parse_success_rate': round(parse_success_rate, 4),
            'metrics': {},
            'token_usage': token_usage,
        }

        if verbose:
            if skipped_resume > 0:
                print(f"\nSkipped {skipped_resume} already-completed inputs (resume)")
            if api_failed_count > 0:
                print(f"\n⚠️  {api_failed_count} inputs skipped due to API call failure (not scored)")
            if parse_fail_scored_count > 0:
                print(
                    f"\n⚠️  {parse_fail_scored_count} inputs had responses but failed JSON parsing "
                    f"(scored with zeroed core metrics)"
                )
            if invalid_prediction_scored_count > 0:
                print(
                    f"\n⚠️  {invalid_prediction_scored_count} inputs had JSON that parsed but did not match "
                    f"the expected schema (scored with zeroed core metrics)"
                )
            if parse_fail_unscored_count > 0:
                print(
                    f"\n⚠️  {parse_fail_unscored_count} inputs had responses but failed JSON parsing "
                    f"(still unscored)"
                )
            if empty_response_count > 0:
                if empty_response_zeroed_count == empty_response_count:
                    print(f"\n⚠️  {empty_response_count} inputs had empty responses and were scored with zeroed core metrics")
                elif empty_response_zeroed_count > 0:
                    print(
                        f"\n⚠️  {empty_response_zeroed_count} inputs had empty responses and were scored with zeroed core metrics; "
                        f"{empty_response_count - empty_response_zeroed_count} remained unscored"
                    )
            if no_gt_count > 0:
                if no_gt_zeroed_count == no_gt_count:
                    print(f"\n⚠️  {no_gt_count} inputs had no GT data and were scored with zeroed core metrics")
                elif no_gt_zeroed_count > 0:
                    print(
                        f"\n⚠️  {no_gt_zeroed_count} inputs had no GT data and were scored with zeroed core metrics; "
                        f"{no_gt_count - no_gt_zeroed_count} remained unscored"
                    )
                else:
                    print(f"\n⚠️  {no_gt_count} inputs could not be scored because no GT data was found")
            if scoring_error_count > 0:
                print(f"\n⚠️  {scoring_error_count} inputs hit scoring errors and remained unscored")
            if other_unscored_count > 0:
                print(f"\n⚠️  {other_unscored_count} inputs had responses but produced no metric scores")

            if scored_inputs > 0:
                summary_title = "EVALUATION SUMMARY"
                if mode_label:
                    summary_title = f"{summary_title} - {mode_label}"
                print(f"\n{'='*60}")
                print(f"{summary_title} ({scored_inputs}/{total_inputs} inputs scored, {api_failed_count} filtered)")
                print(f"  Parse success rate: {parse_success_rate:.1%} ({parse_success_count}/{parse_attempted})")
                print(f"{'='*60}")
                for metric, vals in component_accum.items():
                    avg_val = sum(vals) / len(vals)
                    label = "↓" if "mae" in metric.lower() else "↑"
                    print(f"  {metric}: {avg_val:.4f} {label}  (n={len(vals)})")
                    evaluation_summary['metrics'][metric] = round(avg_val, 6)
                print(f"{'='*60}")

            if token_usage['total_tokens'] > 0:
                print(f"\nTOKEN USAGE SUMMARY:")
                print(f"  Prompt tokens:     {token_usage['prompt_tokens']:,}")
                print(f"  Completion tokens: {token_usage['completion_tokens']:,}")
                print(f"  Total tokens:      {token_usage['total_tokens']:,}")
                if scored_inputs > 0:
                    avg_total = token_usage['total_tokens'] / scored_inputs
                    print(f"  Avg tokens/input:  {avg_total:,.0f}")

        for metric, vals in component_accum.items():
            evaluation_summary['metrics'][metric] = round(sum(vals) / len(vals), 6)

        return evaluation_summary

    def _save_result_realtime(self, output_file: str, result: Dict, is_first: bool):
        """实时保存单条结果到文件"""
        try:
            with open(output_file, 'a', encoding='utf-8') as f:
                if not is_first:
                    f.write(',\n')
                json.dump(result, f, indent=2, ensure_ascii=False)
                f.flush()
            print(f"  [Saved to {output_file}]")
        except Exception as e:
            print(f"  [Warning: Failed to save result: {e}]")

    def _get_unique_inputs(self) -> pd.DataFrame:
        """Extract unique inputs (Gene, Disease, MOI, PMID) from the dataframe.

        Returns a DataFrame with one row per unique input, keeping the first
        occurrence of each (Gene, Disease, MOI, PMID) 4-tuple.
        """
        key_cols = ['Gene', 'Disease', 'MOI', 'PMID']
        missing = [c for c in key_cols if c not in self.df.columns]
        if missing:
            print(f"Warning: Missing columns for input grouping: {missing}")
            return self.df

        # Keep first row per unique input (for SOP, etc.), but score against ALL GT rows
        inputs_df = self.df.drop_duplicates(subset=key_cols, keep='first').copy()
        return inputs_df

    def _make_input_key(self, row) -> str:
        """Create a string key for a unique input."""
        return f"{row.get('Gene', '')}|{row.get('Disease', '')}|{row.get('MOI', '')}|{row.get('PMID', '')}"

    def run_with_agent(self, agent: CurationAgent, num_samples: int = -1,
                       output_file: str = None, verbose: bool = True,
                       max_turns: int = 20, pmid_filter: str = None,
                       random_sample: int = -1, seed: int = 42,
                       resume: bool = False, batch_size: int = 1,
                       pass_at_k: int = 1) -> List[Dict]:
        """Run inference and evaluation using CurationAgent.

        Iterates per unique input (Gene, Disease, MOI, PMID), not per row.
        Each input is scored against ALL its GT rows.

        Args:
            agent: CurationAgent instance
            num_samples: Take first N unique inputs (-1 for all)
            output_file: Path to save JSON results
            verbose: Verbose output
            max_turns: Max reasoning turns for agent
            pmid_filter: Filter to a specific PMID
            random_sample: Randomly sample N unique inputs
            seed: Random seed for sampling
            resume: Resume from existing output file
            pass_at_k: Number of per-sample trajectories to sample (experimental, enabled when >1)
        """
        # --- Step 1: Get unique inputs ---
        inputs_df = self._get_unique_inputs()
        original_count = len(inputs_df)
        print(f"\nTotal unique inputs (Gene-Disease-MOI-PMID): {original_count}")

        # --- Step 2: PMID filter ---
        if pmid_filter:
            pmid_str = re.sub(r'\D', '', str(pmid_filter))  # extract digits
            inputs_df = inputs_df[inputs_df['PMID'].astype(str).str.contains(pmid_str)]
            print(f"Filtered by PMID '{pmid_filter}': {len(inputs_df)} inputs from {original_count}")
            if inputs_df.empty:
                print(f"Error: No inputs match PMID '{pmid_filter}'")
                return []

        # --- Step 3: Sampling ---
        if random_sample > 0:
            random.seed(seed)
            if random_sample < len(inputs_df):
                inputs_df = inputs_df.sample(n=random_sample, random_state=seed)
                print(f"Randomly sampled {random_sample} inputs (seed={seed})")
            else:
                print(f"Requested sample {random_sample} >= available {len(inputs_df)}, using all")
        elif num_samples > 0:
            inputs_df = inputs_df.head(num_samples)
            print(f"Using first {len(inputs_df)} inputs")
        else:
            print(f"Using all {len(inputs_df)} inputs")

        # --- Step 4: Resume support ---
        results = []
        completed_keys = set()

        if resume and output_file and os.path.exists(output_file):
            try:
                with open(output_file, 'r', encoding='utf-8') as f:
                    loaded = json.load(f)
                # Handle both old format (list) and new format (dict with 'results' key)
                if isinstance(loaded, dict) and 'results' in loaded:
                    results = loaded['results']
                elif isinstance(loaded, list):
                    results = loaded
                else:
                    results = []
                failed_keys = []
                for r in results:
                    key = self._make_input_key(r)
                    # Only mark as completed if result has a valid response
                    if r.get('response') and not r.get('error') and r.get('component_scores'):
                        completed_keys.add(key)
                    else:
                        failed_keys.append(key)
                if failed_keys:
                    # Remove failed results so they can be retried
                    results = [r for r in results if self._make_input_key(r) not in failed_keys]
                    print(f"Resuming: loaded {len(results)} completed, {len(failed_keys)} failed (will retry)")
                else:
                    print(f"Resuming: loaded {len(results)} completed inputs from {output_file}")
            except Exception as e:
                print(f"Warning: Failed to resume from {output_file}: {e}")
                results = []
                completed_keys = set()

        # --- Step 5: Run inference & evaluation ---
        total_count = len(inputs_df)
        # Per-component score accumulators: {metric_name: [scores]}
        component_accum = {}
        skipped = 0

        # Token usage accumulator
        total_token_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}

        # Accumulate scores from resumed results
        for r in results:
            comp = r.get('component_scores', {})
            if comp:
                for metric, val in comp.items():
                    if val is not None:
                        component_accum.setdefault(metric, []).append(val)
            usage = r.get('token_usage', {})
            for key in total_token_usage:
                total_token_usage[key] += usage.get(key, 0)

        # Determine effective verbose for per-sample processing
        batch_mode = batch_size > 1
        sample_verbose = verbose and not batch_mode
        pass_at_k = max(1, int(pass_at_k or 1))

        if batch_mode:
            print(f"\n  Batch mode: batch_size={batch_size}, suppressing per-sample agent output")
        if pass_at_k > 1:
            print(f"  Experimental pass@ enabled: pass@={pass_at_k}, per-sample parallel sampling at temperature=1.0")

        # --- Collect pending tasks ---
        pending_tasks = []
        for idx, (_, row) in enumerate(inputs_df.iterrows(), 1):
            input_key = self._make_input_key(row)
            if input_key in completed_keys:
                skipped += 1
                continue
            pending_tasks.append((idx, row))

        def _create_thread_agent(agent_template):
            """Create a new agent instance of the same type for parallel execution."""
            agent_cls = type(agent_template)
            kwargs = dict(
                model=self.model,
                content_base_dir=agent_template.content_base_dir,
                vlm_model=agent_template.vlm_model,
            )
            if hasattr(agent_template, 'img_dir'):
                kwargs['img_dir'] = agent_template.img_dir
            return agent_cls(**kwargs)

        def _run_agent_once(agent_inst, messages, pmid, run_verbose, temperature=None):
            """Run one agent trajectory, with backward-compatible temperature passing."""
            call_kwargs = {
                'messages': messages,
                'doc_id': pmid,
                'max_turns': max_turns,
                'verbose': run_verbose,
            }
            try:
                if temperature is not None:
                    try:
                        return agent_inst.run(**call_kwargs, temperature=temperature)
                    except TypeError:
                        return agent_inst.run(**call_kwargs)
                return agent_inst.run(**call_kwargs)
            except Exception as e:
                return {
                    'response': '',
                    'all_responses': [],
                    'trajectory': [],
                    'num_turns': 0,
                    'token_usage': {},
                    'error': str(e),
                }

        def _process_agent_sample(idx, row, agent_inst, sample_verbose):
            """Process a single agent sample. Returns result dict."""
            gene = row['Gene']
            disease = row['Disease']
            moi = str(row['MOI']) if pd.notna(row['MOI']) else "Unknown"
            pmid = str(row['PMID'])
            sop = str(row['SOP']) if pd.notna(row['SOP']) else "SOP11"
            input_key = self._make_input_key(row)

            if sample_verbose:
                if moi == "Unknown" or sop == "SOP11":
                    print(f"\n[{idx}/{total_count}] Gene={gene}, Disease={disease}, MOI={moi}, PMID={pmid}")
                    if pd.isna(row['MOI']):
                        print(f"  ⚠️  MOI is missing, using default: 'Unknown'")
                    if pd.isna(row['SOP']):
                        print(f"  ⚠️  SOP is missing, using default: 'SOP11'")
                else:
                    print(f"\n[{idx}/{total_count}] Gene={gene}, Disease={disease}, MOI={moi}, PMID={pmid}")

            messages = self.build_agent_messages(gene=gene, disease=disease, moi=moi, sop=sop)

            if pass_at_k <= 1:
                agent_result = _run_agent_once(agent_inst, messages, pmid, sample_verbose, temperature=None)
                if agent_result.get('error'):
                    print(f"Error running agent for {input_key}: {agent_result['error']}")

                return {
                    'PMID': row['PMID'], 'Gene': gene, 'Disease': disease,
                    'MOI': moi, 'SOP': sop,
                    'response': agent_result.get('response', ''),
                    'all_responses': agent_result.get('all_responses', []),
                    'trajectory': agent_result.get('trajectory', []),
                    'num_turns': agent_result.get('num_turns', 0),
                    'token_usage': agent_result.get('token_usage', {}),
                    'pass_at_k': 1,
                }

            per_traj = []
            max_workers = min(pass_at_k, 8)
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {}
                for traj_id in range(1, pass_at_k + 1):
                    traj_agent = _create_thread_agent(agent_inst)
                    future = executor.submit(
                        _run_agent_once,
                        traj_agent,
                        messages,
                        pmid,
                        False,
                        1.0,
                    )
                    futures[future] = traj_id

                for future in as_completed(futures):
                    traj_id = futures[future]
                    agent_result = future.result()
                    per_traj.append({
                        'trajectory_id': traj_id,
                        'temperature': 1.0,
                        'response': agent_result.get('response', ''),
                        'all_responses': agent_result.get('all_responses', []),
                        'trajectory': agent_result.get('trajectory', []),
                        'num_turns': agent_result.get('num_turns', 0),
                        'token_usage': agent_result.get('token_usage', {}),
                        'error': agent_result.get('error'),
                    })

            per_traj.sort(key=lambda x: x['trajectory_id'])

            total_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
            for tr in per_traj:
                usage = tr.get('token_usage', {})
                for k in total_usage:
                    total_usage[k] += usage.get(k, 0)

            first_traj = per_traj[0] if per_traj else {}
            return {
                'PMID': row['PMID'], 'Gene': gene, 'Disease': disease,
                'MOI': moi, 'SOP': sop,
                'response': first_traj.get('response', ''),
                'all_responses': first_traj.get('all_responses', []),
                'trajectory': first_traj.get('trajectory', []),
                'num_turns': first_traj.get('num_turns', 0),
                'token_usage': total_usage,
                'pass_at_k': pass_at_k,
                'pass_at_trajectories': per_traj,
            }

        # --- Main processing loop ---
        if batch_mode:
            # Batch mode: process in chunks using ThreadPoolExecutor
            # Each thread needs its own agent instance (they share the model but have independent state)
            pbar = tqdm(total=len(pending_tasks), desc="Evaluating (agent, batch)")
            i = 0
            while i < len(pending_tasks):
                batch = pending_tasks[i:i + batch_size]

                # Create per-thread agent instances sharing the same model
                thread_agents = [_create_thread_agent(agent) for _ in batch]

                with ThreadPoolExecutor(max_workers=batch_size) as executor:
                    futures = {}
                    for (bx, (task_idx, row)), thread_agent in zip(enumerate(batch), thread_agents):
                        future = executor.submit(_process_agent_sample, task_idx, row, thread_agent, False)
                        futures[future] = (task_idx, row)

                    for future in as_completed(futures):
                        task_idx, row = futures[future]
                        gene = row['Gene']
                        disease = row['Disease']
                        pmid = str(row['PMID'])

                        try:
                            result = future.result()
                        except Exception as e:
                            print(f"  [Batch] Error processing PMID {pmid}: {e}")
                            result = {
                                'PMID': pmid, 'Gene': gene, 'Disease': row.get('Disease', ''),
                                'MOI': str(row['MOI']) if pd.notna(row['MOI']) else 'Unknown',
                                'SOP': str(row['SOP']) if pd.notna(row['SOP']) else 'SOP11',
                                'response': '', 'error': str(e),
                                'score': 0.0, 'scoring_details': [f'Error: {e}'],
                                'component_scores': {},
                            }
                            results.append(result)
                            pbar.update(1)
                            continue

                        # Accumulate token usage
                        su = result.get('token_usage', {})
                        for key in total_token_usage:
                            total_token_usage[key] += su.get(key, 0)

                        self._score_result_record(result)
                        if result.get('component_scores'):
                            for metric, val in result.get('component_scores', {}).items():
                                if val is not None:
                                    component_accum.setdefault(metric, []).append(val)

                        results.append(result)

                        score_str = f"score={result.get('score', 0.0):.3f}" if 'score' in result else "no score"
                        turns_str = f"turns={result.get('num_turns', 0)}"
                        print(f"  [Batch] [{task_idx}/{total_count}] PMID={pmid} Gene={gene} -> {score_str} ({turns_str})")
                        pbar.update(1)

                # Save after each batch
                if output_file:
                    try:
                        with open(output_file, 'w', encoding='utf-8') as f:
                            json.dump(results, f, indent=2, ensure_ascii=False)
                    except Exception as e:
                        print(f"Warning: Failed to save to {output_file}: {e}")

                i += batch_size
            pbar.close()
        else:
            # Sequential mode (original behavior)
            for idx, row in tqdm(pending_tasks, desc="Evaluating"):
                result = _process_agent_sample(idx, row, agent, sample_verbose)

                su = result.get('token_usage', {})
                for key in total_token_usage:
                    total_token_usage[key] += su.get(key, 0)

                self._score_result_record(result)
                if result.get('error') == 'api_call_failed':
                    if sample_verbose:
                        print(f"  ⚠️  Skipped scoring (API call failed)")
                elif result.get('component_scores'):
                    for metric, val in result.get('component_scores', {}).items():
                        if val is not None:
                            component_accum.setdefault(metric, []).append(val)
                    if sample_verbose and result.get('component_scores'):
                        print(f"  Sub-task scores:")
                        for metric, val in result['component_scores'].items():
                            if val is not None:
                                avg_so_far = sum(component_accum[metric]) / len(component_accum[metric])
                                print(f"    {metric}: {val:.4f}  (running avg: {avg_so_far:.4f})")

                results.append(result)

                if output_file:
                    try:
                        with open(output_file, 'w', encoding='utf-8') as f:
                            json.dump(results, f, indent=2, ensure_ascii=False)
                    except Exception as e:
                        print(f"Warning: Failed to save to {output_file}: {e}")
        evaluation_summary = self._build_evaluation_summary(
            results,
            total_inputs=total_count,
            skipped_resume=skipped,
            verbose=True,
        )

        # --- Final save with metadata and evaluation_summary ---
        if output_file:
            output_data = {
                'metadata': {
                    'task': self.task,
                    'mode': 'agent',
                    'agent_class': type(agent).__name__,
                    'timestamp': datetime.now().strftime('%Y-%m-%dT%H:%M:%S'),
                    'total_inputs': total_count,
                    'pass_at_k': pass_at_k,
                },
                'results': results,
                'evaluation_summary': evaluation_summary
            }
            try:
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(output_data, f, indent=2, ensure_ascii=False)
                print(f"Results saved to {output_file}")
            except Exception as e:
                print(f"Warning: Failed to save to {output_file}: {e}")

        return results

    def run_direct(self, num_samples: int = -1,
                   output_file: str = None, verbose: bool = True,
                   pmid_filter: str = None,
                   random_sample: int = -1, seed: int = 42,
                   resume: bool = False, batch_size: int = 1) -> List[Dict]:
        """Run inference in direct mode: send entire PDF (as images) in one call.

        This serves as a baseline comparison against the agent approach.
        All PDF pages are converted to images and injected into the user message,
        then the model is called once to produce the structured output.
        """
        # --- Step 1: Get unique inputs ---
        inputs_df = self._get_unique_inputs()
        original_count = len(inputs_df)
        print(f"\nTotal unique inputs (Gene-Disease-MOI-PMID): {original_count}")

        # --- Step 2: PMID filter ---
        if pmid_filter:
            pmid_str = re.sub(r'\D', '', str(pmid_filter))
            inputs_df = inputs_df[inputs_df['PMID'].astype(str).str.contains(pmid_str)]
            print(f"Filtered by PMID '{pmid_filter}': {len(inputs_df)} inputs from {original_count}")
            if inputs_df.empty:
                print(f"Error: No inputs match PMID '{pmid_filter}'")
                return []

        # --- Step 3: Sampling ---
        if random_sample > 0:
            random.seed(seed)
            if random_sample < len(inputs_df):
                inputs_df = inputs_df.sample(n=random_sample, random_state=seed)
                print(f"Randomly sampled {random_sample} inputs (seed={seed})")
            else:
                print(f"Requested sample {random_sample} >= available {len(inputs_df)}, using all")
        elif num_samples > 0:
            inputs_df = inputs_df.head(num_samples)
            print(f"Using first {len(inputs_df)} inputs")
        else:
            print(f"Using all {len(inputs_df)} inputs")

        # --- Step 4: Resume support ---
        results = []
        completed_keys = set()

        if resume and output_file and os.path.exists(output_file):
            try:
                with open(output_file, 'r', encoding='utf-8') as f:
                    loaded = json.load(f)
                # Handle both old format (list) and new format (dict with 'results' key)
                if isinstance(loaded, dict) and 'results' in loaded:
                    results = loaded['results']
                elif isinstance(loaded, list):
                    results = loaded
                else:
                    results = []
                failed_keys = []
                for r in results:
                    key = self._make_input_key(r)
                    if r.get('response') and not r.get('error') and r.get('component_scores'):
                        completed_keys.add(key)
                    else:
                        failed_keys.append(key)
                if failed_keys:
                    results = [r for r in results if self._make_input_key(r) not in failed_keys]
                    print(f"Resuming: loaded {len(results)} completed, {len(failed_keys)} failed (will retry)")
                else:
                    print(f"Resuming: loaded {len(results)} completed inputs from {output_file}")
            except Exception as e:
                print(f"Warning: Failed to resume from {output_file}: {e}")
                results = []
                completed_keys = set()

        # --- Step 5: Run direct inference & evaluation ---
        total_count = len(inputs_df)
        component_accum = {}
        skipped = 0

        # Token usage accumulator
        total_token_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}

        # Accumulate scores from resumed results
        for r in results:
            comp = r.get('component_scores', {})
            if comp:
                for metric, val in comp.items():
                    if val is not None:
                        component_accum.setdefault(metric, []).append(val)
            usage = r.get('token_usage', {})
            for key in total_token_usage:
                total_token_usage[key] += usage.get(key, 0)

        # Determine effective verbose for per-sample processing
        batch_mode = batch_size > 1
        sample_verbose = verbose and not batch_mode

        if batch_mode:
            print(f"\n  Batch mode: batch_size={batch_size}, suppressing per-sample output")

        # --- Collect pending tasks ---
        pending_tasks = []
        for idx, (_, row) in enumerate(inputs_df.iterrows(), 1):
            input_key = self._make_input_key(row)
            if input_key in completed_keys:
                skipped += 1
                continue
            pending_tasks.append((idx, row))

        def _process_direct_sample(idx, row, sample_verbose):
            """Process a single direct sample. Returns (result_dict, error_type)."""
            gene = row['Gene']
            disease = row['Disease']
            moi = str(row['MOI']) if pd.notna(row['MOI']) else "Unknown"
            pmid = str(row['PMID'])
            sop = str(row['SOP']) if pd.notna(row['SOP']) else "SOP11"
            input_key = self._make_input_key(row)

            if sample_verbose:
                if moi == "Unknown" or sop == "SOP11":
                    print(f"\n[{idx}/{total_count}] Gene={gene}, Disease={disease}, MOI={moi}, PMID={pmid}")
                    if pd.isna(row['MOI']):
                        print(f"  ⚠️  MOI is missing, using default: 'Unknown'")
                    if pd.isna(row['SOP']):
                        print(f"  ⚠️  SOP is missing, using default: 'SOP11'")
                else:
                    print(f"\n[{idx}/{total_count}] Gene={gene}, Disease={disease}, MOI={moi}, PMID={pmid}")

            # 1. Build prompt messages
            messages = self.build_messages(gene=gene, disease=disease, moi=moi, sop=sop)

            # 2. Get content based on input_type
            if self.input_type == 'text':
                article_text = self.get_md_text(pmid)
                if not article_text:
                    article_text = self.get_content_from_json(pmid)
                if not article_text:
                    if sample_verbose:
                        print(f"  Warning: No text content found for PMID {pmid}, skipping")
                    return {
                        'PMID': pmid, 'Gene': gene, 'Disease': disease,
                        'MOI': moi, 'SOP': sop,
                        'response': '', 'error': 'No text content found',
                        'mode': 'direct', 'input_type': 'text',
                    }, 'skip'

                if sample_verbose:
                    print(f"  Injecting text ({len(article_text)} chars) into prompt...")
                
                if self.playbook:
                    # Use the same direct prompt format as the training evaluator.
                    # Re-build without system injection for the base question
                    raw_messages = self.construct_prompt(gene=gene, disease=disease, moi=moi, sop_version=sop, context="", config_dir=self.sop_dir)
                    question = '\n\n'.join([m.get('content', '') for m in raw_messages])
                    
                    prompt = DIRECT_GENERATOR_PROMPT.format(
                        playbook=self.playbook,
                        reflection="(empty)",
                        question=question,
                        context=article_text,
                    )
                    messages = [{"role": "user", "content": prompt}]
                else:
                    for msg in messages:
                        if msg['role'] == 'user':
                            prompt_text = msg['content'] if isinstance(msg['content'], str) else ''
                            msg['content'] = f"{prompt_text}\n\n--- Article Content ---\n\n{article_text}"
                            break
                num_content_items = len(article_text)
            else:
                image_paths = self.get_images(pmid)
                if not image_paths:
                    if sample_verbose:
                        print(f"  Warning: No images found for PMID {pmid}, skipping")
                    return {
                        'PMID': pmid, 'Gene': gene, 'Disease': disease,
                        'MOI': moi, 'SOP': sop,
                        'response': '', 'error': 'No images found',
                        'mode': 'direct', 'input_type': 'image',
                    }, 'skip'

                if sample_verbose:
                    print(f"  Injecting {len(image_paths)} page images into prompt...")
                for msg in messages:
                    if msg['role'] == 'user':
                        text_content = msg['content'] if isinstance(msg['content'], str) else ''
                        new_content = []
                        for img_path in image_paths:
                            new_content.append({'type': 'image', 'path': img_path})
                        new_content.append({'type': 'text', 'text': text_content})
                        msg['content'] = new_content
                        break
                num_content_items = len(image_paths)

            # 3. Model call
            try:
                if sample_verbose:
                    if self.input_type == 'text':
                        print(f"  Calling model (direct, text input, {num_content_items} chars)...")
                    else:
                        print(f"  Calling model (direct, {num_content_items} images)...")
                response = self.model.generate(messages)
                sample_usage = getattr(self.model, '_last_call_usage', None) or {}
                sample_usage = {
                    'prompt_tokens': sample_usage.get('prompt_tokens', 0),
                    'completion_tokens': sample_usage.get('completion_tokens', 0),
                    'total_tokens': sample_usage.get('total_tokens', 0),
                }
            except Exception as e:
                print(f"  Error calling model for {input_key}: {e}")
                response = ''
                sample_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}

            if response == '__API_CALL_FAILED__':
                if sample_verbose:
                    print(f"  ⚠️  Skipped scoring (API call failed)")
                return {
                    'PMID': pmid, 'Gene': gene, 'Disease': disease,
                    'MOI': moi, 'SOP': sop,
                    'response': '', 'error': 'api_call_failed',
                    'input_type': self.input_type, 'mode': 'direct',
                    'scoring_details': ['Skipped: API call failed after all retries'],
                    'component_scores': {},
                }, 'api_failed'

            if sample_verbose and response:
                print(f"  Response received ({len(response)} chars)")

            result = {
                'PMID': pmid, 'Gene': gene, 'Disease': disease,
                'MOI': moi, 'SOP': sop,
                'response': response or '',
                'input_type': self.input_type, 'mode': 'direct',
                'token_usage': sample_usage,
            }
            if self.input_type == 'text':
                result['text_length'] = num_content_items
            else:
                result['num_images'] = num_content_items

            return result, 'ok'

        # --- Main processing loop ---
        if batch_mode:
            # Batch mode: process in chunks using ThreadPoolExecutor
            pbar = tqdm(total=len(pending_tasks), desc="Evaluating (direct, batch)")
            i = 0
            while i < len(pending_tasks):
                batch = pending_tasks[i:i + batch_size]

                # Submit batch to thread pool
                with ThreadPoolExecutor(max_workers=batch_size) as executor:
                    futures = {}
                    for idx, row in batch:
                        future = executor.submit(_process_direct_sample, idx, row, False)
                        futures[future] = (idx, row)

                    for future in as_completed(futures):
                        idx, row = futures[future]
                        gene = row['Gene']
                        disease = row['Disease']
                        pmid = str(row['PMID'])

                        try:
                            result, error_type = future.result()
                        except Exception as e:
                            print(f"  [Batch] Error processing PMID {pmid}: {e}")
                            result = {
                                'PMID': pmid, 'Gene': gene, 'Disease': row.get('Disease', ''),
                                'MOI': str(row['MOI']) if pd.notna(row['MOI']) else 'Unknown',
                                'SOP': str(row['SOP']) if pd.notna(row['SOP']) else 'SOP11',
                                'response': '', 'error': str(e),
                                'mode': 'direct', 'input_type': self.input_type,
                                'score': 0.0, 'scoring_details': [f'Error: {e}'],
                                'component_scores': {},
                            }
                            results.append(result)
                            pbar.update(1)
                            continue

                        if error_type != 'skip':
                            self._score_result_record(result)
                            if result.get('component_scores'):
                                for metric, val in result['component_scores'].items():
                                    if val is not None:
                                        component_accum.setdefault(metric, []).append(val)

                        # Accumulate token usage
                        su = result.get('token_usage', {})
                        for key in total_token_usage:
                            total_token_usage[key] += su.get(key, 0)

                        results.append(result)

                        # Brief per-sample output
                        score_str = f"score={result.get('score', 0.0):.3f}" if 'score' in result else "no score"
                        print(f"  [Batch] [{idx}/{total_count}] PMID={pmid} Gene={gene} -> {score_str}")
                        pbar.update(1)

                # Save after each batch
                if output_file:
                    try:
                        with open(output_file, 'w', encoding='utf-8') as f:
                            json.dump(results, f, indent=2, ensure_ascii=False)
                    except Exception as e:
                        print(f"Warning: Failed to save to {output_file}: {e}")

                i += batch_size
            pbar.close()
        else:
            # Sequential mode (original behavior)
            for idx, row in tqdm(pending_tasks, desc="Evaluating (direct)"):
                gene = row['Gene']
                disease = row['Disease']
                pmid = str(row['PMID'])

                result, error_type = _process_direct_sample(idx, row, sample_verbose)

                if error_type == 'skip':
                    results.append(result)
                    continue

                self._score_result_record(result)
                if result.get('component_scores'):
                    for metric, val in result['component_scores'].items():
                        if val is not None:
                            component_accum.setdefault(metric, []).append(val)

                    if sample_verbose:
                        print(f"  Sub-task scores:")
                        for metric, val in result['component_scores'].items():
                            if val is not None:
                                avg_so_far = sum(component_accum[metric]) / len(component_accum[metric])
                                print(f"    {metric}: {val:.4f}  (running avg: {avg_so_far:.4f})")

                su = result.get('token_usage', {})
                for key in total_token_usage:
                    total_token_usage[key] += su.get(key, 0)

                results.append(result)

                if output_file:
                    try:
                        with open(output_file, 'w', encoding='utf-8') as f:
                            json.dump(results, f, indent=2, ensure_ascii=False)
                    except Exception as e:
                        print(f"Warning: Failed to save to {output_file}: {e}")
        evaluation_summary = self._build_evaluation_summary(
            results,
            total_inputs=total_count,
            skipped_resume=skipped,
            verbose=True,
            mode_label="DIRECT MODE",
        )

        # --- Final save with metadata and evaluation_summary ---
        if output_file:
            output_data = {
                'metadata': {
                    'task': self.task,
                    'mode': 'direct',
                    'input_type': self.input_type,
                    'timestamp': datetime.now().strftime('%Y-%m-%dT%H:%M:%S'),
                    'total_inputs': total_count,
                },
                'results': results,
                'evaluation_summary': evaluation_summary
            }
            try:
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(output_data, f, indent=2, ensure_ascii=False)
                print(f"Results saved to {output_file}")
            except Exception as e:
                print(f"Warning: Failed to save to {output_file}: {e}")

        return results


    def run_adhoc_direct(self, gene: str, disease: str, moi: str,
                         doc_id: str, sop: str = "SOP11",
                         output_file: str = None, verbose: bool = True) -> List[Dict]:
        """Run ad-hoc direct inference on a single input without CSV data.

        This is useful for testing inference on arbitrary image folders.
        No scoring is performed (no GT data).

        Args:
            gene: Gene name (e.g., 'KDM3B')
            disease: Disease name (e.g., 'Diets-Jongmans syndrome')
            moi: Mode of inheritance (e.g., 'AD')
            doc_id: Document identifier, used to locate images (e.g., 'KDM3B')
            sop: SOP version (default: 'SOP11')
            output_file: Path to save JSON results
            verbose: Verbose output
        """
        print(f"\n=== Ad-hoc Direct Inference ===")
        print(f"  Gene: {gene}")
        print(f"  Disease: {disease}")
        print(f"  MOI: {moi}")
        print(f"  Doc ID: {doc_id}")
        print(f"  SOP: {sop}")
        print(f"  Input type: {self.input_type}")

        # 1. Build prompt messages
        messages = self.build_messages(
            gene=gene, disease=disease, moi=moi, sop=sop
        )

        # 2. Get content based on input_type
        if self.input_type == 'text':
            article_text = self.get_md_text(doc_id)
            if not article_text:
                article_text = self.get_content_from_json(doc_id)
            if not article_text:
                print(f"  Error: No text content found for doc_id '{doc_id}'")
                return []

            if verbose:
                print(f"  Injecting text ({len(article_text)} chars) into prompt...")

            for msg in messages:
                if msg['role'] == 'user':
                    prompt_text = msg['content'] if isinstance(msg['content'], str) else ''
                    msg['content'] = f"{prompt_text}\n\n--- Article Content ---\n\n{article_text}"
                    break

            num_content_items = len(article_text)
        else:
            # Image mode
            image_paths = self.get_images(doc_id)
            if not image_paths:
                print(f"  Error: No images found for doc_id '{doc_id}'")
                print(f"  Searched in: {self.img_dir}/{doc_id}/")
                return []

            if verbose:
                print(f"  Found {len(image_paths)} images:")
                for p in image_paths:
                    print(f"    - {os.path.basename(p)}")

            for msg in messages:
                if msg['role'] == 'user':
                    text_content = msg['content'] if isinstance(msg['content'], str) else ''
                    new_content = []
                    for img_path in image_paths:
                        new_content.append({'type': 'image', 'path': img_path})
                    new_content.append({'type': 'text', 'text': text_content})
                    msg['content'] = new_content
                    break

            num_content_items = len(image_paths)

        # 3. Call model
        try:
            if verbose:
                if self.input_type == 'text':
                    print(f"  Calling model (ad-hoc direct, text input, {num_content_items} chars)...")
                else:
                    print(f"  Calling model (ad-hoc direct, {num_content_items} images)...")
            usage_before = self.model.get_usage()
            response = self.model.generate(messages)
            usage_after = self.model.get_usage()
            sample_usage = {
                'prompt_tokens': usage_after['prompt_tokens'] - usage_before['prompt_tokens'],
                'completion_tokens': usage_after['completion_tokens'] - usage_before['completion_tokens'],
                'total_tokens': usage_after['total_tokens'] - usage_before['total_tokens'],
            }
        except Exception as e:
            print(f"  Error calling model: {e}")
            response = ''
            sample_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}

        if response == '__API_CALL_FAILED__':
            print(f"  \u26a0\ufe0f  API call failed after all retries")
            response = ''

        # 4. Build result (no scoring for ad-hoc)
        result = {
            'PMID': doc_id,
            'Gene': gene,
            'Disease': disease,
            'MOI': moi,
            'SOP': sop,
            'response': response or '',
            'input_type': self.input_type,
            'mode': 'adhoc_direct',
            'token_usage': sample_usage,
        }
        if self.input_type == 'text':
            result['text_length'] = num_content_items
        else:
            result['num_images'] = num_content_items

        results = [result]

        if verbose and response:
            print(f"\n{'='*60}")
            print(f"RESPONSE ({len(response)} chars):")
            print(f"{'='*60}")
            print(response)
            print(f"{'='*60}")

        # Print token usage
        if sample_usage['total_tokens'] > 0:
            print(f"\nTOKEN USAGE:")
            print(f"  Prompt tokens:     {sample_usage['prompt_tokens']:,}")
            print(f"  Completion tokens: {sample_usage['completion_tokens']:,}")
            print(f"  Total tokens:      {sample_usage['total_tokens']:,}")

        # 5. Save
        if output_file:
            output_data = {
                'metadata': {
                    'task': self.task,
                    'mode': 'adhoc_direct',
                    'input_type': self.input_type,
                    'timestamp': datetime.now().strftime('%Y-%m-%dT%H:%M:%S'),
                    'gene': gene,
                    'disease': disease,
                    'moi': moi,
                    'doc_id': doc_id,
                },
                'results': results,
            }
            try:
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(output_data, f, indent=2, ensure_ascii=False)
                print(f"\nResults saved to {output_file}")
            except Exception as e:
                print(f"Warning: Failed to save to {output_file}: {e}")

        return results

    def evaluate_results(self, results: List[Dict], verbose: bool = True) -> List[Dict]:
        """对已有的结果进行评分"""
        scored_results = []

        for idx, result in enumerate(results, 1):
            print(f"\n[{idx}/{len(results)}] Scoring: PMID={result.get('PMID')}, Gene={result.get('Gene')}")
            result_copy = copy.deepcopy(result)
            self._score_result_record(result_copy)
            if verbose:
                if result_copy.get('component_scores'):
                    print(f"  Score: {result_copy.get('score', 0.0):.4f}")
                else:
                    print(f"  Status: {result_copy.get('score_status', 'unscored')}")
            scored_results.append(result_copy)

        return scored_results

    def rescore_results(self, results: List[Dict], verbose: bool = True,
                        mode_label: str = "RESCORE") -> Tuple[List[Dict], Dict[str, Any]]:
        """Re-score stored benchmark results and rebuild evaluation_summary."""
        scored_results = self.evaluate_results(results, verbose=verbose)
        evaluation_summary = self._build_evaluation_summary(
            scored_results,
            total_inputs=len(scored_results),
            skipped_resume=0,
            verbose=verbose,
            mode_label=mode_label,
        )
        return scored_results, evaluation_summary

    def rescore_results_file(self, results_path: str, output_file: Optional[str] = None,
                             verbose: bool = True) -> Tuple[List[Dict], Dict[str, Any]]:
        """Load an existing results JSON, recompute scores, and save updated summary."""
        payload = _load_results_payload(results_path)
        metadata = payload.get('metadata', {})
        results = payload.get('results', [])

        print(f"Loaded {len(results)} stored results from {results_path}")
        rescored_results, evaluation_summary = self.rescore_results(results, verbose=verbose)

        output_path = output_file or results_path
        output_data = {
            'metadata': {
                **metadata,
                'task': self.task,
                'timestamp': datetime.now().strftime('%Y-%m-%dT%H:%M:%S'),
                'rescore_source': results_path,
            },
            'results': rescored_results,
            'evaluation_summary': evaluation_summary,
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        print(f"Rescored results saved to {output_path}")
        return rescored_results, evaluation_summary


def _load_results_payload(results_path: str) -> Dict[str, Any]:
    """Load a benchmark results payload in either list or dict format."""
    with open(results_path, 'r', encoding='utf-8') as f:
        loaded = json.load(f)

    if isinstance(loaded, dict):
        return {
            'metadata': loaded.get('metadata', {}),
            'results': loaded.get('results', []),
            'evaluation_summary': loaded.get('evaluation_summary', {}),
        }
    if isinstance(loaded, list):
        return {'metadata': {}, 'results': loaded, 'evaluation_summary': {}}
    raise ValueError(f"Unsupported results format in {results_path}")


def _resolve_csv_path(task: str, dataset: str, base_data_dir: str = "./") -> str:
    """Resolve CSV path based on task and dataset level.

    Args:
        task: Task name (case_level_variants, case_level_segregation, experimental_evidence)
        dataset: Dataset level (full, small, nano, train, val, test)
        base_data_dir: Base directory for data files

    Returns:
        Resolved CSV path
    """
    # Map task name -> short name used in smallbench/nanobench
    task_to_basename = {
        'case_level_variants': 'variants',
        'case_level_segregation': 'segregation',
        'experimental_evidence': 'experiment',
    }
    basename = task_to_basename.get(task, 'variants')

    # Map task name -> short name used in data_splits/
    task_to_split_basename = {
        'case_level_variants': 'variants',
        'case_level_segregation': 'segregation',
        'experimental_evidence': 'experimental_evidence',
    }

    if dataset in ('train', 'val', 'test'):
        split_basename = task_to_split_basename.get(task, 'variants')
        if task == "experimental_evidence":
            filename = "validation.csv" if dataset == "val" else f"{dataset}.csv"
            return os.path.join(base_data_dir, "GDVbench", "data", filename)
        return os.path.join(base_data_dir, f"data_splits/{split_basename}_{dataset}.csv")
    elif dataset == 'small':
        return os.path.join(base_data_dir, f"smallbench/{basename}.csv")
    elif dataset == 'nano':
        return os.path.join(base_data_dir, f"nanobench/{basename}.csv")
    else:  # full
        if task == "case_level_segregation":
            return os.path.join(base_data_dir, "Genetic_Evidence/Case_Level_Segregation/Case_Level_Segregation.csv")
        elif task == "experimental_evidence":
            return os.path.join(base_data_dir, "GDVbench", "data", "test.csv")
        else:
            return os.path.join(base_data_dir, "Genetic_Evidence/Case_Level_Variants/Case_Level_Variants.csv")


def _resolve_sop_path(task: str, base_data_dir: str = "./") -> str:
    """Resolve SOP directory path based on task."""
    if task == "case_level_segregation":
        return os.path.join(base_data_dir, "Genetic_Evidence/Case_Level_Segregation/SOP")
    elif task == "experimental_evidence":
        return os.path.join(base_data_dir, "GDVbench", "sop")
    else:
        return os.path.join(base_data_dir, "Genetic_Evidence/Case_Level_Variants/SOP")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for benchmark evaluation."""
    parser = argparse.ArgumentParser(description='GDV Benchmark Evaluation')

    # --- Data & Dataset ---
    parser.add_argument("--dataset", type=str, choices=["full", "small", "nano", "train", "val", "test"],
                        default="nano",
                        help="Dataset level: 'full' (original CSVs), 'small' (smallbench/), 'nano' (nanobench/), "
                             "'train'/'val'/'test' (data_splits/ split CSVs)")
    parser.add_argument("--task", type=str, default="experimental_evidence",
                        help="Task name: case_level_variants, case_level_segregation, experimental_evidence")
    parser.add_argument("--img_dir", type=str, default="./GDVbench/documents/img",
                        help="Directory containing PubMed images")
    parser.add_argument("--content_base_dir", type=str, default="./GDVbench/documents/content",
                        help="Base directory containing PMID folders")
    parser.add_argument("--input_type", type=str, choices=["image", "text"],
                        default="image",
                        help="Input type for direct mode: 'image' (PDF pages) or 'text' (MinerU parsed markdown)")

    # --- Sampling & Filtering ---
    parser.add_argument("--pmid", type=str, default=None,
                        help="Filter to a specific PMID")
    parser.add_argument("--num_samples", type=int, default=-1,
                        help="Take first N unique inputs (-1 for all)")
    parser.add_argument("--sample", type=int, default=-1,
                        help="Randomly sample N unique inputs (use --seed for reproducibility)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for --sample (default: 42)")

    # --- Output & Resume ---
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON path (default: results/{task}_{model}_{dataset}.json)")
    parser.add_argument("--no_resume", action="store_true", default=False,
                        help="Force fresh start, overwriting existing output file (default: resume is ON)")
    parser.add_argument("--rescore", type=str, default=None,
                        help="Path to an existing results JSON file. When set, skip inference and "
                             "recompute scores/evaluation_summary from the stored responses.")

    # --- Model ---
    parser.add_argument("--model_type", type=str, choices=["api", "local"],
                        default="api", help="Model type: api or local")
    parser.add_argument("--model_name", type=str,
                        default="deepseek-chat",
                        help="Model name or path")
    parser.add_argument("--api_key", type=str, default=None, help="API key")
    parser.add_argument("--base_url", type=str, default=None, help="Custom API base URL")
    parser.add_argument("--max_retries", type=int, default=3, help="Max retries for API calls")
    parser.add_argument("--timeout", type=int, default=120, help="API timeout in seconds")
    parser.add_argument("--backend", type=str, choices=["transformers", "vllm"],
                        default="vllm", help="Backend for local model")
    parser.add_argument("--device", type=str, default="cuda", help="Device for local model")
    parser.add_argument("--max_new_tokens", type=int, default=4096, help="Max new tokens")

    # --- VLM model (for agent mode get_page tool) ---
    parser.add_argument("--vlm_model", type=str, default="qwen3-vl-plus",
                        help="VLM model name for get_page summarization (e.g., 'gpt-4o', 'qwen-vl'). "
                             "When set, the base --model_name can be a pure LLM.")
    parser.add_argument("--vlm_api_key", type=str, default=None,
                        help="API key for VLM model (defaults to auto-detect from env)")
    parser.add_argument("--vlm_base_url", type=str, default=None,
                        help="Custom API base URL for VLM model")

    # --- Mode ---
    parser.add_argument("--mode", type=str, choices=["agent", "direct"],
                        default="agent",
                        help="Inference mode: 'agent' (multi-turn tool-based) or "
                             "'direct' (single call with all images)")

    # --- Agent & Evaluation ---
    parser.add_argument("--max_turns", type=int, default=20, help="Max turns for agent")
    parser.add_argument("--pass@", "--pass_at_k", dest="pass_at_k", type=int, default=1,
                        help="Experimental per-sample pass@K sampling. Only enabled when K > 1")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size for parallel inference (default: 1 = sequential). "
                             "When >1, suppresses per-sample agent output and runs samples concurrently.")
    parser.add_argument("--verbose", action="store_true", default=False,
                        help="Verbose output")

    # --- LLM Judge ---
    parser.add_argument("--no_llm_judge", action="store_true", default=False,
                        help="Disable LLM-as-Judge, use exact match instead (default: LLM judge enabled)")

    # --- RACE Playbook ---
    parser.add_argument("--playbook", type=str, default=None,
                        help="Path to a frozen RACE playbook used to build training-aligned prompts at evaluation time. "
                             "Use a final_playbook.md produced by RACE training.")

    # --- Ad-hoc inference (bypass CSV) ---
    parser.add_argument("--gene", type=str, default=None,
                        help="Gene name for ad-hoc inference (bypasses CSV, e.g., 'KDM3B')")
    parser.add_argument("--disease", type=str, default=None,
                        help="Disease name for ad-hoc inference (e.g., 'Diets-Jongmans syndrome')")
    parser.add_argument("--moi_override", type=str, default=None,
                        help="Mode of inheritance for ad-hoc inference (e.g., 'AD')")
    parser.add_argument("--sop_version", type=str, default="SOP11",
                        help="SOP version for ad-hoc inference (default: SOP11)")

    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    # use_llm_judge defaults to True, --no_llm_judge disables it
    args.use_llm_judge = not args.no_llm_judge

    # resume defaults to True, --no_resume disables it
    args.resume = not args.no_resume

    # --- Check for ad-hoc mode ---
    adhoc_mode = args.gene is not None and args.disease is not None and args.moi_override is not None

    rescore_payload = None
    if args.rescore:
        if not os.path.exists(args.rescore):
            print(f"Error: rescore file not found: {args.rescore}")
            sys.exit(1)
        rescore_payload = _load_results_payload(args.rescore)
        rescore_task = rescore_payload.get('metadata', {}).get('task')
        if rescore_task and rescore_task != args.task:
            print(f"Using task from rescore file metadata: {rescore_task} (overriding --task {args.task})")
            args.task = rescore_task

    # --- Resolve paths ---
    base_data_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_sop = _resolve_sop_path(args.task, base_data_dir)

    if adhoc_mode:
        # Ad-hoc mode: CSV is optional, create a dummy one if not available
        default_csv = _resolve_csv_path(args.task, args.dataset, base_data_dir)
        if not os.path.exists(default_csv):
            # Create a minimal temp CSV for pipeline init
            import tempfile
            tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False)
            if args.task == 'experimental_evidence':
                tmp.write('Gene,Disease,UUID,Label,Experimental_Category,Reference_PMID,Explanation,Score_Status,Points,Default_Points,Reason_Changed,GENE ID,DISEASE ID,MOI,SOP,Pubmed OA\n')
            elif args.task == 'case_level_segregation':
                tmp.write('Gene,Disease,MOI,PMID,SOP\n')
            else:
                tmp.write('Gene,Disease,MOI,PMID,SOP\n')
            tmp.close()
            default_csv = tmp.name
    else:
        default_csv = _resolve_csv_path(args.task, args.dataset, base_data_dir)
        if not os.path.exists(default_csv):
            print(f"Error: CSV file not found: {default_csv}")
            sys.exit(1)

    # --- Auto output path ---
    if args.output is None and args.rescore:
        args.output = args.rescore
    elif args.output is None:
        model_short = os.path.basename(args.model_name).replace("/", "_")
        input_suffix = f"_{args.input_type}" if args.input_type != "image" else ""
        race_suffix = "_race" if args.playbook else ""
        args.output = f"./results/{args.task}_{model_short}_{args.dataset}_{args.mode}{input_suffix}{race_suffix}.json"
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    # --- Load RACE playbook ---
    playbook_text = None
    if args.playbook:
        if not os.path.exists(args.playbook):
            print(f"Error: Playbook file not found: {args.playbook}")
            sys.exit(1)
        with open(args.playbook, 'r', encoding='utf-8') as f:
            playbook_text = f.read()
        # Strip markdown title line (e.g., '# Final Playbook — experimental_evidence')
        lines = playbook_text.split('\n')
        if lines and lines[0].startswith('# '):
            playbook_text = '\n'.join(lines[1:]).strip()
        print(f"Loaded RACE playbook from {args.playbook} ({len(playbook_text)} chars)")

    print(f"=== GDV Benchmark Evaluation ===")
    print(f"  Task:    {args.task}")
    print(f"  Mode:    {'rescore' if args.rescore else args.mode}")
    print(f"  Input:   {args.input_type}")
    print(f"  Dataset: {args.dataset} -> {default_csv}")
    print(f"  Output:  {args.output}")
    print(f"  LLM Judge: {args.use_llm_judge}")
    if args.rescore:
        print(f"  Rescore: {args.rescore}")
    else:
        print(f"  Model:   {args.model_name} ({args.model_type})")
    if playbook_text:
        print(f"  RACE Playbook: {args.playbook}")
    if args.batch_size > 1:
        print(f"  Batch:   {args.batch_size} (parallel inference, agent output suppressed)")
    if args.pass_at_k > 1:
        print(f"  pass@:   {args.pass_at_k} (experimental per-sample parallel sampling, temperature=1.0)")
    construct_prompt_fn = None
    model = None
    vlm_model = None

    if not args.rescore:
        # --- Load prompt ---
        try:
            import importlib
            module_name = f"{args.task}_prompt" if not args.task.endswith("_prompt") else args.task
            module = importlib.import_module(f".prompt.{module_name}", package=__package__)
            construct_prompt_fn = getattr(module, 'construct_prompt')
        except Exception as e:
            print(f"Error loading prompt for task '{args.task}': {e}")
            raise

        # --- Create model ---
        if args.model_type == "api":
            model = APIModel(
                model_name=args.model_name,
                api_key=args.api_key,
                base_url=args.base_url,
                max_retries=args.max_retries,
                timeout=args.timeout
            )
        else:
            model = LocalModel(
                model_path=args.model_name,
                backend=args.backend,
                device=args.device,
                max_new_tokens=args.max_new_tokens
            )

        # --- Create VLM model (optional, for agent mode) ---
        if args.vlm_model:
            vlm_model = APIModel(
                model_name=args.vlm_model,
                api_key=args.vlm_api_key,
                base_url=args.vlm_base_url,
                max_retries=args.max_retries,
                timeout=args.timeout
            )
            print(f"  VLM:     {args.vlm_model} (for get_page summarization)")

    # --- Create Pipeline ---
    pipeline = EvaluationPipeline(
        csv_path=default_csv,
        sop_dir=default_sop,
        model=model,
        task=args.task,
        construct_prompt_fn=construct_prompt_fn,
        img_dir=args.img_dir,
        content_base_dir=args.content_base_dir,
        use_llm_judge=args.use_llm_judge,
        input_type=args.input_type,
        playbook=playbook_text,
    )

    # --- Run evaluation based on mode ---
    if args.rescore:
        print(f"\n>>> Re-scoring stored results without new inference <<<")
        results, _ = pipeline.rescore_results_file(
            results_path=args.rescore,
            output_file=args.output,
            verbose=args.verbose,
        )
    elif adhoc_mode and args.mode == 'direct':
        doc_id = args.pmid if args.pmid else args.gene  # use gene name as doc_id if no pmid
        print(f"\n>>> Running in AD-HOC DIRECT mode <<<")
        results = pipeline.run_adhoc_direct(
            gene=args.gene,
            disease=args.disease,
            moi=args.moi_override,
            doc_id=doc_id,
            sop=args.sop_version,
            output_file=args.output,
            verbose=args.verbose,
        )
    elif args.mode == 'direct':
        mode_desc = "text input from MinerU markdown" if args.input_type == 'text' else "all page images"
        print(f"\n>>> Running in DIRECT mode ({mode_desc}) <<<")
        results = pipeline.run_direct(
            num_samples=args.num_samples,
            output_file=args.output,
            verbose=args.verbose,
            pmid_filter=args.pmid,
            random_sample=args.sample,
            seed=args.seed,
            resume=args.resume,
            batch_size=args.batch_size,
        )
    else:
        print(f"\n>>> Running in AGENT mode (multi-turn tool-based reasoning) <<<")
        agent = CurationAgent(
            model=model,
            content_base_dir=args.content_base_dir,
            vlm_model=vlm_model
        )
        results = pipeline.run_with_agent(
            agent=agent,
            num_samples=args.num_samples,
            output_file=args.output,
            verbose=args.verbose,
            max_turns=args.max_turns,
            pmid_filter=args.pmid,
            random_sample=args.sample,
            seed=args.seed,
            resume=args.resume,
            batch_size=args.batch_size,
            pass_at_k=args.pass_at_k,
        )

    print(f"\nEvaluation completed! Processed {len(results)} inputs.")
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
