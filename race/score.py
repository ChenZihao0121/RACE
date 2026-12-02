import pandas as pd
import json
import argparse
import re
import sys
import os
import math
from typing import List, Dict, Any, Optional, Tuple


class LLMAsJudge:
    """使用 GPT-4o 作为评判模型来评估文本质量"""

    def __init__(self, model_name: str = "gpt-4.1", api_key: Optional[str] = None,
                 base_url: Optional[str] = None, max_retries: int = 3, timeout: int = 60):
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url or "https://api.openai.com/v1"
        self.max_retries = max_retries
        self.timeout = timeout

        if not self.api_key:
            self.api_key = os.getenv("OPENAI_API_KEY")

    def _call_api(self, messages: List[Dict]) -> Optional[str]:
        """调用 OpenAI API"""
        try:
            from openai import OpenAI
            client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout
            )

            response = client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.0,
                max_tokens=512
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"LLM-as-Judge API Error: {e}")
            return None

    def evaluate_explanation(self, gt_explanation: str, pred_explanation: str,
                             context: str = "") -> Tuple[float, str]:
        """
        评估预测的解释是否与 GT 正确

        Args:
            gt_explanation: Ground Truth 解释
            pred_explanation: 预测的解释
            context: 额外的上下文信息（如 Variant 信息等）

        Returns:
            (score, reasoning): 0 或 1 的分数和评判理由
        """
        if not gt_explanation:
            return 1.0, "gt empty"
        if not pred_explanation:
            return 0.0, "pred empty"

        prompt = f"""You are an expert evaluator for genetic variant interpretations.
Your task is to assess whether the predicted explanation is semantically consistent with the ground truth explanation.

## Evaluation Criteria:
Does the prediction convey the SAME essential information and clinical meaning as the ground truth?
- **YES (1)**: Prediction matches the key points and clinical interpretation of GT
- **NO (0)**: Prediction misses critical information or changes the clinical meaning

## Ground Truth:
{gt_explanation}

## Prediction:
{pred_explanation}

{'## Context:' + context if context else ''}

## Output Format:
Please respond with ONLY a JSON object (no markdown formatting):
{{
    "consistent": "YES" or "NO",
    "reasoning": "Brief explanation of your evaluation",
    "key_points_matched": ["list of matched key points"],
    "key_points_missing": ["list of missing or contradictory key points"]
}}
"""

        messages = [{"role": "user", "content": prompt}]
        response = self._call_api(messages)

        if not response:
            return 0.5, "API call failed"

        # 解析 JSON 响应
        try:
            # 清理可能的 markdown 代码块
            clean_response = response.strip()
            if clean_response.startswith("```"):
                clean_response = re.sub(r'^```[a-z]*\n', '', clean_response)
                clean_response = re.sub(r'\n```$', '', clean_response)
            clean_response = clean_response.strip()

            result = json.loads(clean_response)
            consistent = result.get("consistent", "NO").upper()
            score = 1.0 if consistent == "YES" else 0.0
            reasoning = result.get("reasoning", "")
            return score, reasoning
        except json.JSONDecodeError:
            # 尝试从文本中提取 YES/NO
            if '"YES"' in response or '"consistent": "YES"' in response or re.search(r'"consistent"\s*:\s*"YES"', response, re.I):
                return 1.0, "Extracted YES from text"
            elif '"NO"' in response or '"consistent": "NO"' in response or re.search(r'"consistent"\s*:\s*"NO"', response, re.I):
                return 0.0, "Extracted NO from text"
            return 0.5, f"Parse error: {response[:100]}"

    def evaluate_pair(self, gt_text: str, pred_text: str,
                      field_name: str = "explanation") -> float:
        """
        评估一对文本，返回标准化的 0-1 分数

        Args:
            gt_text: Ground Truth 文本
            pred_text: 预测文本
            field_name: 字段名称（用于日志）

        Returns:
            0-1 的分数
        """
        if not gt_text and not pred_text:
            return 1.0  # 两者都为空视为匹配
        if not gt_text or not pred_text:
            return 0.0  # 一个为空一个不为空

        score, _ = self.evaluate_explanation(gt_text, pred_text)
        return score

    def batch_evaluate(self, pairs: List[Tuple[str, str]],
                       field_name: str = "explanation") -> List[float]:
        """
        批量评估文本对

        Args:
            pairs: [(gt, pred), ...] 列表
            field_name: 字段名称

        Returns:
            分数列表
        """
        scores = []
        for i, (gt, pred) in enumerate(pairs):
            score = self.evaluate_pair(gt, pred, field_name)
            scores.append(score)
            if (i + 1) % 10 == 0:
                print(f"  Evaluated {i + 1}/{len(pairs)} {field_name} pairs...")
        return scores


class GDVScorer:
    def __init__(self, task: str, results_path: str, gt_path: str,
                 use_llm_judge: bool = False, judge_model: str = "gpt-4.1",
                 judge_api_key: Optional[str] = None):
        self.task = task
        self.results_path = results_path
        self.gt_path = gt_path
        self.results = []
        self.gt_df = pd.DataFrame()

        # LLM-as-Judge 配置
        self.use_llm_judge = use_llm_judge
        self.judge = None
        if use_llm_judge:
            print(f"Initializing LLM-as-Judge with model: {judge_model}")
            self.judge = LLMAsJudge(
                model_name=judge_model,
                api_key=judge_api_key
            )
        
        self.global_stats = {
            'variants': {
                'tp': 0, 'fp': 0, 'fn': 0,
                'type_matches': [],    # (gt_type, pred_type)
                'points_diffs': [],    # abs(gt - pred)
                'points_trends': [],   # 1 or 0 (Trend Match)
                'explanations': [],    # 1 or 0 (EM)
                'func_status': [],     # (gt_status, pred_status)
                'func_expl': [],       # 1 or 0 (EM for Yes cases)
                'denovo_status': [],   # (gt_status, pred_status)
                'denovo_conf': []      # (gt_conf, pred_conf for Yes cases)
            },
            'segregation': {
                'total_cases': 0, # Total number of cases (PMID entries)
                'single_record_count': 0, # Count of PMIDs where GT has exactly 1 family
                'multi_record_count': 0,  # Count of PMIDs where GT has > 1 family
                
                # Metrics for single-record cases (only collected if GT is single-record and Pred is single-record)
                'lod_score_diffs_single': [],      # abs(gt - pred) for MAE
                'affected_matches_single': [],     # 1 (match) or 0 (mismatch) for EM
                'lod_counted_pairs_single': [],    # List of (gt_status, pred_status)
                'seq_method_pairs_single': [],     # List of (gt_category, pred_category)
                
                # Metrics for multi-record cases (only collected if GT is multi-record)
                'family_recall_multi': [],               # List of recall scores for each multi-record GT case (PMID)
                
                # Metrics for overall (all GT families, matched with best pred or 'structure_mismatch')
                'lod_counted_pairs_overall': [],   # List of (gt_status, pred_status) for all GT families
                'seq_method_pairs_overall': [],    # List of (gt_category, pred_category) for all GT families where GT was 'yes'
            },
        }

    def load_data(self):
        """加载预测结果和Ground Truth"""
        if not os.path.exists(self.results_path):
            raise FileNotFoundError(f"Results file not found: {self.results_path}")
        if not os.path.exists(self.gt_path):
            raise FileNotFoundError(f"GT file not found: {self.gt_path}")

        print(f"Loading results from {self.results_path}...")
        with open(self.results_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Try parsing as JSON first (handles both old list and new dict format)
        try:
            loaded = json.loads(content)
            # Handle new format: {"metadata": ..., "results": [...], "evaluation_summary": ...}
            if isinstance(loaded, dict) and 'results' in loaded:
                self.results = loaded['results']
                print(f"  Loaded new-format file (metadata + results + evaluation_summary)")
            elif isinstance(loaded, list):
                self.results = loaded
            else:
                raise ValueError("Unexpected JSON structure")
        except (json.JSONDecodeError, ValueError) as e:
            print(f"Warning: Standard parse failed ({e}), trying recovery...")
            # 处理可能不完整的JSON（eval运行中可能只写到一半）
            content = content.rstrip().rstrip(',')
            if not content.strip().endswith(']'):
                content = content + ']'
            if not content.strip().startswith('['):
                content = '[' + content
            try:
                self.results = json.loads(content)
            except json.JSONDecodeError:
                print("Attempting line-by-line parsing...")
                self.results = []
                for line in content.strip().split('\n'):
                    line = line.strip()
                    if line.startswith('{') and line.endswith('}'):
                        try:
                            self.results.append(json.loads(line))
                        except:
                            pass
        
        print(f"Loading ground truth from {self.gt_path}...")
        self.gt_df = pd.read_csv(self.gt_path)
        
        print(f"GT DataFrame columns: {self.gt_df.columns.tolist()}")
        print(f"GT DataFrame shape: {self.gt_df.shape}")
        
        # 规范化PMID列,确保是字符串以便匹配
        self._normalize_pmid()

    def _normalize_pmid(self):
        """规范化GT中的PMID列"""
        # 查找PMID列名,处理可能的空格或大小写
        pmid_col = None
        for col in self.gt_df.columns:
            clean_col = col.replace(' ', '').lower()
            if clean_col in ('pmid', 'reference_pmid', 'referencepmid'):
                pmid_col = col
                break
        if pmid_col:
            # 提取第一个连续的数字序列作为 PMID,去掉前缀如 "PMID: " 或其它非数字字符
            # 匹配至少4位数字以避免匹配无意义短串
            self.gt_df['PMID_STR'] = (
                self.gt_df[pmid_col]
                .astype(str)
                .str.extract(r'(\d{4,})', expand=False)
                .fillna('')
                .str.strip()
            )
        else:
            print("Warning: Could not find PMID column in GT CSV. Matching might fail.")
            self.gt_df['PMID_STR'] = ""

    def extract_gt_data(self, gene: str, disease: str, pmid: str) -> Optional[List[Dict]]:
        """
        根据Gene, Disease, PMID匹配GT数据并提取所需字段
        
        Args:
            gene: 基因名称
            disease: 疾病名称
            pmid: PMID (仅数字)
            
        Returns:
            提取的GT数据列表,如果没有匹配则返回None
        """
        # 在GT中查找对应记录
        gt_subset = self.gt_df[
            (self.gt_df['Gene'] == gene) & 
            (self.gt_df['Disease'] == disease) &
            (self.gt_df['PMID_STR'] == pmid)
        ]
        
        if gt_subset.empty:
            return None
        
        # 根据任务类型提取不同字段
        extracted_data = []
        
        if self.task == 'experiment':
            extracted_data = self._extract_experiment_data(gt_subset)
        elif self.task == 'segregation':
            extracted_data = self._extract_segregation_data(gt_subset)
        elif self.task == 'variants':
            extracted_data = self._extract_variants_data(gt_subset)
        
        return extracted_data

    def _normalize_experiment_category(self, cat: str) -> str:
        """归一化 Experimental Category (13类 -> 11类)
        
        合并规则:
        - Protein interactions xxx (MI:xxxx) -> Protein Interaction
        - Expression A / Expression B -> Expression
        - Biochemical Function A / Biochemical Function B -> Biochemical Function
        """
        if not cat:
            return cat
        cat_lower = str(cat).lower().strip()
        if cat_lower.startswith('protein interactions'):
            return 'Protein Interaction'
        if cat_lower in ('expression a', 'expression b'):
            return 'Expression'
        if cat_lower in ('biochemical function a', 'biochemical function b'):
            return 'Biochemical Function'
        return cat

    def _extract_experiment_data(self, gt_subset: pd.DataFrame) -> List[Dict]:
        """
        提取Experiment任务的GT数据
        字段: Label, Experimental_Category, Explanation, Points, Default_Points, Reason_Changed
        """
        extracted = []
        for _, row in gt_subset.iterrows():
            cat = self._safe_get(row, 'Experimental_Category')
            # 归一化: 合并子类别 (16类 -> 11类)
            cat = self._normalize_experiment_category(cat)
            data = {
                'Label': self._safe_get(row, 'Label'),
                'Experimental_Category': cat,
                'Explanation': self._safe_get(row, 'Explanation'),
                'Points': self._safe_get(row, 'Points'),
                'Default_Points': self._safe_get(row, 'Default_Points'),
                'Reason_Changed': self._safe_get(row, 'Reason_Changed')
            }
            extracted.append(data)
        return extracted

    def _extract_segregation_data(self, gt_subset: pd.DataFrame) -> List[Dict]:
        """
        提取Segregation任务的GT数据
        字段: Family_Label, LOD_Score, LOD_Score_Counted, Sequencing_Method, Num_Affected
        """
        extracted = []
        for _, row in gt_subset.iterrows():
            data = {
                'Family_Label': self._safe_get(row, 'Family_Label'),
                'LOD_Score': self._safe_get(row, 'LOD_Score'),
                'LOD_Score_Counted': self._safe_get(row, 'LOD_Score_Counted'),
                'Sequencing_Method': self._safe_get(row, 'Sequencing_Method'),
                'Num_Affected': self._safe_get(row, 'Num_Affected')
            }
            extracted.append(data)
        return extracted

    def _extract_variants_data(self, gt_subset: pd.DataFrame) -> List[Dict]:
        """
        提取Variants任务的GT数据
        字段: Proband_Label, Variant, Variant_Type, Proband_Points, Default_Points,
              Explanation, Functional_Data, De_Novo
        """
        extracted = []
        for _, row in gt_subset.iterrows():
            data = {
                'Proband_Label': self._safe_get(row, 'Proband_Label'),
                'Variant': self._safe_get(row, 'Variant'),
                'Variant_Type': self._safe_get(row, 'Variant_Type'),
                'Proband_Points': self._safe_get(row, 'Proband_Points'),
                'Default_Points': self._safe_get(row, 'Default_Points'),
                'Explanation': self._safe_get(row, 'Explanation'),
                'Functional_Data': self._safe_get(row, 'Functional_Data'),
                'De_Novo': self._safe_get(row, 'De_Novo')
            }
            extracted.append(data)
        return extracted

    def _safe_get(self, row: pd.Series, column: str) -> Any:
        """
        安全地从DataFrame行中获取列值,处理可能的列名不存在情况
        """
        try:
            if column in row.index:
                value = row[column]
                # 处理NaN值
                if pd.isna(value):
                    return None
                return value
            else:
                print(f"Warning: Column '{column}' not found in GT data")
                return None
        except Exception as e:
            print(f"Error getting column '{column}': {e}")
            return None

    def extract_structure(self, response: str) -> Any:
        """从模型回复中提取结构化JSON"""
        if not response:
            return None

        content = response.strip()

        # 1. 优先提取最后一个完整 <answer> 块
        answer_matches = re.findall(r'<answer>(.*?)</answer>', response, re.DOTALL)
        if answer_matches:
            content = answer_matches[-1].strip()
        elif '<answer>' in response:
            # 兼容未闭合的 <answer> 标签，取最后一个 <answer> 之后的内容
            content = response.rsplit('<answer>', 1)[-1].strip()

        # 2. 尝试提取 markdown json 代码块 (可能在 <answer> 内部或外部)
        match_code = re.search(r'```json(.*?)```', content, re.DOTALL)
        if match_code:
            content = match_code.group(1).strip()

        # 3. 清理内容:移除BOM、特殊空白字符等
        content = content.encode('utf-8', errors='ignore').decode('utf-8')
        content = content.strip()
        content = re.sub(r'^\s*</?(think|reason)>\s*', '', content, flags=re.IGNORECASE)
        content = re.sub(r'^\s*</?(tool_call|tool_call_results?)>\s*', '', content, flags=re.IGNORECASE)
        content = content.strip()

        # 4. 修复常见的JSON格式错误
        content = re.sub(r':\s*(\d+\.?\d*)\((\d+\.?\d*)\)"', r': "\1(\2)"', content)

        def _try_parse(candidate: str) -> Any:
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                return None

        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            # Fallback 1: Find JSON array or object within mixed text
            # Handles cases where model outputs reasoning text before/after JSON
            json_match = re.search(r'(\[[\s\S]*\]|\{[\s\S]*\})\s*$', content)
            if json_match:
                result = _try_parse(json_match.group(1))
                if result is not None:
                    return result

            # Fallback 2: "Extra data" — use raw_decode to parse just the first JSON value
            if "Extra data" in e.msg:
                try:
                    decoder = json.JSONDecoder()
                    result, _ = decoder.raw_decode(content)
                    return result
                except json.JSONDecodeError:
                    pass

            # Fallback 3: find the first plausible JSON opener anywhere in the text
            for opener in ('[', '{'):
                start = content.find(opener)
                if start >= 0:
                    try:
                        decoder = json.JSONDecoder()
                        result, _ = decoder.raw_decode(content[start:])
                        return result
                    except json.JSONDecodeError:
                        continue

            # Fallback 3: 移除注释、处理单引号等
            try:
                lines = content.split('\n')
                cleaned_lines = [line.split('//')[0].split('#')[0].rstrip() for line in lines]
                cleaned_content = '\n'.join(cleaned_lines)
                result = _try_parse(cleaned_content)
                if result is not None:
                    return result
            except json.JSONDecodeError:
                # Fallback 4: try raw_decode on cleaned content
                try:
                    decoder = json.JSONDecoder()
                    result, _ = decoder.raw_decode(cleaned_content)
                    return result
                except json.JSONDecodeError:
                    pass

            print(f"JSON Decode Error at line {e.lineno}, col {e.colno}: {e.msg}")
            print(f"Content preview: {content[:150]}...")
            print("Failed to parse even after cleanup.")
            return None

    def evaluate(self):
        """主评估循环"""
        scores = []
        all_extractions = []  # 存储所有提取的GT数据用于调试
        all_component_scores = []

        print(f"\nStarting evaluation for task: {self.task}")

        for idx, item in enumerate(self.results):
            # 提取 Gene、Disease 和 PMID
            gene = item.get('Gene', '').strip() if isinstance(item.get('Gene', ''), str) else ''
            disease = item.get('Disease', '').strip() if isinstance(item.get('Disease', ''), str) else ''
            pmid_raw = item.get('PMID', '') or item.get('pmid', '')
            pmid = re.sub(r'\D', '', str(pmid_raw)).strip()

            if not gene or not disease or not pmid:
                print(f"[{idx}] Skipping entry: Missing Gene, Disease or PMID (Gene={gene}, Disease={disease}, PMID={pmid})")
                continue

            # 提取GT数据
            gt_data = self.extract_gt_data(gene, disease, pmid)

            if gt_data is None:
                print(f"[{idx}] Gene={gene}, Disease={disease}, PMID={pmid}: No matching GT found.")
                continue

            print(f"\n[{idx}] Gene={gene}, Disease={disease}, PMID={pmid}")
            print(f"  Found {len(gt_data)} GT records:")
            for i, record in enumerate(gt_data):
                print(f"  Record {i+1}: {record}")

            all_extractions.append({
                'Gene': gene,
                'Disease': disease,
                'PMID': pmid,
                'GT_Data': gt_data
            })

            # 提取预测结果
            response_str = item.get('response', '')
            prediction = self.extract_structure(response_str)

            if prediction is None:
                print(f"  Failed to parse JSON response.")
                scores.append(0.0)
                if self.task == 'variants':
                    all_component_scores.append({k: 0.0 for k in ['Variant', 'Variant Type', 'Points', 'Functional Data', 'De Novo']})
                continue

            # 根据任务类型调用评分函数
            try:
                if self.task == 'variants':
                    result = self.score_variants(prediction, gt_data)
                    if isinstance(result, dict):
                        item_score = result.get('score', 0.0)
                        all_extractions[-1]['scoring_details'] = result.get('details', [])
                        if 'component_scores' in result:
                            all_component_scores.append(result['component_scores'])
                    else:
                        item_score = result
                elif self.task == 'segregation':
                    result = self.score_segregation(prediction, gt_data)
                    if isinstance(result, dict):
                        item_score = result.get('score', 0.0)
                        all_extractions[-1]['scoring_details'] = result.get('details', [])
                        if 'component_scores' in result:
                            all_component_scores.append(result['component_scores'])
                    else:
                        item_score = result
                elif self.task == 'experiment':
                    result = self.score_experiment(prediction, gt_data)
                    if isinstance(result, dict):
                        item_score = result.get('score', 0.0)
                        all_extractions[-1]['scoring_details'] = result.get('details', [])
                        if 'component_scores' in result:
                            all_component_scores.append(result['component_scores'])
                    else:
                        item_score = result
                else:
                    print(f"Unknown task: {self.task}")
                    item_score = 0.0
            except Exception as e:
                print(f"  Error scoring: {e}")
                import traceback
                traceback.print_exc()
                item_score = 0.0

            scores.append(item_score)

        # 计算平均分
        if scores:
            avg_score = sum(scores) / len(scores)
            print(f"\n{'='*40}")
            print(f"Total Samples Processed: {len(scores)}")
            print(f"Average Score: {avg_score:.4f}")
            
            if self.task == 'variants':
                print("-" * 40)
                print(">>> Variants Task Metrics (6 Sub-tasks) <<<")
                stats = self.global_stats['variants']
                
                # Metric 1: Variant Match (IoU/Precision/Recall)
                tp, fp, fn = stats['tp'], stats['fp'], stats['fn']
                iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
                prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                print(f"1. Variant Match:")
                print(f"   - IoU: {iou:.4f}")
                print(f"   - Precision: {prec:.4f}")
                print(f"   - Recall: {rec:.4f}")

                # Metric 2: Variant Type
                f1_type = self._calculate_macro_f1(stats['type_matches'])
                print(f"2. Variant Type (Macro-F1): {f1_type:.4f}")
                
                # Metric 3: Points
                mae = sum(stats['points_diffs']) / len(stats['points_diffs']) if stats['points_diffs'] else 0.0
                trend_acc = sum(stats['points_trends']) / len(stats['points_trends']) if stats['points_trends'] else 0.0
                print(f"3. Proband Points:")
                print(f"   - MAE: {mae:.4f}")
                print(f"   - Trend Accuracy: {trend_acc:.4f}")
                
                # Metric 4: Explanation
                expl_metric = "LLM-as-Judge" if self.use_llm_judge else "EM"
                expl_em = sum(stats['explanations']) / len(stats['explanations']) if stats['explanations'] else 0.0
                print(f"4. Explanation ({expl_metric}): {expl_em:.4f}")

                # Metric 5: Functional Data
                f1_func = self._calculate_macro_f1(stats['func_status'])
                mcc_func = self._calculate_mcc(stats['func_status'], pos_label='yes')

                func_expl_metric = "LLM-as-Judge" if self.use_llm_judge else "EM"
                func_expl_em = sum(stats['func_expl']) / len(stats['func_expl']) if stats['func_expl'] else 0.0
                print(f"5. Functional Data:")
                print(f"   - Status Macro-F1: {f1_func:.4f}")
                print(f"   - Status MCC: {mcc_func:.4f}")
                print(f"   - Explanation {func_expl_metric} (on 'Yes'): {func_expl_em:.4f}")
                
                # Metric 6: De Novo
                f1_denovo = self._calculate_macro_f1(stats['denovo_status'])
                f1_conf = self._calculate_macro_f1(stats['denovo_conf'])
                print(f"6. De Novo:")
                print(f"   - Status Macro-F1: {f1_denovo:.4f}")
                print(f"   - Confirmation F1 (on 'Yes'): {f1_conf:.4f}")
            
            elif self.task == 'segregation':
                print("-" * 40)
                print(">>> Segregation Task Metrics <<<")
                stats = self.global_stats['segregation']
                
                total_cases = stats['total_cases']
                single_record_cases = stats['single_record_count']
                multi_record_cases = stats['multi_record_count']
                
                print(f"Total Cases: {total_cases}")
                print(f"  - Single-record cases: {single_record_cases}")
                print(f"  - Multi-record cases: {multi_record_cases}")
                
                print("\n=== Single-Record Cases Metrics ===")
                n_lod_single = len(stats['lod_score_diffs_single'])
                if n_lod_single > 0:
                    mae_lod = sum(stats['lod_score_diffs_single']) / n_lod_single
                    em_aff = sum(stats['affected_matches_single']) / n_lod_single
                    f1_counted_single = self._calculate_macro_f1(stats['lod_counted_pairs_single'])
                    f1_seq_single = self._calculate_macro_f1(stats['seq_method_pairs_single'])
                    
                    print(f"1. LOD Score (MAE): {mae_lod:.4f}")
                    print(f"2. Num Affected (EM): {em_aff:.4f}")
                    print(f"3. LOD Counted (Macro-F1): {f1_counted_single:.4f}")
                    print(f"4. Sequencing Method (Macro-F1, on Counted=Yes): {f1_seq_single:.4f}")
                else:
                    print("1. LOD Score (MAE): N/A")
                    print("2. Num Affected (EM): N/A")
                    print("3. LOD Counted (Macro-F1): N/A")
                    print("4. Sequencing Method (Macro-F1, on Counted=Yes): N/A")
                
                print("\n=== Multi-Record Cases Metrics ===")
                if multi_record_cases > 0:
                    avg_recall_multi = sum(stats['family_recall_multi']) / multi_record_cases
                    print(f"1. Family Completeness (Consistency): {avg_recall_multi:.4f}")
                else:
                    print("1. Family Completeness (Consistency): N/A")
                
                print("\n=== Overall Metrics (All Cases) ===")
                print("(LOD Counted and Sequencing Method are calculated only for single-record cases)")
                n_counted = len(stats['lod_counted_pairs_single'])
                n_seq = len(stats['seq_method_pairs_single'])
                f1_counted = self._calculate_macro_f1(stats['lod_counted_pairs_single'])
                f1_seq = self._calculate_macro_f1(stats['seq_method_pairs_single'])
                
                print(f"1. LOD Counted (Macro-F1): {f1_counted:.4f}")
                print(f"   Total pairs evaluated: {n_counted}")
                print(f"2. Sequencing Method (Macro-F1, on Counted=Yes): {f1_seq:.4f}")
                print(f"   Total pairs evaluated: {n_seq}")
            
            elif self.task == 'experiment':
                print("-" * 40)
                print(">>> Experiment Task Metrics <<<")
                
                if not all_component_scores:
                    print("No valid scores calculated.")
                else:
                    avg_scores = {}
                    for key in all_component_scores[0].keys():
                        avg_scores[key] = sum(d.get(key, 0) for d in all_component_scores) / len(all_component_scores)
                    
                    print("1. Experimental Category:")
                    print(f"   - IoU: {avg_scores.get('Experimental Category IoU', 0):.4f}")
                    print(f"   - Precision: {avg_scores.get('Experimental Category Precision', 0):.4f}")
                    print(f"   - Recall: {avg_scores.get('Experimental Category Recall', 0):.4f}")

                    expl_metric = "LLM" if self.use_llm_judge else "EM"
                    exp_key = f'Explanation ({expl_metric})'
                    print(f"\n2. Explanation ({expl_metric}): {avg_scores.get(exp_key, 0):.4f}")

                    print("\n3. Points (default points):")
                    print(f"   - MAE (Normalized): {avg_scores.get('Points (MAE Normalized)', 0):.4f}")
                    print(f"   - Trend Accuracy: {avg_scores.get('Points (Trend)', 0):.4f}")

                    reason_key = f'Reason Changed ({expl_metric})'
                    print(f"\n4. Reason Changed ({expl_metric}): {avg_scores.get(reason_key, 0):.4f}")
                    
        else:
            print("\nNo scores calculated.")

        # 保存提取的数据用于调试
        output_file = f"extracted_gt_{self.task}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_extractions, f, indent=2, ensure_ascii=False)
        print(f"\nExtracted GT data saved to: {output_file}")

    def score_variants(self, prediction: Any, gt_data: List[Dict]) -> dict:
        """评分 Variants 任务 (更新版)"""
        # 1. 数据展平与归一化
        pred_items = self._flatten_variants_prediction(prediction)

        gt_map = {} # {normalized_variant: [gt_item, ...]}
        for item in gt_data:
            norm_v = self._normalize_variant_str(item.get('Variant', ''))
            if norm_v: gt_map.setdefault(norm_v, []).append(item)

        pred_map = {}
        for item in pred_items:
            norm_v = self._normalize_variant_str(item.get('Variant', ''))
            if norm_v: pred_map.setdefault(norm_v, []).append(item)

        gt_vars = set(gt_map.keys())
        pred_vars = set(pred_map.keys())

        # 检测是否有重复的 variant（同一个 variant 在 GT 中出现多次）
        has_duplicate_gt = any(len(v) > 1 for v in gt_map.values())
        has_duplicate_pred = any(len(v) > 1 for v in pred_map.values())

        if has_duplicate_gt or has_duplicate_pred:
            # 对于有重复 variant 的情况，使用基于出现次数的 IoU 计算
            # 这意味着：如果 GT 有 2 个相同 variant，LLM 预测了 1 个，则 TP=1, FN=1
            tp = 0

            for var_key in gt_vars & pred_vars:
                gt_count = len(gt_map[var_key])
                pred_count = len(pred_map[var_key])
                # 该 variant 的匹配数量 = min(gt数量, pred数量)
                match_count = min(gt_count, pred_count)
                tp += match_count

            # FP = pred 中未被匹配的数量
            fp = 0
            for var_key in pred_vars:
                if var_key in gt_vars:
                    fp += len(pred_map[var_key]) - min(len(gt_map[var_key]), len(pred_map[var_key]))
                else:
                    fp += len(pred_map[var_key])

            # FN = GT 中未被匹配的数量
            fn = 0
            for var_key in gt_vars:
                if var_key in pred_vars:
                    fn += len(gt_map[var_key]) - min(len(gt_map[var_key]), len(pred_map[var_key]))
                else:
                    fn += len(gt_map[var_key])

            print(f"  NOTE: Duplicate variants detected. Using count-based IoU: TP={tp}, FP={fp}, FN={fn}")
        else:
            # 无重复情况，使用原来的基于种类的方式
            tp_vars = gt_vars.intersection(pred_vars)
            fp_vars = pred_vars - gt_vars
            fn_vars = gt_vars - pred_vars
            tp, fp, fn = len(tp_vars), len(fp_vars), len(fn_vars)
        
        # 更新全局计数 (Metric 1)
        self.global_stats['variants']['tp'] += tp
        self.global_stats['variants']['fp'] += fp
        self.global_stats['variants']['fn'] += fn

        # Calculate sample-level Precision and Recall
        sample_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        sample_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        # 收集该 Sample 各子任务的独立分数
        component_scores = {
            'variant_match_precision': sample_precision,
            'variant_match_recall': sample_recall,
        }

        # Per-variant sub-task accumulators
        type_matches = []
        points_maes = []
        trend_matches = []
        explanation_matches = []
        func_status_matches = []
        denovo_status_matches = []

        # 如果有重复 variant，跳过子任务评估（Type, Points, Explanation, Functional Data, De Novo）
        if has_duplicate_gt or has_duplicate_pred:
            print(f"  NOTE: Duplicate variants detected. Skipping sub-task evaluations (Metric 2-6).")
        else:
            # 遍历匹配的 Variants 计算 Metric 2-6
            for var_key in (gt_vars & pred_vars):
                gt_item = gt_map[var_key][0]
                pred_item = pred_map[var_key][0]

                # Metric 2: Variant Type (F1 prep)
                gt_type = str(gt_item.get('Variant_Type', '')).lower()
                pred_type = str(pred_item.get('Variant Type', '')).lower()
                self.global_stats['variants']['type_matches'].append((gt_type, pred_type))
                type_matches.append(1.0 if gt_type == pred_type else 0.0)

                # Metric 3: Points (MAE & Trend)
                g_pts, g_def = self._parse_points(str(gt_item.get('Proband_Points', '')), str(gt_item.get('Default_Points', '')))
                p_pts, p_def = self._parse_points(str(pred_item.get('Proband Points (default points)', '')))

                mae = abs(g_pts - p_pts)
                self.global_stats['variants']['points_diffs'].append(mae)
                points_maes.append(mae)

                # Trend: 1 if both > def, both < def, or both == def
                g_trend = 1 if g_pts > g_def else (-1 if g_pts < g_def else 0)
                p_trend = 1 if p_pts > p_def else (-1 if p_pts < p_def else 0)
                is_trend_match = 1.0 if g_trend == p_trend else 0.0
                self.global_stats['variants']['points_trends'].append(is_trend_match)
                trend_matches.append(is_trend_match)

                # Metric 4: Explanation (EM or LLM-as-Judge) - 只在 Trend 正确时评估
                if is_trend_match == 1.0:
                    g_exp = gt_item.get('Explanation', '')
                    p_exp = pred_item.get('Explanation', '')
                    if self.use_llm_judge and self.judge:
                        is_exp_match = self.judge.evaluate_pair(g_exp, p_exp, "explanation")
                    else:
                        is_exp_match = 1.0 if self._normalize_text(g_exp) == self._normalize_text(p_exp) else 0.0
                    self.global_stats['variants']['explanations'].append(is_exp_match)
                    explanation_matches.append(is_exp_match)
                # 如果 Trend 不正确，不评估 Explanation（避免无意义的比较）

                # Metric 5: Functional Data
                g_stat, g_expl = self._parse_complex_field(str(gt_item.get('Functional_Data', '')))
                p_stat, p_expl = self._parse_complex_field(str(pred_item.get('Functional Data (Explanation)', '')))
                self.global_stats['variants']['func_status'].append((g_stat, p_stat))
                func_status_matches.append(1.0 if g_stat == p_stat else 0.0)

                if g_stat == 'yes':
                    if self.use_llm_judge and self.judge:
                        is_func_exp_match = self.judge.evaluate_pair(g_expl, p_expl, "func_explanation")
                    else:
                        is_func_exp_match = 1.0 if self._normalize_text(g_expl) == self._normalize_text(p_expl) else 0.0
                    self.global_stats['variants']['func_expl'].append(is_func_exp_match)

                # Metric 6: De Novo
                g_d_stat, g_d_conf = self._parse_complex_field(str(gt_item.get('De_Novo', '')))
                p_d_stat, p_d_conf = self._parse_complex_field(str(pred_item.get('De Novo (paternity/maternity confirmed)', '')))
                self.global_stats['variants']['denovo_status'].append((g_d_stat, p_d_stat))
                denovo_status_matches.append(1.0 if g_d_stat == p_d_stat else 0.0)

                if g_d_stat == 'yes':
                    g_c = self._normalize_confirmation(g_d_conf)
                    p_c = self._normalize_confirmation(p_d_conf)
                    self.global_stats['variants']['denovo_conf'].append((g_c, p_c))

        # Build per-component averages for this sample
        def _avg(lst):
            return sum(lst) / len(lst) if lst else None

        component_scores['variant_type_accuracy'] = _avg(type_matches)
        component_scores['points_mae'] = _avg(points_maes)
        component_scores['points_trend'] = _avg(trend_matches)
        component_scores['explanation_em'] = _avg(explanation_matches)
        component_scores['func_data_status'] = _avg(func_status_matches)
        component_scores['denovo_status'] = _avg(denovo_status_matches)

        # Primary score: average of precision and recall
        sample_score = (sample_precision + sample_recall) / 2

        return {
            'score': sample_score,
            'component_scores': component_scores
        }
        
    def _normalize_variant_str(self, v_str: str) -> str:
        """归一化 Variant 字符串

        改进的匹配逻辑：
        - 优先提取 p. 的位置数字（通常只有一个，更精确）
        - 如果没有 p.，提取 c. 的位置数字
        - 如果没有 p. 但 GT 有 p. 而 pred 只有 c.（反之亦然），尝试交叉匹配
        """
        if not v_str: return ""
        s = str(v_str).lower().strip()

        # 提取 c. 部分
        c_match = re.search(r'(c\.[^:\s\(\)\[\],]+)', s)
        c_str = c_match.group(1) if c_match else ""

        # 提取 p. 部分 - 支持 p.xxx 或 p.(xxx) 两种格式
        # p.(xxx) 是 HGVS 推荐格式，括号内是变异氨基酸
        p_match = re.search(r'(p\([^)]+\)|p\.[^:\s,;]+)', s)
        p_str = p_match.group(1) if p_match else ""

        # 提取 m. 部分
        m_match = re.search(r'(m\.[^:\s\(\)\[\],]+)', s)
        m_str = m_match.group(1) if m_match else ""

        # 优先使用 p. 的位置数字
        if p_str:
            p_numbers = re.findall(r'(\d+)', p_str)
            if p_numbers:
                return '|'.join(p_numbers)

        # 如果没有 p.，使用 c. 的位置数字
        if c_str:
            c_numbers = re.findall(r'(\d+)', c_str)
            if c_numbers:
                return '|'.join(c_numbers)

        # 只有 m. 的情况
        if m_str:
            m_numbers = re.findall(r'(\d+)', m_str)
            if m_numbers:
                return '|'.join(m_numbers)

        return ""

    def match_variant(self, v1: str, v2: str) -> bool:
        """判断两个variant字符串是否匹配（支持c./p./m.交叉匹配）

        交叉匹配规则：
        - GT有p.和c.，pred只有p. → 用p.匹配
        - GT有p.和c.，pred只有c. → 用c.匹配
        - 只有一方有p. → 用p.匹配
        - 只有一方有c. → 用c.匹配
        """
        n1 = self._normalize_variant_str(v1)
        n2 = self._normalize_variant_str(v2)

        if n1 == n2 and n1 != "":
            return True

        # 如果直接匹配失败，尝试交叉匹配
        # 检查 v1 是否有 p. 和 c.，v2 是否只有其中一个
        s1 = str(v1).lower()
        s2 = str(v2).lower()

        c1 = re.search(r'c\.[^:\s\(\)\[\],]+', s1)
        p1 = re.search(r'(p\([^)]+\)|p\.[^:\s,;]+)', s1)
        c2 = re.search(r'c\.[^:\s\(\)\[\],]+', s2)
        p2 = re.search(r'(p\([^)]+\)|p\.[^:\s,;]+)', s2)

        # 尝试用 c. 数字匹配
        if c1 and c2:
            nums1 = re.findall(r'(\d+)', c1.group(0))
            nums2 = re.findall(r'(\d+)', c2.group(0))
            if nums1 == nums2 and nums1:
                return True

        # 尝试用 p. 数字匹配
        if p1 and p2:
            nums1 = re.findall(r'(\d+)', p1.group(0))
            nums2 = re.findall(r'(\d+)', p2.group(0))
            if nums1 == nums2 and nums1:
                return True

        return False

    def _normalize_text(self, text: str) -> str:
        """归一化文本用于 EM 比较"""
        if not text: return ""
        return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', '', str(text).lower().strip()))

    def _parse_points(self, val_str: str, def_str: str = "0") -> tuple:
        """解析分数: "1.5 (0.5)" -> (1.5, 0.5)"""
        def get_f(s): 
            m = re.search(r'(-?\d+(\.\d+)?)', str(s))
            return float(m.group(1)) if m else 0.0
        
        val_str = str(val_str)
        if '(' in val_str:
            parts = val_str.replace(')', '').split('(')
            return get_f(parts[0]), get_f(parts[1])
        return get_f(val_str), get_f(def_str)

    def _parse_complex_field(self, text: str) -> tuple:
        """解析 'Yes (Explanation)' 或 'Yes (paternity/maternity confirmed: No)' 格式 -> (status, explanation)"""
        s = str(text).strip()
        s_lower = s.lower()

        # 1. 解析主状态 (Yes/No)
        if 'yes' in s_lower and 'no' not in s_lower[:s_lower.find('yes')+3]:
            # 确保 "no" 不是在 "yes" 前面
            status = 'yes'
        elif 'no' in s_lower:
            status = 'no'
        else:
            status = 'unknown'

        # 2. 提取 explanation
        expl = ""

        # 情况1: 标准格式 "Yes (Explanation)"
        m_expl = re.search(r'\((.*?)\)', s)
        if m_expl:
            expl_content = m_expl.group(1)

            # 情况2: 处理 "paternity/maternity confirmed: No" 这种格式
            # 尝试提取 "paternity/maternity confirmed:" 或类似字段后面的值
            confirm_match = re.search(r'(?:paternity|maternity|confirmed)[:\s]+(\w+)', expl_content, re.I)
            if confirm_match:
                # 提取确认状态作为 explanation
                expl = confirm_match.group(1).lower()
            else:
                # 否则使用原始 explanation
                expl = expl_content
        else:
            # 没有括号时，尝试从文本中提取确认信息
            confirm_match = re.search(r'(?:paternity|maternity|confirmed)[:\s]+(\w+)', s, re.I)
            if confirm_match:
                expl = confirm_match.group(1).lower()

        return status, expl

    def _calculate_mcc(self, pairs: list, pos_label: str = 'yes') -> float:
        """
        计算 Matthews Correlation Coefficient (MCC)
        处理二分类逻辑: Positive (e.g. 'yes') vs Negative (Others)
        """
        if not pairs: return 0.0

        tp = sum(1 for g, p in pairs if g == pos_label and p == pos_label)
        tn = sum(1 for g, p in pairs if g != pos_label and p != pos_label)
        fp = sum(1 for g, p in pairs if g != pos_label and p == pos_label)
        fn = sum(1 for g, p in pairs if g == pos_label and p != pos_label)
        
        numerator = (tp * tn) - (fp * fn)
        denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        
        if denominator == 0:
            return 0.0
            
        return numerator / denominator

    def _normalize_confirmation(self, text: str) -> str:
        """De Novo 确认状态归一化"""
        if 'yes' in text.lower() or 'confirm' in text.lower(): return 'yes'
        if 'no' in text.lower(): return 'no'
        return 'unknown'

    def _calculate_macro_f1(self, pairs: list) -> float:
        """计算 Macro-F1"""
        if not pairs: return 0.0
        labels = set([p[0] for p in pairs] + [p[1] for p in pairs])
        f1_sum = 0.0
        for lab in labels:
            tp = sum(1 for g, p in pairs if g == lab and p == lab)
            fp = sum(1 for g, p in pairs if g != lab and p == lab)
            fn = sum(1 for g, p in pairs if g == lab and p != lab)
            if tp == 0: f1 = 0.0
            else:
                p, r = tp/(tp+fp), tp/(tp+fn)
                f1 = 2*p*r/(p+r)
            f1_sum += f1
        return f1_sum / len(labels)
    
    def _flatten_variants_prediction(self, prediction: Any) -> List[Dict]:
        """将预测结果扁平化为Variant列表"""
        flat_variants = []
        if isinstance(prediction, list):
            for item in prediction:
                if not isinstance(item, dict):
                    continue
                
                # 情况1: 扁平结构 (直接是Variant) - 优先匹配用户指定的标准结构
                if 'Variant' in item and 'Variants' not in item:
                    flat_variants.append(item)
                # 情况2: 嵌套结构 (Proband -> Variants) - 兼容旧格式
                elif 'Variants' in item and isinstance(item['Variants'], list):
                    for v in item['Variants']:
                        if isinstance(v, dict):
                            v_data = v.copy()
                            if 'Proband Label' in item:
                                v_data['Proband Label'] = item['Proband Label']
                            flat_variants.append(v_data)
        return flat_variants

    

    def score_segregation(self, prediction: Any, gt_data: List[Dict]) -> dict:
        """
        评分 Segregation 任务 (改进版)
        分两类情况:
        1. 单条记录样本 (len(gt_data)==1): 
           - LOD Score MAE
           - Num Affected EM
           - LOD Counted match
           - LOD Counted=Yes时的Seq Method match
        2. 多条记录样本 (len(gt_data)>1):
           - 评估是否找全家系 (Family Completeness)
        """
        self.global_stats['segregation']['total_cases'] += 1
        
        # 1. 展平预测数据
        pred_items = []
        if isinstance(prediction, list):
            pred_items = prediction
        elif isinstance(prediction, dict):
            pred_items = [prediction]
        
        # Component scores for this sample (None = not applicable / skipped)
        component_scores = {
            'lod_score_mae': None,
            'num_affected_em': None,
            'lod_counted_match': None,
            'seq_method_match': None,
            'family_completeness': None,
        }

        # 2. 判断是单条还是多条记录
        is_single_record = (len(gt_data) == 1)
        
        if is_single_record:
            # === 单条记录处理 ===
            self.global_stats['segregation']['single_record_count'] += 1
            
            # 只有当预测也为1条时才计算Single-Record的指标
            if len(pred_items) == 1:
                gt_single = gt_data[0]
                pred_single = pred_items[0]
                
                # Metric 1: LOD Score MAE
                g_lod = self._parse_float(gt_single.get('LOD_Score', 0))
                p_lod = self._parse_float(pred_single.get('LOD Score', pred_single.get('LOD score', 0)))
                lod_mae = abs(g_lod - p_lod)
                self.global_stats['segregation']['lod_score_diffs_single'].append(lod_mae)
                component_scores['lod_score_mae'] = lod_mae
                
                # Metric 2: Num Affected EM
                g_aff = self._parse_float(gt_single.get('Num_Affected', 0))
                p_aff = self._parse_float(pred_single.get('Affected', pred_single.get('Num Affected', 0)))
                is_match = 1 if abs(g_aff - p_aff) < 0.01 else 0
                self.global_stats['segregation']['affected_matches_single'].append(is_match)
                component_scores['num_affected_em'] = float(is_match)
                
                # Metric 3: LOD Counted match
                g_counted = self._parse_yes_no(gt_single.get('LOD_Score_Counted', ''))
                p_counted = self._parse_yes_no(pred_single.get('LOD Counted', pred_single.get('LOD counted', '')))
                self.global_stats['segregation']['lod_counted_pairs_single'].append((g_counted, p_counted))
                component_scores['lod_counted_match'] = 1.0 if g_counted == p_counted else 0.0
                
                # Metric 4: Seq Method match (仅当GT LOD Counted=Yes时)
                if g_counted == 'yes':
                    g_seq = self._map_seq_method_category(gt_single.get('Sequencing_Method', ''))
                    p_seq = self._map_seq_method_category(pred_single.get('Sequence Method', pred_single.get('Sequencing Method', '')))
                    self.global_stats['segregation']['seq_method_pairs_single'].append((g_seq, p_seq))
                    component_scores['seq_method_match'] = 1.0 if g_seq == p_seq else 0.0
            # pred != 1: 跳过，不计入任何指标
        
        else:
            # === 多条记录处理 ===
            self.global_stats['segregation']['multi_record_count'] += 1
            
            # 计算家系完整性 (一致性: GT与Pred数量相等)
            is_complete = 1 if len(pred_items) == len(gt_data) else 0
            self.global_stats['segregation']['family_recall_multi'].append(is_complete)
            component_scores['family_completeness'] = float(is_complete)

        # Filter out None values for the primary score
        valid_scores = [v for v in component_scores.values() if v is not None]
        # Remove None entries so benchmark.py only accumulates applicable metrics
        component_scores = {k: v for k, v in component_scores.items() if v is not None}

        return {
            'score': sum(valid_scores) / len(valid_scores) if valid_scores else 0.0,
            'component_scores': component_scores
        }

    def _map_seq_method_category(self, text: str) -> str:
        """
        将 Sequencing Method 映射为两类:
        1. 'Exome/Genome' (包含 WES, WGS, All genes in linkage region)
        2. 'Candidate' (包含 Sanger, Targeted, Panel, 或其他)
        """
        s = str(text).lower()
        # 关键词列表：根据 benchmark 定义调整
        exome_keywords = ['wes', 'wgs', 'exome', 'genome', 'linkage', 'whole', 'ngs']
        
        # 优先匹配 Exome/Genome 类
        if any(k in s for k in exome_keywords):
            return "Exome/Genome"
        
        # 默认为 Candidate Gene Sequencing
        return "Candidate Gene Sequencing"

    def _parse_yes_no(self, text: str) -> str:
        """标准化 Yes/No"""
        s = str(text).lower().strip()
        if 'yes' in s: return 'yes'
        if 'no' in s: return 'no'
        return 'unknown'

    def _parse_float(self, val: Any) -> float:
        """安全解析浮点数"""
        try:
            if isinstance(val, (int, float)):
                return float(val)
            # 提取字符串中的数字
            match = re.search(r'(-?\d+(\.\d+)?)', str(val))
            return float(match.group(1)) if match else 0.0
        except:
            return 0.0
    
    
    def score_experiment(self, prediction: Any, gt_data: List[Dict]) -> dict:
        """
        评分 Experiment 任务
        1. Experimental Category: 多分类 IoU/Precision/Recall
        2. 匹配: 1:1 匹配，GT Experimental Category 只能被一个 Prediction 匹配
        3. Explanation/Reason Changed: EM
        4. Points (default points): 归一化 MAE + 趋势准确率
        """
        pred_items = []
        if isinstance(prediction, list):
            pred_items = prediction
        elif isinstance(prediction, dict):
            pred_items = [prediction]
        
        if not gt_data:
            return {'score': 0.0, 'details': [], 'component_scores': {}}
        
        tp = fp = fn = 0
        matched_gt_indices = set()
        matched_pairs = []
        
        for pred_idx, pred_item in enumerate(pred_items):
            raw_pred_cat = str(pred_item.get('Experimental Category', '')).strip()
            pred_cat = self._normalize_experiment_category(raw_pred_cat).lower().strip() if raw_pred_cat else ''
            if not pred_cat:
                fp += 1
                continue
            
            matched = False
            for gt_idx, gt_item in enumerate(gt_data):
                if gt_idx in matched_gt_indices:
                    continue
                
                gt_cat = str(gt_item.get('Experimental_Category', '')).lower().strip()
                if not gt_cat:
                    continue
                
                # Exact string match (consistent with cgbench reference)
                if pred_cat == gt_cat:
                    matched_gt_indices.add(gt_idx)
                    matched_pairs.append((pred_idx, gt_idx))
                    tp += 1
                    matched = True
                    break
            
            if not matched:
                fp += 1
        
        fn = len(gt_data) - len(matched_gt_indices)
        
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        # Dynamic metric labels based on judge mode
        eval_label = "LLM" if (self.use_llm_judge and self.judge) else "EM"
        exp_key = f'Explanation ({eval_label})'
        reason_key = f'Reason Changed ({eval_label})'

        total_score = 0.0
        details = []
        comp_totals = {
            'Experimental Category IoU': iou,
            'Experimental Category Precision': prec,
            'Experimental Category Recall': rec,
            exp_key: 0.0,
            'Points (MAE Normalized)': 0.0,
            'Points (Trend)': 0.0,
            reason_key: 0.0
        }
        n_reason_evaluated = 0
        
        for pred_idx, gt_idx in matched_pairs:
            pred_item = pred_items[pred_idx]
            gt_item = gt_data[gt_idx]
            
            gt_cat = str(gt_item.get('Experimental_Category', ''))
            
            gt_exp = gt_item.get('Explanation', '')
            pred_exp = pred_item.get('Explanation', '')
            if self.use_llm_judge and self.judge:
                exp_match = self.judge.evaluate_pair(gt_exp, pred_exp, "explanation")
            else:
                exp_match = 1.0 if self._normalize_text(gt_exp) == self._normalize_text(pred_exp) else 0.0
            comp_totals[exp_key] += exp_match
            
            gt_pts, gt_def = self._parse_points(str(gt_item.get('Points', '0')), str(gt_item.get('Default_Points', '0')))
            pred_pts, pred_def = self._parse_points(str(pred_item.get('Points (default points)', '0')))
            
            cat_range_info = self._get_cat_range(gt_cat)
            cat_range = cat_range_info['range']
            
            raw_mae = abs(gt_pts - pred_pts)
            norm_mae = raw_mae / cat_range if cat_range > 0 else 0.0
            comp_totals['Points (MAE Normalized)'] += norm_mae
            
            gt_trend = 1 if gt_pts > gt_def else (-1 if gt_pts < gt_def else 0)
            pred_trend = 1 if pred_pts > pred_def else (-1 if pred_pts < pred_def else 0)
            trend_match = 1.0 if gt_trend == pred_trend else 0.0
            comp_totals['Points (Trend)'] += trend_match
            
            gt_reason = gt_item.get('Reason_Changed', '')
            pred_reason = pred_item.get('Reason for Changed Score', '')

            reason_match = 0.0
            if gt_pts != gt_def and trend_match == 1.0:
                if self.use_llm_judge and self.judge:
                    reason_match = self.judge.evaluate_pair(gt_reason, pred_reason, "reason_changed")
                else:
                    reason_match = 1.0 if self._normalize_text(gt_reason) == self._normalize_text(pred_reason) else 0.0
                comp_totals[reason_key] += reason_match
                n_reason_evaluated += 1
            
            details.append({
                'gt_category': gt_cat,
                'exp_match': exp_match,
                'reason_match': reason_match,
                'norm_mae': norm_mae,
                'trend_match': trend_match
            })
        
        if matched_pairs:
            n_matches = len(matched_pairs)
            for k in [exp_key, 'Points (MAE Normalized)', 'Points (Trend)']:
                comp_totals[k] /= n_matches
        else:
            comp_totals['Points (MAE Normalized)'] = None
            comp_totals[exp_key] = 0.0
            comp_totals['Points (Trend)'] = 0.0
        
        if n_reason_evaluated > 0:
            comp_totals[reason_key] /= n_reason_evaluated
        else:
            comp_totals[reason_key] = None
        
        score_components = [
            comp_totals[exp_key],
            comp_totals[reason_key],
            comp_totals['Points (MAE Normalized)'],
            comp_totals['Points (Trend)']
        ]
        valid_score_components = [v for v in score_components if v is not None]
        total_score = sum(valid_score_components) / len(valid_score_components) if valid_score_components else 0.0
        
        # Remove None entries from comp_totals to remain consistent with benchmark.py
        comp_totals = {k: v for k, v in comp_totals.items() if v is not None}
        
        return {
            'score': total_score,
            'details': details,
            'component_scores': comp_totals
        }
    
    def _calculate_cat_overlap(self, pred_cat: str, gt_cat: str) -> float:
        """计算 Experimental Category 的 token 重叠度"""
        pred_tokens = set(re.findall(r'\w+', pred_cat.lower()))
        gt_tokens = set(re.findall(r'\w+', gt_cat.lower()))
        
        if not pred_tokens or not gt_tokens:
            return 1.0 if pred_cat == gt_cat else 0.0
        
        overlap = len(pred_tokens & gt_tokens)
        return overlap / max(len(pred_tokens), len(gt_tokens))
    
    def _get_cat_range(self, category: str) -> Dict:
        """获取类别的默认分数和范围"""
        cat_lower = category.lower()
        
        range_map = {
            'biochemical function': {'default': 0.5, 'range': 2.0},
            'protein interaction': {'default': 0.5, 'range': 2.0},
            'expression': {'default': 0.5, 'range': 2.0},
            'functional alteration patient': {'default': 1.0, 'range': 2.0},
            'functional alteration non-patient': {'default': 0.5, 'range': 1.0},
            'model system non-human': {'default': 2.0, 'range': 4.0},
            'model system cell culture': {'default': 1.0, 'range': 2.0},
            'rescue human': {'default': 2.0, 'range': 4.0},
            'rescue patient': {'default': 1.0, 'range': 2.0},
            'rescue non-human': {'default': 2.0, 'range': 4.0},
            'rescue cell culture': {'default': 1.0, 'range': 2.0},
        }
        
        for key, value in range_map.items():
            if key in cat_lower:
                return value
        
        return {'default': 0.5, 'range': 2.0}

def main():
    parser = argparse.ArgumentParser(description='Score GDV Benchmark Results')
    parser.add_argument('--task', type=str, default='variants', choices=['variants', 'segregation', 'experiment'], help='Task name')
    parser.add_argument('--results', type=str, default=None, help='Path to results JSON file (auto by task)')
    parser.add_argument('--gt', type=str, default=None, help='Path to Ground Truth CSV file')
    parser.add_argument('--use-llm-judge', action='store_true', help='Use GPT-4o as LLM-as-Judge for evaluating explanations')
    parser.add_argument('--judge-model', type=str, default='gpt-4.1', help='Model to use for LLM-as-Judge')
    parser.add_argument('--judge-api-key', type=str, default=None, help='API key for judge model (or use OPENAI_API_KEY env)')
    args = parser.parse_args()

    # 自动设置results文件名
    if args.results is None:
        args.results = f"results_{args.task}_micro_8B.json"

    if args.gt is None:
        if args.task == 'variants':
            args.gt = "./Genetic_Evidence/Case_Level_Variants/Case_Level_Variants.csv"
        elif args.task == 'segregation':
            args.gt = "./Genetic_Evidence/Case_Level_Segregation/Case_Level_Segregation.csv"
        elif args.task == 'experiment':
            args.gt = "./GDVbench/data/test.csv"

    scorer = GDVScorer(
        args.task, args.results, args.gt,
        use_llm_judge=args.use_llm_judge,
        judge_model=args.judge_model,
        judge_api_key=args.judge_api_key
    )
    scorer.load_data()
    scorer.evaluate()

if __name__ == '__main__':
    main()
