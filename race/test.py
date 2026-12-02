"""
Test-time inference and scoring entrypoint for race.

Supported tasks:
    - math_reasoning
    - papersearchqa
    - retro / retro_pathway / reaction_pathway_search

Usage:
    python -m race.test --task math_reasoning --test_data /path/to/data.csv
    python -m race.test --task papersearchqa --test_data /path/to/data.json --sample_size 200 --sample_seed 42
"""

import argparse
import importlib
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


PACKAGE_ROOT = os.path.dirname(os.path.abspath(__file__))
PUBLIC_ROOT = os.path.dirname(PACKAGE_ROOT)

from .papersearchqa_support import PaperSearchQAScorer, load_papersearchqa_data
from .retro_r1.retro_support import is_retro_task, load_retro_data
from .playbook_utils import count_tokens_approx, get_playbook_stats
from .train import (
    PracticeScorer,
    _evaluate_on_val,
    load_practice_csv,
    primary_metric_label,
    resolve_initial_playbook,
    val_metric_key,
)


SUPPORTED_TASKS = ("math_reasoning", "papersearchqa", "retro", "retro_pathway", "reaction_pathway_search")
GT_COLUMNS_MAP = {
    "math_reasoning": ["answer", "question", "dataset"],
    "papersearchqa": ["golden_answers", "answer"],
    "retro": ["target", "target_molecule", "level"],
    "retro_pathway": ["target", "target_molecule", "level"],
    "reaction_pathway_search": ["target", "target_molecule", "level"],
}


def _load_prompt_constructor(task: str):
    prompt_module_name = "retro_prompt" if is_retro_task(task) else f"{task}_prompt"
    prompt_module = importlib.import_module(f".prompt.{prompt_module_name}", package=__package__)
    return prompt_module.construct_prompt


def _build_agent_components(task: str, reflector_model: str, vlm_model_name: str):
    from .agent.model import APIModel

    if task == "math_reasoning":
        from .agent.PracticeAgent import MathPracticeAgent

        agent_cls = MathPracticeAgent
        scorer = PracticeScorer(task=task, judge_model_name=reflector_model)
    elif task == "papersearchqa":
        from .agent.PaperSearchQAAgent import PaperSearchQAAgent

        agent_cls = PaperSearchQAAgent
        scorer = PaperSearchQAScorer(task=task)
    elif is_retro_task(task):
        from .retro_r1.retro_agent import RetroAgent
        from .retro_r1.retro_scorer import RetroScorer

        agent_cls = RetroAgent
        scorer = RetroScorer(task="retro")
    else:
        raise ValueError(f"Unsupported task for race.test: {task}")

    return agent_cls, APIModel, scorer, vlm_model_name


def _load_test_dataframe(
    task: str,
    test_data: str,
    sample_size: Optional[int] = None,
    sample_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    if task == "math_reasoning":
        df = load_practice_csv(test_data, task=task)
    elif task == "papersearchqa":
        df = load_papersearchqa_data(test_data)
    elif is_retro_task(task):
        df = load_retro_data(test_data)
    else:
        raise ValueError(f"Unsupported task for race.test: {task}")

    if df.empty:
        raise ValueError(f"Test dataset is empty: {test_data}")

    df_full = df.copy()
    if task == "papersearchqa" or is_retro_task(task):
        dedup_cols = [col for col in ["sample_id"] if col in df.columns]
    else:
        dedup_cols = [col for col in ["Gene", "Disease", "PMID", "MOI"] if col in df.columns]
    if dedup_cols:
        before = len(df)
        df = df.drop_duplicates(subset=dedup_cols, keep="first")
        print(f"Dedup: {before} -> {len(df)} unique samples (full GT rows: {len(df_full)})")

    if df.empty:
        raise ValueError(f"Test dataset has no unique samples after preprocessing: {test_data}")

    if sample_size is not None:
        requested_sample_size = int(sample_size)
        if requested_sample_size <= 0:
            raise ValueError(f"sample_size must be positive when provided, got: {sample_size}")
        if requested_sample_size < len(df):
            df = (
                df.sample(n=requested_sample_size, random_state=int(sample_seed))
                .reset_index(drop=True)
            )
            print(f"Sampled {len(df)} test samples (seed={int(sample_seed)})")
        else:
            print(
                "Requested sample_size="
                f"{requested_sample_size} >= available unique samples={len(df)}; using all samples."
            )

    return df, df_full, df.to_dict("records")


def _available_gt_fields(task: str, df: pd.DataFrame) -> List[str]:
    return [field for field in GT_COLUMNS_MAP[task] if field in df.columns]


def _default_save_dir() -> str:
    return os.path.join(PUBLIC_ROOT, "results")


def _build_run_dir(task: str, save_dir: Optional[str]) -> str:
    base_dir = save_dir or _default_save_dir()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base_dir, f"test_{task}_agent_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def _write_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def run_test(
    *,
    task: str,
    test_data: str,
    playbook_path: Optional[str],
    model_name: str,
    vlm_model_name: str,
    reflector_model: str,
    sop_dir: Optional[str],
    content_base_dir: str,
    img_dir: str,
    max_turns: int,
    batch_size: int,
    sample_size: Optional[int],
    sample_seed: int,
    save_dir: Optional[str],
    verbose: bool,
) -> Dict[str, Any]:
    if task not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task: {task}. Supported tasks: {', '.join(SUPPORTED_TASKS)}")

    resolved_test_data = os.path.abspath(test_data)
    if not os.path.isfile(resolved_test_data):
        raise FileNotFoundError(f"Test data not found: {resolved_test_data}")

    playbook, resolved_playbook_path = resolve_initial_playbook(
        task=task,
        initial_playbook_path=playbook_path,
    )
    playbook_stats = get_playbook_stats(playbook)
    playbook_tokens = count_tokens_approx(playbook)

    df, df_full, test_samples = _load_test_dataframe(
        task,
        resolved_test_data,
        sample_size=sample_size,
        sample_seed=sample_seed,
    )
    gt_fields = _available_gt_fields(task, df_full)
    if not gt_fields:
        raise ValueError(
            f"Test dataset is missing required GT columns for task `{task}`. "
            f"Expected one of: {GT_COLUMNS_MAP[task]}"
        )

    construct_prompt_fn = _load_prompt_constructor(task)
    agent_cls, agent_model_cls, scorer, vlm_model_name = _build_agent_components(
        task,
        reflector_model,
        vlm_model_name,
    )

    metric_label = primary_metric_label(task)
    source_metric_key = val_metric_key(task)
    test_metric_key = source_metric_key.replace("val_", "test_", 1)
    run_dir = _build_run_dir(task, save_dir)

    print(f"\n{'=' * 60}")
    print("RACE TEST — GDV Benchmark")
    print(f"{'=' * 60}")
    print(f"Task: {task}")
    print("Mode: Agent")
    print(f"Generator: {model_name}")
    print(f"Agent VLM: {vlm_model_name}")
    print(f"Reflector model (for scorer config): {reflector_model}")
    print(f"Test data: {resolved_test_data}")
    print(f"Test samples: {len(test_samples)}")
    if sample_size is not None:
        print(
            "Sampling: "
            f"requested={int(sample_size)}, seed={int(sample_seed)}, resolved={len(test_samples)}"
        )
    print(f"Batch size: {max(1, int(batch_size))}")
    print(
        "Initial playbook: "
        + (
            f"loaded from {resolved_playbook_path}"
            if resolved_playbook_path
            else "default empty template"
        )
    )
    print(
        f"Initial playbook stats: {playbook_stats['total_bullets']} bullets | "
        f"~{playbook_tokens} tokens"
    )
    print(f"{'=' * 60}\n")

    config = {
        "task": task,
        "test_data": resolved_test_data,
        "playbook_path": resolved_playbook_path,
        "model_name": model_name,
        "vlm_model_name": vlm_model_name,
        "reflector_model": reflector_model,
        "sop_dir": os.path.abspath(sop_dir) if sop_dir else None,
        "content_base_dir": os.path.abspath(content_base_dir),
        "img_dir": os.path.abspath(img_dir),
        "max_turns": max_turns,
        "batch_size": max(1, int(batch_size)),
        "sample_size": int(sample_size) if sample_size is not None else None,
        "sample_seed": int(sample_seed),
        "verbose": bool(verbose),
        "num_samples": len(test_samples),
    }
    _write_json(os.path.join(run_dir, "config.json"), config)

    val_result = _evaluate_on_val(
        val_samples=test_samples,
        val_df_full=df_full,
        available_gt_fields=gt_fields,
        playbook=playbook,
        task=task,
        agent_cls=agent_cls,
        agent_model_cls=agent_model_cls,
        model_name=model_name,
        vlm_model_name=vlm_model_name,
        construct_prompt_fn=construct_prompt_fn,
        sop_dir=sop_dir,
        content_base_dir=content_base_dir,
        img_dir=img_dir,
        scorer=scorer,
        max_turns=max_turns,
        verbose=verbose,
        global_step=0,
        val_batch_size=max(1, int(batch_size)),
        val_temperature=0.0,
    )

    test_num_turns = [int(turns) for turns in val_result.get("val_num_turns", [])]
    test_avg_num_turns = float(val_result.get("val_avg_num_turns", 0.0) or 0.0)

    test_log = {
        "task": task,
        "test_data": resolved_test_data,
        "playbook_path": resolved_playbook_path,
        "num_samples": len(test_samples),
        "metric_label": metric_label,
        test_metric_key: val_result[source_metric_key],
        "test_scores": val_result["val_scores"],
        "test_num_turns": test_num_turns,
        "test_avg_num_turns": round(test_avg_num_turns, 4),
        "test_details": val_result["val_details"],
    }
    _write_json(os.path.join(run_dir, "test_log.json"), test_log)

    print(f"Test avg agent steps: {round(test_avg_num_turns, 2):.2f}")
    print(f"Saved config to: {os.path.join(run_dir, 'config.json')}")
    print(f"Saved test log to: {os.path.join(run_dir, 'test_log.json')}")

    return {
        "run_dir": run_dir,
        "config": config,
        "test_log": test_log,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run race inference and scoring on math_reasoning, papersearchqa, or retro test data.",
    )
    parser.add_argument("--task", type=str, required=True, choices=SUPPORTED_TASKS)
    parser.add_argument("--test_data", "--test-data", dest="test_data", type=str, required=True)
    parser.add_argument("--playbook_path", "--playbook-path", dest="playbook_path", type=str, default=None)
    parser.add_argument("--model_name", type=str, default="deepseek-chat")
    parser.add_argument("--vlm_model_name", type=str, default="qwen3-vl-plus")
    parser.add_argument("--reflector_model", type=str, default="deepseek-chat")
    parser.add_argument("--sop_dir", type=str, default=None)
    parser.add_argument("--content_base_dir", type=str, default="./GDVbench/documents/content")
    parser.add_argument("--img_dir", type=str, default="./GDVbench/documents/img")
    parser.add_argument("--papersearchqa_search_url", type=str, default="http://127.0.0.1:8000/retrieve")
    parser.add_argument("--papersearchqa_search_topk", type=int, default=3)
    parser.add_argument("--max_turns", type=int, default=20)
    parser.add_argument("--batch_size", "--batch-size", dest="batch_size", type=int, default=1)
    parser.add_argument("--sample_size", "--sample-size", dest="sample_size", type=int, default=None)
    parser.add_argument("--sample_seed", "--sample-seed", dest="sample_seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--verbose", dest="verbose", action="store_true")
    parser.add_argument("--no-verbose", dest="verbose", action="store_false")
    parser.set_defaults(verbose=True)
    args = parser.parse_args()
    os.environ["PAPERSEARCHQA_SEARCH_URL"] = str(args.papersearchqa_search_url)
    os.environ["PAPERSEARCHQA_SEARCH_TOPK"] = str(max(1, int(args.papersearchqa_search_topk)))

    run_test(
        task=args.task,
        test_data=args.test_data,
        playbook_path=args.playbook_path,
        model_name=args.model_name,
        vlm_model_name=args.vlm_model_name,
        reflector_model=args.reflector_model,
        sop_dir=args.sop_dir,
        content_base_dir=args.content_base_dir,
        img_dir=args.img_dir,
        max_turns=args.max_turns,
        batch_size=args.batch_size,
        sample_size=args.sample_size,
        sample_seed=args.sample_seed,
        save_dir=args.save_dir,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
