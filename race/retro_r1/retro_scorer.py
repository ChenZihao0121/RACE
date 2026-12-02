"""
Minimal scorer adapter for the Retro-R1 task.

RACE's training code expects a scorer-like object even though
retro evaluation is handled primarily through environment success.
"""

from typing import Any, Dict

from .retro_support import evaluate_retro_prediction


class RetroScorer:
    """Small compatibility scorer for retro pathway-search training."""

    def __init__(self, task: str = "retro"):
        self.task = task
        self.use_llm_judge = False
        self.judge = None
        self.global_stats = None

    def extract_structure(self, predicted: Any) -> Any:
        return predicted

    def score_experiment(self, pred_parsed: Any, gt_data: Any) -> Dict[str, Any]:
        is_correct, primary_score, details = evaluate_retro_prediction(pred_parsed, gt_data)
        return {
            "score": primary_score,
            "component_scores": {
                **details,
                "pathway_found": is_correct,
            },
        }
