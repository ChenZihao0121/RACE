"""Inference helper for a trained playbook."""

from typing import Any, Dict, Iterable, List

from .schema import EvaluationResult, RolloutResult


def run_inference(
    *,
    agent: Any,
    scorer: Any,
    samples: Iterable[Any],
    playbook: str,
    max_turns: int = 20,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    scores: List[float] = []
    correct = 0

    for index, sample in enumerate(samples):
        try:
            raw = agent.run(
                sample,
                playbook,
                max_turns=max_turns,
                temperature=temperature,
            )
        except TypeError:
            raw = agent.run(sample, playbook, max_turns=max_turns, temperature=temperature)
        rollout = RolloutResult.from_any(raw)
        evaluation = EvaluationResult.from_any(scorer.evaluate(sample, rollout.answer))
        scores.append(evaluation.normalized_score())
        correct += int(bool(evaluation.is_correct))
        records.append({
            "index": index,
            "answer": rollout.answer,
            "evaluation": evaluation.to_dict(),
            "metadata": dict(rollout.metadata or {}),
        })

    total = len(records)
    return {
        "num_samples": total,
        "accuracy": correct / total if total else 0.0,
        "average_score": sum(scores) / total if total else 0.0,
        "records": records,
    }
