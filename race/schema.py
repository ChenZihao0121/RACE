"""Shared data containers used by RACE."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def _to_plain_dict(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, list):
        return [_to_plain_dict(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _to_plain_dict(item) for key, item in value.items()}
    return value


@dataclass
class TrajectoryStep:
    """One observable step in an agent trajectory."""

    turn: int
    thought: str = ""
    action: Any = None
    observation: str = ""
    response: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_any(cls, raw: Any, *, fallback_turn: int = 0) -> "TrajectoryStep":
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, dict):
            return cls(
                turn=int(raw.get("turn", fallback_turn) or 0),
                thought=str(raw.get("thought", "") or ""),
                action=raw.get("action"),
                observation=str(raw.get("observation", "") or ""),
                response=str(raw.get("response", "") or ""),
                metadata=dict(raw.get("metadata", {}) or {}),
            )
        return cls(turn=fallback_turn, response=str(raw or ""))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn": int(self.turn),
            "thought": self.thought,
            "action": _to_plain_dict(self.action),
            "observation": self.observation,
            "response": self.response,
            "metadata": _to_plain_dict(self.metadata),
        }


@dataclass
class RolloutResult:
    """Result returned by an agent adapter."""

    answer: str
    trajectory: List[TrajectoryStep] = field(default_factory=list)
    raw_responses: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_any(cls, raw: Any) -> "RolloutResult":
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, dict):
            trajectory = [
                TrajectoryStep.from_any(item, fallback_turn=index)
                for index, item in enumerate(raw.get("trajectory", []) or [])
            ]
            return cls(
                answer=str(raw.get("answer", raw.get("prediction", "")) or ""),
                trajectory=trajectory,
                raw_responses=[str(item or "") for item in raw.get("raw_responses", []) or []],
                metadata=dict(raw.get("metadata", {}) or {}),
            )
        return cls(answer=str(raw or ""))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "trajectory": [step.to_dict() for step in self.trajectory],
            "raw_responses": list(self.raw_responses),
            "metadata": _to_plain_dict(self.metadata),
        }


@dataclass
class EvaluationResult:
    """Score assigned by a task scorer."""

    is_correct: bool
    score: float
    feedback: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_any(cls, raw: Any) -> "EvaluationResult":
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, dict):
            score = float(raw.get("score", raw.get("primary_score", 0.0)) or 0.0)
            return cls(
                is_correct=bool(raw.get("is_correct", score >= 1.0)),
                score=score,
                feedback=str(raw.get("feedback", "") or ""),
                details=dict(raw.get("details", {}) or {}),
            )
        if isinstance(raw, tuple) and len(raw) >= 2:
            return cls(is_correct=bool(raw[0]), score=float(raw[1] or 0.0))
        score = float(raw or 0.0)
        return cls(is_correct=score >= 1.0, score=score)

    def normalized_score(self) -> float:
        return min(1.0, max(0.0, float(self.score or 0.0)))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_correct": bool(self.is_correct),
            "score": float(self.score),
            "feedback": self.feedback,
            "details": _to_plain_dict(self.details),
        }


@dataclass
class CandidateTrace:
    """A rollout plus its score and rule attribution."""

    candidate_id: int
    rollout: RolloutResult
    evaluation: EvaluationResult
    sampled_rule_ids: List[str] = field(default_factory=list)
    branch_parent_id: Optional[int] = None
    branch_turn: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": int(self.candidate_id),
            "answer": self.rollout.answer,
            "trajectory": [step.to_dict() for step in self.rollout.trajectory],
            "evaluation": self.evaluation.to_dict(),
            "sampled_rule_ids": list(self.sampled_rule_ids),
            "branch_parent_id": self.branch_parent_id,
            "branch_turn": self.branch_turn,
            "metadata": _to_plain_dict(self.metadata),
        }
