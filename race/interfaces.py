"""Adapter protocols for task-specific code."""

from typing import Any, Protocol, runtime_checkable

from .schema import EvaluationResult, RolloutResult


@runtime_checkable
class AgentAdapter(Protocol):
    """Protocol implemented by task agents."""

    def run(
        self,
        sample: Any,
        playbook: str,
        *,
        max_turns: int,
        temperature: float,
    ) -> RolloutResult:
        """Run one trajectory and return the final answer."""


@runtime_checkable
class ScorerAdapter(Protocol):
    """Protocol implemented by task scorers."""

    def evaluate(self, sample: Any, prediction: str) -> EvaluationResult:
        """Score one prediction for one sample."""

    def describe_sample(self, sample: Any) -> str:
        """Return an English task description for reflection and curation."""

    def format_ground_truth(self, sample: Any) -> str:
        """Return an English rendering of the target answer."""
