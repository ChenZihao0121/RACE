"""Public SearchQA agent and scorer aliases."""

from race.agent.PaperSearchQAAgent import PaperSearchQAAgent as SearchQAAgent
from race.papersearchqa_support import PaperSearchQAScorer as SearchQAScorer

__all__ = ["SearchQAAgent", "SearchQAScorer"]
