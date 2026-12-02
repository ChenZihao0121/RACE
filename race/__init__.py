"""RACE: rule-aware agent context evolution."""

from .curator import Curator
from .playbook_utils import get_empty_playbook, get_playbook_stats
from .reflector import Reflector
from .rule_store import RuleRecord, RuleStore

__version__ = "0.1.0"

__all__ = [
    "Curator",
    "Reflector",
    "RuleRecord",
    "RuleStore",
    "get_empty_playbook",
    "get_playbook_stats",
]
