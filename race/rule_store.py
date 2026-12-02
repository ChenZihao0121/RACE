"""Structured rule metadata for race playbook learning.

The training loop still renders ordinary markdown playbooks for the agent, but
this module keeps the underlying rule metadata needed for EMA scoring and UCB
sampling over a single active rule pool.
"""

from __future__ import annotations

import copy
import json
import math
import random
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .playbook_utils import (
    format_playbook,
    get_next_global_id,
    normalize_section_name,
    parse_playbook,
)


ACTIVE_RULE_STATES = {"active"}
DEFAULT_RULE_CONFIDENCE_BETA = 0.2
DEFAULT_LATEST_RULE_PRIORITY_K = 4
RULE_SELECTION_POLICIES = ("ucb", "random", "greedy", "round_robin")
CURATOR_SCORE_MODES = ("lcb", "none", "shuffled")


def _clean_rule_id(rule_id: Any) -> str:
    return str(rule_id or "").strip().strip("[]")


def _clean_rule_text(text: Any) -> str:
    clean = str(text or "").strip()
    clean = re.sub(r"^\[(rule-\d+)\]\s*", "", clean).strip()
    clean = re.sub(
        r"^(?:value|lcb)[_ ]score\s*[:=]\s*[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?\s*::\s*",
        "",
        clean,
        flags=re.IGNORECASE,
    ).strip()
    clean = re.sub(r"^helpful=\d+\s+harmful=\d+\s*::\s*", "", clean).strip()
    return clean


def _rule_sort_key(rule: "RuleRecord") -> Tuple[int, int, str]:
    return (int(rule.created_step or 0), int(rule.created_order or 0), rule.id)


@dataclass
class RuleRecord:
    id: str
    section: str
    text: str
    state: str = "active"
    parent_id: Optional[str] = None
    root_rule_id: str = ""
    created_step: int = 0
    score_ema: float = 0.0
    num_pulls: int = 0
    last_reward: Optional[float] = None
    last_ema_delta: float = 0.0
    ucb_score: Optional[float] = None
    lcb_score: Optional[float] = None
    confidence_bonus: Optional[float] = None
    helpful: int = 0
    harmful: int = 0
    proposal_type: str = "BASE"
    updated_step: int = 0
    last_state_change_step: int = 0
    state_reason: Optional[str] = None
    retired_reason: Optional[str] = None
    created_order: int = 0

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "RuleRecord":
        data = dict(payload or {})
        data["id"] = _clean_rule_id(data.get("id"))
        data["section"] = str(data.get("section") or "others").strip() or "others"
        data["text"] = _clean_rule_text(data.get("text"))
        raw_state = str(data.get("state") or "active").strip().lower()
        # Legacy structured-state files may still contain accepted/candidate.
        # Normalize them into the current single active pool on load.
        if raw_state in {"accepted", "candidate", "active"}:
            data["state"] = "active"
        elif raw_state == "retired":
            data["state"] = "retired"
        else:
            data["state"] = "active"
        parent_id = _clean_rule_id(data.get("parent_id"))
        data["parent_id"] = parent_id or None
        data["root_rule_id"] = _clean_rule_id(data.get("root_rule_id")) or ""
        data["score_ema"] = float(data.get("score_ema", 0.0) or 0.0)
        data["num_pulls"] = int(data.get("num_pulls", 0) or 0)
        last_reward = data.get("last_reward")
        data["last_reward"] = None if last_reward in (None, "") else float(last_reward)
        data["last_ema_delta"] = float(data.get("last_ema_delta", 0.0) or 0.0)
        for score_key in ("ucb_score", "lcb_score", "confidence_bonus"):
            value = data.get(score_key)
            data[score_key] = None if value in (None, "") else float(value)
        data["helpful"] = int(data.get("helpful", 0) or 0)
        data["harmful"] = int(data.get("harmful", 0) or 0)
        data["created_step"] = int(data.get("created_step", 0) or 0)
        data["updated_step"] = int(data.get("updated_step", data["created_step"]) or 0)
        data["last_state_change_step"] = int(
            data.get("last_state_change_step", 0) or 0
        )
        data["state_reason"] = data.get("state_reason")
        data["proposal_type"] = str(data.get("proposal_type") or "BASE").strip().upper()
        data["retired_reason"] = data.get("retired_reason")
        data["created_order"] = int(data.get("created_order", 0) or 0)
        return cls(**data)

    def to_playbook_bullet(
        self,
        *,
        value_score: Optional[float] = None,
    ) -> Dict[str, Any]:
        bullet = {"id": self.id, "text": self.text}
        if value_score is not None:
            bullet["value_score"] = float(value_score)
        return bullet


class RuleStore:
    def __init__(
        self,
        *,
        task: str = "",
        rules: Optional[Iterable[RuleRecord]] = None,
        next_rule_index: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.task = str(task or "")
        self.rules: Dict[str, RuleRecord] = {}
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self._created_order_counter = 0
        for rule in rules or []:
            self.add_record(rule)
        self._normalize_family_structure()

        detected_next = self.next_global_id()
        self.next_rule_index = int(next_rule_index or detected_next)
        if self.next_rule_index < detected_next:
            self.next_rule_index = detected_next

    @classmethod
    def from_playbook(cls, playbook_text: str, *, task: str = "") -> "RuleStore":
        sections = parse_playbook(playbook_text or "", task=task)
        next_index = get_next_global_id(playbook_text or "")
        rules: List[RuleRecord] = []
        generated_index = max(1, int(next_index or 1))
        order = 0
        for section, bullets in sections.items():
            normalized_section = normalize_section_name(
                section,
                playbook_text=playbook_text or "",
                task=task,
            )
            for bullet in bullets:
                if isinstance(bullet, dict):
                    rule_id = _clean_rule_id(bullet.get("id"))
                    text = _clean_rule_text(bullet.get("text"))
                    helpful = int(bullet.get("helpful") or 0)
                    harmful = int(bullet.get("harmful") or 0)
                    score_ema = float(bullet.get("value_score") or 0.0)
                else:
                    rule_id = ""
                    text = _clean_rule_text(bullet)
                    helpful = 0
                    harmful = 0
                    score_ema = 0.0

                if not text and not rule_id:
                    continue
                if not rule_id:
                    rule_id = f"rule-{generated_index:04d}"
                    generated_index += 1
                rules.append(
                    RuleRecord(
                        id=rule_id,
                        section=normalized_section,
                        text=text,
                        state="active",
                        root_rule_id=rule_id,
                        helpful=helpful,
                        harmful=harmful,
                        score_ema=score_ema,
                        proposal_type="BASE",
                        created_order=order,
                    )
                )
                order += 1

        store = cls(task=task, rules=rules, next_rule_index=max(next_index, generated_index))
        store._created_order_counter = order
        return store

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "RuleStore":
        rules = [RuleRecord.from_dict(item) for item in payload.get("rules", [])]
        store = cls(
            task=payload.get("task", ""),
            rules=rules,
            next_rule_index=payload.get("next_rule_index"),
            metadata=payload.get("metadata", {}),
        )
        store._created_order_counter = int(
            payload.get(
                "created_order_counter",
                max([r.created_order for r in store.rules.values()], default=-1) + 1,
            )
            or 0
        )
        return store

    @classmethod
    def load(cls, path: str) -> "RuleStore":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def to_dict(self) -> Dict[str, Any]:
        rules = sorted(self.rules.values(), key=_rule_sort_key)
        return {
            "task": self.task,
            "next_rule_index": int(self.next_rule_index),
            "created_order_counter": int(self._created_order_counter),
            "metadata": copy.deepcopy(self.metadata),
            "rules": [asdict(rule) for rule in rules],
        }

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    def clone(self) -> "RuleStore":
        return RuleStore.from_dict(self.to_dict())

    def add_record(self, rule: RuleRecord) -> None:
        if not rule.id:
            raise ValueError("RuleRecord.id is required")
        if rule.created_order >= self._created_order_counter:
            self._created_order_counter = rule.created_order + 1
        self.rules[rule.id] = rule

    def next_global_id(self) -> int:
        max_id = 0
        for rule_id in self.rules:
            match = re.fullmatch(r"rule-(\d+)", str(rule_id))
            if match:
                max_id = max(max_id, int(match.group(1)))
        return max_id + 1

    def _allocate_rule_id(self) -> str:
        while True:
            rule_id = f"rule-{int(self.next_rule_index):04d}"
            self.next_rule_index += 1
            if rule_id not in self.rules:
                return rule_id

    def _next_created_order(self) -> int:
        order = int(self._created_order_counter)
        self._created_order_counter += 1
        return order

    def get(self, rule_id: Any) -> Optional[RuleRecord]:
        return self.rules.get(_clean_rule_id(rule_id))

    def family_root_id(self, rule_or_id: Any) -> str:
        if isinstance(rule_or_id, RuleRecord):
            rule = rule_or_id
        else:
            rule = self.get(rule_or_id)
        if not rule:
            return _clean_rule_id(rule_or_id)
        return _clean_rule_id(rule.root_rule_id) or rule.id

    def _resolve_root_rule_id(self, rule: RuleRecord) -> str:
        explicit_root = _clean_rule_id(rule.root_rule_id)
        if explicit_root:
            return explicit_root

        parent_id = _clean_rule_id(rule.parent_id)
        if not parent_id:
            return rule.id

        seen = {rule.id}
        current_id = parent_id
        while current_id and current_id not in seen:
            seen.add(current_id)
            parent = self.get(current_id)
            if not parent:
                break
            explicit_parent_root = _clean_rule_id(parent.root_rule_id)
            if explicit_parent_root:
                return explicit_parent_root
            if not parent.parent_id:
                return parent.id
            current_id = _clean_rule_id(parent.parent_id)

        return rule.id

    def _normalize_root_rule_ids(self) -> None:
        for _ in range(max(1, len(self.rules))):
            changed = False
            for rule in sorted(self.rules.values(), key=_rule_sort_key):
                resolved_root = self._resolve_root_rule_id(rule)
                if _clean_rule_id(rule.root_rule_id) != resolved_root:
                    rule.root_rule_id = resolved_root
                    changed = True
            if not changed:
                break

    def _retire_rule_record(self, rule: RuleRecord, *, step: int, reason: str) -> None:
        rule.state = "retired"
        rule.updated_step = int(step or 0)
        rule.last_state_change_step = int(step or 0)
        rule.retired_reason = str(reason or "retired")
        rule.state_reason = str(reason or "retired")

    def _family_members(self, root_rule_id: Any) -> List[RuleRecord]:
        clean_root = _clean_rule_id(root_rule_id)
        return [
            rule for rule in sorted(self.rules.values(), key=_rule_sort_key)
            if self.family_root_id(rule) == clean_root
        ]

    def family_current_draft(self, root_rule_id: Any) -> Optional[RuleRecord]:
        drafts = [
            rule for rule in self._family_members(root_rule_id)
            if rule.state in ACTIVE_RULE_STATES and rule.text
        ]
        if not drafts:
            return None
        return max(drafts, key=_rule_sort_key)

    def family_current_head(self, root_rule_id: Any) -> Optional[RuleRecord]:
        return self.family_current_draft(root_rule_id)

    def family_active_root_ids(self) -> List[str]:
        roots = {
            self.family_root_id(rule)
            for rule in self.active_rules()
            if self.family_root_id(rule)
        }
        return sorted(roots)

    def _active_family_drafts(self) -> List[RuleRecord]:
        drafts = []
        for root_rule_id in self.family_active_root_ids():
            draft = self.family_current_draft(root_rule_id)
            if draft:
                drafts.append(draft)
        return sorted(drafts, key=_rule_sort_key)

    def _active_family_heads(self) -> List[RuleRecord]:
        heads = []
        for root_rule_id in self.family_active_root_ids():
            head = self.family_current_head(root_rule_id)
            if head:
                heads.append(head)
        return sorted(heads, key=_rule_sort_key)

    def _retire_family_drafts(
        self,
        root_rule_id: Any,
        *,
        step: int,
        reason: str,
        exclude_rule_id: Optional[str] = None,
    ) -> List[str]:
        retired_ids: List[str] = []
        excluded = _clean_rule_id(exclude_rule_id)
        for rule in self._family_members(root_rule_id):
            if rule.state not in ACTIVE_RULE_STATES:
                continue
            if excluded and rule.id == excluded:
                continue
            self._retire_rule_record(rule, step=step, reason=reason)
            retired_ids.append(rule.id)
        return retired_ids

    def _normalize_family_structure(self) -> None:
        self._normalize_root_rule_ids()
        if not self.rules:
            return

        for root_rule_id in self.family_active_root_ids():
            active_rules = [
                rule for rule in self._family_members(root_rule_id)
                if rule.state in ACTIVE_RULE_STATES and rule.text
            ]
            if len(active_rules) > 1:
                keep = max(active_rules, key=_rule_sort_key)
                for rule in active_rules:
                    if rule.id == keep.id:
                        continue
                    self._retire_rule_record(
                        rule,
                        step=int(keep.updated_step or keep.created_step or 0),
                        reason="family_normalized",
                    )

    def active_rules(self) -> List[RuleRecord]:
        return [
            rule for rule in self.rules.values()
            if rule.state in ACTIVE_RULE_STATES and rule.text
        ]

    def sampling_pool_rules(self) -> List[RuleRecord]:
        """Return the current rule pool eligible for per-step sampling."""
        return self._active_family_drafts()

    def total_pulls(self) -> int:
        return sum(max(0, int(rule.num_pulls or 0)) for rule in self.sampling_pool_rules())

    def playbook_value_score(
        self,
        rule: RuleRecord,
        *,
        exploration: Optional[float] = None,
    ) -> Optional[float]:
        if int(rule.num_pulls or 0) <= 0 and rule.last_reward is None:
            return None
        if exploration is None and rule.lcb_score is not None:
            return float(rule.lcb_score)
        resolved_exploration = (
            DEFAULT_RULE_CONFIDENCE_BETA
            if exploration is None
            else float(exploration)
        )
        return float(self.lcb_score(rule, exploration=resolved_exploration))

    def add_rule_draft(
        self,
        *,
        section: str,
        text: str,
        created_step: int,
        parent_id: Optional[str] = None,
        proposal_type: str = "ADD",
    ) -> Optional[RuleRecord]:
        clean_text = _clean_rule_text(text)
        if not clean_text:
            return None

        normalized_section = normalize_section_name(section, task=self.task)
        clean_parent = _clean_rule_id(parent_id) or None
        proposal_kind = str(proposal_type or "ADD").strip().upper()
        parent = self.get(clean_parent) if clean_parent else None
        root_rule_id = self.family_root_id(parent) if parent else ""
        step = int(created_step or 0)

        if proposal_kind == "MODIFY" and root_rule_id:
            for active_rule in self._family_members(root_rule_id):
                if active_rule.state not in ACTIVE_RULE_STATES:
                    continue
                self._retire_rule_record(
                    active_rule,
                    step=step,
                    reason="superseded_within_family",
                )

        rule_id = self._allocate_rule_id()
        rule = RuleRecord(
            id=rule_id,
            section=normalized_section,
            text=clean_text,
            state="active",
            parent_id=clean_parent,
            root_rule_id=root_rule_id or rule_id,
            created_step=step,
            updated_step=step,
            proposal_type=proposal_kind,
            created_order=self._next_created_order(),
        )
        self.rules[rule.id] = rule
        return rule

    def retire_rule(self, rule_id: Any, *, step: int, reason: str) -> bool:
        rule = self.get(rule_id)
        if not rule:
            return False
        self._retire_rule_record(rule, step=int(step or 0), reason=reason)
        return True

    def apply_curator_operations(
        self,
        operations: Sequence[Dict[str, Any]],
        *,
        step: int,
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for op in operations or []:
            if not isinstance(op, dict):
                continue
            op_type = str(op.get("type", "")).strip().upper()

            if op_type == "KEEP":
                results.append({"type": "KEEP", "status": "kept"})
                continue

            if op_type == "ADD":
                rule = self.add_rule_draft(
                    section=op.get("section", "others"),
                    text=op.get("content", ""),
                    created_step=step,
                    proposal_type="ADD",
                )
                if rule:
                    results.append({
                        "type": "ADD",
                        "status": "created_rule",
                        "rule_id": rule.id,
                    })
                continue

            if op_type == "MODIFY":
                parent_id = _clean_rule_id(op.get("bullet_id") or op.get("id"))
                parent = self.get(parent_id)
                if not parent:
                    results.append({
                        "type": "MODIFY",
                        "status": "missing_parent",
                        "parent_id": parent_id,
                    })
                    continue
                rule = self.add_rule_draft(
                    section=parent.section,
                    text=op.get("content", ""),
                    created_step=step,
                    parent_id=parent.id,
                    proposal_type="MODIFY",
                )
                if rule:
                    results.append({
                        "type": "MODIFY",
                        "status": "created_rule_version",
                        "rule_id": rule.id,
                        "parent_id": parent.id,
                        "root_rule_id": rule.root_rule_id,
                    })
                continue

            if op_type == "DELETE":
                rule_id = _clean_rule_id(op.get("bullet_id") or op.get("id"))
                retired = self.retire_rule(rule_id, step=step, reason="curator_delete")
                results.append({
                    "type": "DELETE",
                    "status": "retired" if retired else "missing_rule",
                    "rule_id": rule_id,
                })

        return results

    def update_sampled_rule_scores(
        self,
        sampled_rule_ids: Sequence[str],
        *,
        reward: float,
        alpha: float = 0.2,
        exploration: float = DEFAULT_RULE_CONFIDENCE_BETA,
        step: int = 0,
    ) -> Dict[str, Any]:
        clean_ids = [_clean_rule_id(rule_id) for rule_id in sampled_rule_ids or []]
        clean_ids = [rule_id for rule_id in clean_ids if rule_id]
        reward_value = float(reward or 0.0)
        alpha_value = min(1.0, max(0.0, float(alpha)))
        deltas: List[float] = []
        updated_ids: List[str] = []

        for rule_id in clean_ids:
            rule = self.get(rule_id)
            if not rule or rule.state not in ACTIVE_RULE_STATES:
                continue
            previous = float(rule.score_ema or 0.0)
            if int(rule.num_pulls or 0) <= 0 and rule.last_reward is None:
                updated = reward_value
            else:
                updated = (1.0 - alpha_value) * previous + alpha_value * reward_value
            rule.score_ema = float(updated)
            rule.num_pulls = int(rule.num_pulls or 0) + 1
            rule.last_reward = reward_value
            rule.last_ema_delta = float(updated - previous)
            rule.updated_step = int(step or 0)
            deltas.append(rule.last_ema_delta)
            updated_ids.append(rule.id)

        self.refresh_rule_confidence_scores(exploration=exploration)
        mean_delta = sum(deltas) / len(deltas) if deltas else 0.0
        return {
            "reward": reward_value,
            "updated_rule_ids": updated_ids,
            "sampled_rule_ids": clean_ids,
            "mean_ema_delta": mean_delta,
            "num_updated": len(updated_ids),
        }

    def bootstrap_rule_scores(
        self,
        rule_ids: Sequence[str],
        *,
        initial_score: float,
        pseudo_pulls: int = 1,
        exploration: float = DEFAULT_RULE_CONFIDENCE_BETA,
        step: int = 0,
        reason: str = "post_train_bootstrap",
    ) -> Dict[str, Any]:
        clean_ids = [_clean_rule_id(rule_id) for rule_id in rule_ids or []]
        clean_ids = [rule_id for rule_id in clean_ids if rule_id]
        score_value = float(initial_score or 0.0)
        pseudo_pull_count = max(0, int(pseudo_pulls or 0))
        bootstrapped_ids: List[str] = []

        for rule_id in clean_ids:
            rule = self.get(rule_id)
            if not rule or rule.state not in ACTIVE_RULE_STATES:
                continue
            if int(rule.num_pulls or 0) > 0 or rule.last_reward is not None:
                continue
            rule.score_ema = score_value
            rule.num_pulls = pseudo_pull_count
            rule.last_reward = score_value if pseudo_pull_count > 0 else None
            rule.last_ema_delta = score_value
            rule.updated_step = int(step or 0)
            if not rule.state_reason:
                rule.state_reason = str(reason or "post_train_bootstrap")
            bootstrapped_ids.append(rule.id)

        self.refresh_rule_confidence_scores(exploration=exploration)
        return {
            "initial_score": score_value,
            "pseudo_pulls": pseudo_pull_count,
            "bootstrapped_rule_ids": bootstrapped_ids,
            "num_bootstrapped": len(bootstrapped_ids),
            "reason": str(reason or "post_train_bootstrap"),
        }

    def confidence_bonus(
        self,
        rule: RuleRecord,
        *,
        exploration: float = DEFAULT_RULE_CONFIDENCE_BETA,
    ) -> float:
        total = max(1, int(self.total_pulls()))
        return float(exploration) * math.sqrt(
            math.log(total + 1.0) / max(1, int(rule.num_pulls or 0))
        )

    def finite_ucb_score(
        self,
        rule: RuleRecord,
        *,
        exploration: float = DEFAULT_RULE_CONFIDENCE_BETA,
    ) -> float:
        if rule.state not in ACTIVE_RULE_STATES:
            return float(rule.score_ema or 0.0)
        return float(rule.score_ema or 0.0) + self.confidence_bonus(
            rule,
            exploration=exploration,
        )

    def lcb_score(
        self,
        rule: RuleRecord,
        *,
        exploration: float = DEFAULT_RULE_CONFIDENCE_BETA,
    ) -> float:
        if rule.state not in ACTIVE_RULE_STATES:
            return float(rule.score_ema or 0.0)
        return float(rule.score_ema or 0.0) - self.confidence_bonus(
            rule,
            exploration=exploration,
        )

    def ucb_score(
        self,
        rule: RuleRecord,
        *,
        exploration: float = DEFAULT_RULE_CONFIDENCE_BETA,
    ) -> float:
        if rule.state in ACTIVE_RULE_STATES and int(rule.num_pulls or 0) <= 0:
            return float("inf")
        return self.finite_ucb_score(rule, exploration=exploration)

    def refresh_rule_confidence_scores(
        self,
        *,
        exploration: float = DEFAULT_RULE_CONFIDENCE_BETA,
    ) -> None:
        for rule in self.rules.values():
            if rule.state in ACTIVE_RULE_STATES:
                bonus = self.confidence_bonus(rule, exploration=exploration)
                rule.confidence_bonus = float(bonus)
                rule.ucb_score = float(rule.score_ema or 0.0) + bonus
                rule.lcb_score = float(rule.score_ema or 0.0) - bonus
            else:
                rule.confidence_bonus = None
                rule.ucb_score = None
                rule.lcb_score = None

    def select_rules_for_step(
        self,
        *,
        k: int,
        exploration: float = DEFAULT_RULE_CONFIDENCE_BETA,
        policy: str = "ucb",
        step: int = 0,
        random_seed: int = 42,
    ) -> List[RuleRecord]:
        pool = self.sampling_pool_rules()
        if not pool or int(k or 0) <= 0:
            return []
        target_k = min(len(pool), int(k))
        normalized_policy = str(policy or "ucb").strip().lower().replace("-", "_")
        if normalized_policy not in RULE_SELECTION_POLICIES:
            raise ValueError(
                f"Unknown rule selection policy {policy!r}; "
                f"expected one of: {', '.join(RULE_SELECTION_POLICIES)}"
            )

        def _selection_key(rule: RuleRecord) -> Tuple[float, float, int, str]:
            score = self.ucb_score(rule, exploration=exploration)
            finite_score = 1e12 if math.isinf(score) else score
            return (
                finite_score,
                float(rule.score_ema or 0.0),
                -int(rule.num_pulls or 0),
                rule.id,
            )

        if normalized_policy == "ucb":
            # Preserve the original RACE ordering exactly for backward
            # compatibility, including its deterministic tie-breaking.
            ranked = sorted(pool, key=_selection_key, reverse=True)
            return ranked[:target_k]

        stable_pool = sorted(pool, key=_rule_sort_key)
        if normalized_policy == "random":
            shuffled_pool = list(stable_pool)
            random.Random(int(random_seed) + int(step or 0)).shuffle(shuffled_pool)
            return shuffled_pool[:target_k]

        if normalized_policy == "greedy":
            # Score-only exploitation: unlike UCB, this gives no exploration
            # bonus to uncertain or never-pulled rules.
            ranked = sorted(
                stable_pool,
                key=lambda rule: (
                    -float(rule.score_ema or 0.0),
                    int(rule.created_step or 0),
                    int(rule.created_order or 0),
                    rule.id,
                ),
            )
            return ranked[:target_k]

        # Deterministic circular sweep over the current active pool. Advancing
        # by k each step implements round-robin without relying on score state.
        start = ((max(1, int(step or 1)) - 1) * target_k) % len(stable_pool)
        return [
            stable_pool[(start + offset) % len(stable_pool)]
            for offset in range(target_k)
        ]

    def render_playbook(
        self,
        *,
        rule_ids: Optional[Sequence[str]] = None,
        include_all_active: bool = False,
        include_value_scores: bool = True,
        exclude_rule_ids: Optional[Sequence[str]] = None,
        value_score_overrides: Optional[Dict[str, Optional[float]]] = None,
    ) -> str:
        selected_ids = {
            _clean_rule_id(rule_id)
            for rule_id in (rule_ids or [])
            if _clean_rule_id(rule_id)
        }
        excluded_ids = {
            _clean_rule_id(rule_id)
            for rule_id in (exclude_rule_ids or [])
            if _clean_rule_id(rule_id)
        }
        sections: Dict[str, List[Dict[str, Any]]] = {}
        active_family_rules = self.sampling_pool_rules()

        if include_all_active or rule_ids is None:
            visible_rules = active_family_rules
        else:
            visible_rules = [
                rule for rule in active_family_rules
                if rule.id in selected_ids
            ]

        if excluded_ids:
            visible_rules = [
                rule for rule in visible_rules
                if rule.id not in excluded_ids
            ]

        for rule in visible_rules:
            value_score = None
            if include_value_scores:
                if (
                    value_score_overrides is not None
                    and rule.id in value_score_overrides
                ):
                    value_score = value_score_overrides[rule.id]
                else:
                    value_score = self.playbook_value_score(rule)
            sections.setdefault(rule.section, []).append(
                rule.to_playbook_bullet(
                    value_score=value_score
                )
            )

        return format_playbook(sections, task=self.task)

    def render_active_playbook(self, *, include_value_scores: bool = True) -> str:
        return self.render_playbook(
            include_all_active=True,
            include_value_scores=include_value_scores,
        )

    def render_curator_playbook(
        self,
        *,
        sampled_rule_ids: Optional[Sequence[str]] = None,
        exploration: float = DEFAULT_RULE_CONFIDENCE_BETA,
        score_mode: str = "lcb",
        shuffle_seed: int = 42,
    ) -> str:
        _ = sampled_rule_ids
        normalized_mode = str(score_mode or "lcb").strip().lower().replace("-", "_")
        if normalized_mode not in CURATOR_SCORE_MODES:
            raise ValueError(
                f"Unknown curator score mode {score_mode!r}; "
                f"expected one of: {', '.join(CURATOR_SCORE_MODES)}"
            )

        if normalized_mode == "none":
            return self.render_active_playbook(include_value_scores=False)

        active_rules = self.sampling_pool_rules()
        value_scores = {
            rule.id: self.playbook_value_score(
                rule,
                exploration=float(exploration),
            )
            for rule in active_rules
        }
        if normalized_mode == "lcb":
            return self.render_playbook(
                include_all_active=True,
                include_value_scores=True,
                value_score_overrides=value_scores,
            )

        scored_rules = [
            rule for rule in active_rules
            if value_scores.get(rule.id) is not None
        ]
        source_indices = list(range(len(scored_rules)))
        shuffled_indices = list(source_indices)
        rng = random.Random(int(shuffle_seed))
        rng.shuffle(shuffled_indices)
        if (
            len(shuffled_indices) > 1
            and any(
                source_idx == shuffled_idx
                for source_idx, shuffled_idx in zip(
                    source_indices,
                    shuffled_indices,
                )
            )
        ):
            # Use a random cyclic derangement when the sampled permutation has
            # fixed points, ensuring no rule intentionally keeps its own score.
            offset = 1 + rng.randrange(len(shuffled_indices) - 1)
            shuffled_indices = [
                (source_idx + offset) % len(shuffled_indices)
                for source_idx in source_indices
            ]

        shuffled_overrides: Dict[str, Optional[float]] = {
            rule.id: value_scores.get(rule.id)
            for rule in active_rules
        }
        for target_rule, source_idx in zip(scored_rules, shuffled_indices):
            source_rule = scored_rules[source_idx]
            shuffled_overrides[target_rule.id] = value_scores[source_rule.id]

        return self.render_playbook(
            include_all_active=True,
            include_value_scores=True,
            value_score_overrides=shuffled_overrides,
        )

    def score_values(self) -> List[float]:
        return [float(rule.score_ema or 0.0) for rule in self.sampling_pool_rules()]

    def pulls_values(self) -> List[int]:
        return [int(rule.num_pulls or 0) for rule in self.sampling_pool_rules()]

    def ucb_values(
        self,
        *,
        exploration: float = DEFAULT_RULE_CONFIDENCE_BETA,
    ) -> List[float]:
        values = []
        for rule in self.sampling_pool_rules():
            values.append(float(self.finite_ucb_score(rule, exploration=exploration)))
        return values

    def lcb_values(
        self,
        *,
        exploration: float = DEFAULT_RULE_CONFIDENCE_BETA,
    ) -> List[float]:
        return [
            float(self.lcb_score(rule, exploration=exploration))
            for rule in self.sampling_pool_rules()
        ]

    def summary_metrics(
        self,
        *,
        sampled_rule_ids: Optional[Sequence[str]] = None,
        sampled_reward: float = 0.0,
        sampled_ema_delta_mean: float = 0.0,
        exploration: float = DEFAULT_RULE_CONFIDENCE_BETA,
    ) -> Dict[str, Any]:
        self.refresh_rule_confidence_scores(exploration=exploration)
        rule_score_values = sorted(self.score_values())
        rule_ucb_values = sorted(self.ucb_values(exploration=exploration))
        rule_lcb_values = sorted(self.lcb_values(exploration=exploration))
        total_rules = len(self.rules)
        sampling_pool_rules = self.sampling_pool_rules()

        def _percentile(values: List[float], q: float) -> float:
            if not values:
                return 0.0
            if len(values) == 1:
                return float(values[0])
            pos = (len(values) - 1) * q
            lower = int(math.floor(pos))
            upper = int(math.ceil(pos))
            if lower == upper:
                return float(values[lower])
            frac = pos - lower
            return float(values[lower] * (1.0 - frac) + values[upper] * frac)

        ema_mean = sum(rule_score_values) / len(rule_score_values) if rule_score_values else 0.0
        ucb_mean = (
            sum(rule_ucb_values) / len(rule_ucb_values)
            if rule_ucb_values else 0.0
        )
        lcb_mean = (
            sum(rule_lcb_values) / len(rule_lcb_values)
            if rule_lcb_values else 0.0
        )
        return {
            "rule_pool/num_total": int(total_rules),
            "rule_pool/num_active": int(len(sampling_pool_rules)),
            "rule_pool/num_families_active": int(len(self.family_active_root_ids())),
            "rule_pool/num_active_family_drafts": int(len(self.sampling_pool_rules())),
            "rule_pool/num_retired": int(
                sum(1 for rule in self.rules.values() if rule.state == "retired")
            ),
            "rule_pool/num_sampled": int(len(sampled_rule_ids or [])),
            "rule_score/ema_mean": round(float(ema_mean), 6),
            "rule_score/ema_p50": round(_percentile(rule_score_values, 0.5), 6),
            "rule_score/ema_p90": round(_percentile(rule_score_values, 0.9), 6),
            "rule_score/ema_max": round(float(rule_score_values[-1]), 6) if rule_score_values else 0.0,
            "rule_score/ucb_mean": round(float(ucb_mean), 6),
            "rule_score/ucb_p50": round(_percentile(rule_ucb_values, 0.5), 6),
            "rule_score/ucb_p90": round(_percentile(rule_ucb_values, 0.9), 6),
            "rule_score/ucb_max": round(float(rule_ucb_values[-1]), 6) if rule_ucb_values else 0.0,
            "rule_score/lcb_mean": round(float(lcb_mean), 6),
            "rule_score/lcb_p50": round(_percentile(rule_lcb_values, 0.5), 6),
            "rule_score/lcb_p90": round(_percentile(rule_lcb_values, 0.9), 6),
            "rule_score/lcb_max": round(float(rule_lcb_values[-1]), 6) if rule_lcb_values else 0.0,
            "rule_score/sampled_reward": round(float(sampled_reward or 0.0), 6),
            "rule_score/sampled_ema_delta_mean": round(float(sampled_ema_delta_mean or 0.0), 6),
            "rule_sampling/total_pulls": int(self.total_pulls()),
            "rule_sampling/zero_pull_rules": int(
                sum(1 for rule in sampling_pool_rules if int(rule.num_pulls or 0) <= 0)
            ),
        }

    def top_rules_rows(
        self,
        *,
        top_k: int = 20,
        exploration: float = DEFAULT_RULE_CONFIDENCE_BETA,
    ) -> List[Dict[str, Any]]:
        self.refresh_rule_confidence_scores(exploration=exploration)
        active = self.active_rules()

        def _rank_score(rule: RuleRecord) -> float:
            if rule.state in ACTIVE_RULE_STATES:
                score = self.ucb_score(rule, exploration=exploration)
                return 1e12 if math.isinf(score) else float(score)
            return float(rule.score_ema or 0.0)

        ranked = sorted(
            active,
            key=lambda rule: (
                _rank_score(rule),
                float(rule.score_ema or 0.0),
                int(rule.num_pulls or 0),
                rule.id,
            ),
            reverse=True,
        )
        rows: List[Dict[str, Any]] = []
        for rank, rule in enumerate(ranked[:max(0, int(top_k or 0))], start=1):
            ucb_score = self.ucb_score(rule, exploration=exploration) if rule.state in ACTIVE_RULE_STATES else rule.ucb_score
            if math.isinf(ucb_score):
                ucb_score = 1e12
            lcb_score = (
                self.lcb_score(rule, exploration=exploration)
                if rule.state in ACTIVE_RULE_STATES
                else rule.lcb_score
            )
            rows.append({
                "rank": rank,
                "rule_id": rule.id,
                "state": rule.state,
                "section": rule.section,
                "parent_id": rule.parent_id or "",
                "root_rule_id": self.family_root_id(rule),
                "score_ema": round(float(rule.score_ema or 0.0), 6),
                "last_ema_delta": round(float(rule.last_ema_delta or 0.0), 6),
                "ucb_score": round(float(ucb_score or 0.0), 6),
                "lcb_score": None if lcb_score is None else round(float(lcb_score), 6),
                "confidence_bonus": (
                    None
                    if rule.confidence_bonus is None
                    else round(float(rule.confidence_bonus), 6)
                ),
                "num_pulls": int(rule.num_pulls or 0),
                "helpful": int(rule.helpful or 0),
                "harmful": int(rule.harmful or 0),
                "last_reward": None if rule.last_reward is None else round(float(rule.last_reward), 6),
                "text_preview": re.sub(r"\s+", " ", rule.text).strip()[:240],
            })
        return rows
