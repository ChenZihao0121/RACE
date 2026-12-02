import unittest

from race.curator import (
    LCB_SCORE_GUIDANCE,
    NO_SCORE_GUIDANCE,
    _apply_curator_score_guidance,
)
from race.playbook_utils import apply_curator_operations, get_playbook_stats, parse_playbook
from race.prompts import (
    ACE_AGENT_USER_PROMPT,
    ACE_AGENT_USER_PROMPT_WITH_REFLECTION,
    ACE_PAPERSEARCHQA_AGENT_USER_PROMPT,
    ACE_PAPERSEARCHQA_AGENT_USER_PROMPT_WITH_REFLECTION,
)
from race.rule_store import RuleRecord, RuleStore
from race.train import (
    EXPERIMENT_SKIP_PERFECT_PRETRAIN_AND_FAILED_CURATOR,
    _normalize_experiments,
    _resolve_curator_commit_state,
    _compute_rule_bootstrap_score,
    _compute_rule_sampling_reward,
    _reflector_retry_acceptance_reason,
    _resolve_post_train_finalization,
    _resolve_rule_sampling_budget,
    build_arg_parser,
)


class RuleValuationLogicTests(unittest.TestCase):
    def test_experiment_parser_accepts_and_ignores_legacy_flags(self) -> None:
        parser = build_arg_parser()

        args = parser.parse_args([
            "--experiment", "skip-perfect-pretrain-and-failed-curator",
            "--experiment", " skip-perfect-pretrain-and-failed-curator , ",
        ])

        self.assertEqual(_normalize_experiments(args.experiment), [])

    def test_experiment_normalization_rejects_unknown_tags(self) -> None:
        with self.assertRaises(ValueError):
            _normalize_experiments(["unknown-experiment"])

    def test_rule_sampling_budget_uses_floor_sqrt(self) -> None:
        expected = {
            0: 0,
            1: 1,
            2: 1,
            15: 3,
            16: 4,
        }
        for pool_size, sample_k in expected.items():
            with self.subTest(pool_size=pool_size):
                budget = _resolve_rule_sampling_budget(pool_size=pool_size)
                self.assertEqual(budget["resolved_k"], sample_k)
                self.assertEqual(budget["sample_k"], sample_k)

    def test_select_rules_for_step_uses_ucb_without_latest_priority(self) -> None:
        store = RuleStore(
            task="papersearchqa",
            rules=[
                RuleRecord(
                    id="rule-0001",
                    section="others",
                    text="high value older rule",
                    created_step=1,
                    created_order=0,
                    score_ema=0.9,
                    num_pulls=10,
                ),
                RuleRecord(
                    id="rule-0002",
                    section="others",
                    text="low value newest rule",
                    created_step=99,
                    created_order=99,
                    score_ema=0.1,
                    num_pulls=100,
                ),
                RuleRecord(
                    id="rule-0003",
                    section="others",
                    text="medium value middle rule",
                    created_step=2,
                    created_order=1,
                    score_ema=0.7,
                    num_pulls=8,
                ),
            ],
        )
        store.refresh_rule_confidence_scores()

        selected = store.select_rules_for_step(k=1)

        self.assertEqual([rule.id for rule in selected], ["rule-0001"])

    def test_selection_policy_controls_are_deterministic_and_distinct(self) -> None:
        store = RuleStore(
            task="papersearchqa",
            rules=[
                RuleRecord(
                    id=f"rule-{idx:04d}",
                    section="others",
                    text=f"rule {idx}",
                    created_order=idx,
                    score_ema=float(idx) / 10.0,
                    num_pulls=idx,
                )
                for idx in range(1, 7)
            ],
        )
        store.refresh_rule_confidence_scores()

        greedy = store.select_rules_for_step(k=2, policy="greedy", step=1)
        self.assertEqual(
            [rule.id for rule in greedy],
            ["rule-0006", "rule-0005"],
        )

        random_first = store.select_rules_for_step(
            k=3,
            policy="random",
            step=3,
            random_seed=2026,
        )
        random_repeat = store.select_rules_for_step(
            k=3,
            policy="random",
            step=3,
            random_seed=2026,
        )
        self.assertEqual(
            [rule.id for rule in random_first],
            [rule.id for rule in random_repeat],
        )

        round_robin_step_1 = store.select_rules_for_step(
            k=2,
            policy="round_robin",
            step=1,
        )
        round_robin_step_2 = store.select_rules_for_step(
            k=2,
            policy="round_robin",
            step=2,
        )
        self.assertEqual(
            [rule.id for rule in round_robin_step_1],
            ["rule-0001", "rule-0002"],
        )
        self.assertEqual(
            [rule.id for rule in round_robin_step_2],
            ["rule-0003", "rule-0004"],
        )

    def test_curator_score_modes_remove_or_shuffle_lcb_only(self) -> None:
        store = RuleStore(
            task="papersearchqa",
            rules=[
                RuleRecord(
                    id=f"rule-{idx:04d}",
                    section="others",
                    text=f"rule text {idx}",
                    created_order=idx,
                    score_ema=0.1 * idx,
                    num_pulls=idx,
                )
                for idx in range(1, 5)
            ],
        )
        store.refresh_rule_confidence_scores(exploration=0.2)

        true_lcb = store.render_curator_playbook(
            exploration=0.2,
            score_mode="lcb",
        )
        no_score = store.render_curator_playbook(
            exploration=0.2,
            score_mode="none",
        )
        shuffled = store.render_curator_playbook(
            exploration=0.2,
            score_mode="shuffled",
            shuffle_seed=2026,
        )
        shuffled_repeat = store.render_curator_playbook(
            exploration=0.2,
            score_mode="shuffled",
            shuffle_seed=2026,
        )

        self.assertNotIn("Value Score=", no_score)
        self.assertEqual(get_playbook_stats(true_lcb)["total_bullets"], 4)
        self.assertEqual(get_playbook_stats(no_score)["total_bullets"], 4)
        self.assertEqual(shuffled, shuffled_repeat)

        true_entries = {
            bullet["id"]: bullet["value_score"]
            for bullets in parse_playbook(
                true_lcb,
                task="papersearchqa",
            ).values()
            for bullet in bullets
        }
        shuffled_entries = {
            bullet["id"]: bullet["value_score"]
            for bullets in parse_playbook(
                shuffled,
                task="papersearchqa",
            ).values()
            for bullet in bullets
        }
        self.assertEqual(
            sorted(true_entries.values()),
            sorted(shuffled_entries.values()),
        )
        self.assertTrue(
            all(
                true_entries[rule_id] != shuffled_entries[rule_id]
                for rule_id in true_entries
            )
        )

    def test_no_score_curator_prompt_removes_lcb_guidance(self) -> None:
        prompt = f"Header\n{LCB_SCORE_GUIDANCE}\nFooter"

        no_score_prompt = _apply_curator_score_guidance(prompt, "none")
        shuffled_prompt = _apply_curator_score_guidance(prompt, "shuffled")

        self.assertNotIn(LCB_SCORE_GUIDANCE, no_score_prompt)
        self.assertIn(NO_SCORE_GUIDANCE, no_score_prompt)
        self.assertEqual(shuffled_prompt, prompt)

    def test_ablation_flags_default_to_original_race(self) -> None:
        args = build_arg_parser().parse_args([])

        self.assertEqual(args.rule_selection_policy, "ucb")
        self.assertEqual(args.curator_score_mode, "lcb")
        self.assertEqual(args.ablation_seed, 42)

    def test_render_playbook_supports_full_minus_sampled_and_empty_result(self) -> None:
        store = RuleStore(
            task="papersearchqa",
            rules=[
                RuleRecord(
                    id="rule-0001",
                    section="others",
                    text="only rule",
                    created_order=0,
                ),
            ],
        )

        rendered = store.render_playbook(
            include_all_active=True,
            exclude_rule_ids=["rule-0001"],
        )

        self.assertEqual(get_playbook_stats(rendered)["total_bullets"], 0)
        self.assertNotIn("rule-0001", rendered)

    def test_render_active_playbook_value_score_uses_lcb(self) -> None:
        store = RuleStore(
            task="papersearchqa",
            rules=[
                RuleRecord(
                    id="rule-0001",
                    section="others",
                    text="value-scored rule",
                    created_order=0,
                    score_ema=0.8,
                    num_pulls=2,
                ),
            ],
        )
        store.refresh_rule_confidence_scores(exploration=0.5)
        rule = store.get("rule-0001")
        self.assertIsNotNone(rule)
        rendered = store.render_active_playbook()

        self.assertIn(f"Value Score={float(rule.lcb_score):.6f}", rendered)
        self.assertNotIn(f"Value Score={float(rule.score_ema):.6f}", rendered)

    def test_apply_curator_operations_allows_append_style_modify(self) -> None:
        playbook = """## SEARCH STRATEGIES

- [rule-0001] Start broad, then narrow using entity names.

## EVIDENCE SYNTHESIS

## DOMAIN KNOWLEDGE

## COMMON MISTAKES

## OTHERS"""

        expanded_content = (
            "Start broad, then narrow using entity names, then add a targeted "
            "confirmatory query before concluding."
        )
        updated_playbook, next_global_id = apply_curator_operations(
            playbook,
            [
                {
                    "type": "MODIFY",
                    "bullet_id": "rule-0001",
                    "content": expanded_content,
                }
            ],
            next_global_id=2,
        )

        parsed = parse_playbook(updated_playbook, task="papersearchqa")
        bullet = parsed["search_strategies"][0]

        self.assertEqual(next_global_id, 2)
        self.assertEqual(get_playbook_stats(updated_playbook)["total_bullets"], 1)
        self.assertEqual(len(parsed["search_strategies"]), 1)
        self.assertEqual(bullet["id"], "rule-0001")
        self.assertEqual(bullet["text"], expanded_content)

    def test_bootstrap_score_formula_matches_seed_delta(self) -> None:
        cases = [
            ((0.0, 1.0), 1.0),
            ((1.0, 1.0), 0.5),
            ((1.0, 0.0), 0.0),
            ((0.25, 0.75), 0.75),
        ]
        for (pre_score, post_score), expected in cases:
            with self.subTest(pre_score=pre_score, post_score=post_score):
                result = _compute_rule_bootstrap_score(
                    pre_score=pre_score,
                    post_score=post_score,
                )
                self.assertAlmostEqual(result["bootstrap_score"], expected, places=6)

    def test_sampling_reward_formula_stays_bounded(self) -> None:
        cases = [
            ((1.0, 0.0), 1.0),
            ((0.0, 1.0), 0.0),
            ((0.2, 0.8), 0.2),
            ((0.5, 0.5), 0.5),
        ]
        for (full_seed_score, sub_score), expected in cases:
            with self.subTest(full_seed_score=full_seed_score, sub_score=sub_score):
                result = _compute_rule_sampling_reward(
                    full_seed_score=full_seed_score,
                    sub_score=sub_score,
                )
                self.assertAlmostEqual(result["reward"], expected, places=6)
                self.assertGreaterEqual(result["reward"], 0.0)
                self.assertLessEqual(result["reward"], 1.0)

    def test_reflector_retry_acceptance_uses_avg_improvement(self) -> None:
        self.assertEqual(
            _reflector_retry_acceptance_reason(
                reference_avg_score=0.4,
                retry_avg_score=0.8,
            ),
            "retry_avg_gt_prev",
        )
        self.assertEqual(
            _reflector_retry_acceptance_reason(
                reference_avg_score=0.4,
                retry_avg_score=1.0,
            ),
            "retry_avg_eq_one",
        )
        self.assertEqual(
            _reflector_retry_acceptance_reason(
                reference_avg_score=0.7,
                retry_avg_score=0.7,
            ),
            "",
        )

    def test_default_agent_prompts_match_non_retry_path(self) -> None:
        self.assertNotIn("**Reflection:**", ACE_AGENT_USER_PROMPT)
        self.assertNotIn("{reflection}", ACE_AGENT_USER_PROMPT)
        self.assertNotIn("**Reflection:**", ACE_PAPERSEARCHQA_AGENT_USER_PROMPT)
        self.assertNotIn("{reflection}", ACE_PAPERSEARCHQA_AGENT_USER_PROMPT)

    def test_reflector_retry_agent_prompts_keep_reflection_block(self) -> None:
        self.assertIn("**Reflection:**", ACE_AGENT_USER_PROMPT_WITH_REFLECTION)
        self.assertIn("{reflection}", ACE_AGENT_USER_PROMPT_WITH_REFLECTION)
        self.assertIn("**Reflection:**", ACE_PAPERSEARCHQA_AGENT_USER_PROMPT_WITH_REFLECTION)
        self.assertIn("{reflection}", ACE_PAPERSEARCHQA_AGENT_USER_PROMPT_WITH_REFLECTION)

    def test_post_train_finalization_skips_last_attempt_after_retry_exhaustion(self) -> None:
        exhausted = _resolve_post_train_finalization(
            curator_ran=True,
            accepted=False,
            acceptance_reason="",
            attempts_executed=3,
            max_attempts=3,
        )
        self.assertFalse(exhausted["committed"])
        self.assertEqual(
            exhausted["acceptance_reason"],
            "max_retry_exhausted_skip_last_experiment",
        )

        skipped = _resolve_post_train_finalization(
            curator_ran=False,
            accepted=False,
            acceptance_reason="",
            attempts_executed=1,
            max_attempts=3,
        )
        self.assertTrue(skipped["committed"])
        self.assertEqual(skipped["acceptance_reason"], "curator_not_due")

        skipped_failed_commit = _resolve_post_train_finalization(
            curator_ran=True,
            accepted=False,
            acceptance_reason="",
            attempts_executed=3,
            max_attempts=3,
            commit_last_failed_attempt=False,
        )
        self.assertFalse(skipped_failed_commit["committed"])
        self.assertEqual(
            skipped_failed_commit["acceptance_reason"],
            "max_retry_exhausted_skip_last_experiment",
        )

    def test_sampling_update_stays_on_old_draft_when_rule_is_modified(self) -> None:
        store = RuleStore(
            task="papersearchqa",
            rules=[
                RuleRecord(
                    id="rule-0001",
                    section="others",
                    text="old rule",
                    created_order=0,
                    score_ema=0.2,
                    num_pulls=2,
                ),
            ],
            next_rule_index=2,
        )
        store.refresh_rule_confidence_scores()

        update = store.update_sampled_rule_scores(
            ["rule-0001"],
            reward=0.8,
            alpha=0.2,
            step=1,
        )
        self.assertEqual(update["num_updated"], 1)
        old_rule = store.get("rule-0001")
        self.assertIsNotNone(old_rule)
        self.assertAlmostEqual(old_rule.score_ema, 0.32, places=6)

        results = store.apply_curator_operations(
            [
                {
                    "type": "MODIFY",
                    "bullet_id": "rule-0001",
                    "content": "new rule draft",
                }
            ],
            step=2,
        )
        new_rule_id = results[0]["rule_id"]
        new_rule = store.get(new_rule_id)

        self.assertEqual(old_rule.state, "retired")
        self.assertAlmostEqual(old_rule.score_ema, 0.32, places=6)
        self.assertIsNotNone(new_rule)
        self.assertEqual(new_rule.state, "active")
        self.assertAlmostEqual(new_rule.score_ema, 0.0, places=6)

        bootstrap = store.bootstrap_rule_scores(
            [new_rule_id],
            initial_score=0.6,
            pseudo_pulls=1,
            step=2,
        )
        self.assertEqual(bootstrap["num_bootstrapped"], 1)
        self.assertAlmostEqual(store.get(new_rule_id).score_ema, 0.6, places=6)
        self.assertAlmostEqual(old_rule.score_ema, 0.32, places=6)

    def test_failed_curator_state_restores_pre_curator_baseline_and_skips_bootstrap(self) -> None:
        base_store = RuleStore(
            task="papersearchqa",
            rules=[
                RuleRecord(
                    id="rule-0001",
                    section="others",
                    text="baseline rule",
                    created_order=0,
                    score_ema=0.4,
                    num_pulls=3,
                ),
            ],
            next_rule_index=2,
        )
        base_store.refresh_rule_confidence_scores()
        playbook_before = base_store.render_active_playbook()

        attempted_store = base_store.clone()
        attempted_results = attempted_store.apply_curator_operations(
            [
                {
                    "type": "ADD",
                    "section": "others",
                    "content": "failed curator rule",
                }
            ],
            step=2,
        )
        attempted_created_rule_ids = [
            item["rule_id"]
            for item in attempted_results
            if item.get("status") in {"created_rule", "created_rule_version"}
        ]
        attempted_playbook = attempted_store.render_active_playbook()
        self.assertTrue(attempted_created_rule_ids)
        self.assertNotEqual(attempted_store.to_dict(), base_store.to_dict())

        resolved_state = _resolve_curator_commit_state(
            committed=False,
            playbook_before_curator=playbook_before,
            base_rule_store_before_curator=base_store,
            base_next_global_id_before_curator=base_store.next_rule_index,
            last_attempt_playbook=attempted_playbook,
            last_attempt_rule_store=attempted_store,
            last_attempt_next_global_id=attempted_store.next_rule_index,
            last_attempt_operations=[{"type": "ADD", "content": "failed curator rule"}],
            last_attempt_rule_operation_results=attempted_results,
            last_attempt_created_rule_ids=attempted_created_rule_ids,
            last_attempt_curator_playbook_updated=True,
        )

        self.assertEqual(resolved_state["operations"], [])
        self.assertEqual(resolved_state["rule_operation_results"], [])
        self.assertEqual(resolved_state["created_rule_ids"], [])
        self.assertFalse(resolved_state["playbook_updated"])
        self.assertEqual(resolved_state["playbook"], playbook_before)
        self.assertEqual(
            resolved_state["rule_store"].to_dict(),
            base_store.to_dict(),
        )
        self.assertEqual(
            resolved_state["next_global_id"],
            base_store.next_rule_index,
        )

        bootstrapped_rule_ids = []
        if resolved_state["rule_store"] is not None and resolved_state["created_rule_ids"]:
            bootstrap = resolved_state["rule_store"].bootstrap_rule_scores(
                resolved_state["created_rule_ids"],
                initial_score=0.7,
                pseudo_pulls=1,
                step=2,
            )
            bootstrapped_rule_ids = bootstrap["bootstrapped_rule_ids"]
        self.assertEqual(bootstrapped_rule_ids, [])


if __name__ == "__main__":
    unittest.main()
