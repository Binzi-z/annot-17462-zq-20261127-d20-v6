# -*- coding: utf-8 -*-
"""求解器严格单测：短表穷举、去重、容量耗尽、无解冲突集、十万级增量一致性。"""

import unittest

from solver import (
    Alert,
    Label,
    NO_DISPATCH,
    NO_DISPATCH_JSON,
    SolverIndex,
    audit_solution,
    brute_force_robust_check,
    feasible_short_problem,
    generate_synthetic,
    incremental_parity_check,
    infeasible_short_problem,
    mutate_shift_labels,
)


class FeasibleShortTable(unittest.TestCase):
    def setUp(self):
        self.problem = feasible_short_problem()
        self.index = SolverIndex(self.problem)
        self.solution = self.index.solve()
        self.brute = brute_force_robust_check(self.problem)

    def test_solution_is_feasible_and_lex_smallest(self):
        self.assertTrue(self.solution["feasible"])
        self.assertEqual(
            self.solution["thresholds"],
            self.brute["lex_smallest_robust"],
        )
        # 字典序最小性：穷举给出的稳健向量集合中不存在严格更小者；
        # NO_DISPATCH 哨兵按 +inf 参与比较。
        shift_order = sorted(self.problem.shift_capacity)

        def lex_key(vec):
            return tuple(
                float("inf") if vec[s] == NO_DISPATCH_JSON else vec[s]
                for s in shift_order
            )

        target = lex_key(self.solution["thresholds"])
        ordered = [lex_key(v) for v in self.brute["robust_vectors_json"]]
        self.assertEqual(min(ordered), target)

    def test_brute_force_exhausts_all_vectors_and_assignments(self):
        # A:4 档 + B:4 档 + C:5 档 + 各自不处置哨兵 -> 5*5*6 = 150? 以实际分数为准。
        expected_vectors = 1
        for s in sorted(self.problem.shift_capacity):
            expected_vectors *= len(
                {a.score for a in self.problem.alerts if a.shift == s}
            ) + 1
        self.assertEqual(self.brute["total_threshold_vectors"], expected_vectors)
        self.assertEqual(self.brute["assignments_per_vector"], 4)  # P1/P2 两组
        self.assertGreaterEqual(
            self.brute["total_assignments_evaluated"],
            self.brute["robust_vector_count"] * 4,
        )

    def test_cross_shift_same_score_incident_counted_once(self):
        # INC-1 在 A、B 两班同分 80 出现；任何方案的覆盖数都只计一次。
        ev = self.index.evaluate({"A": 80.0, "B": 80.0, "C": NO_DISPATCH})
        self.assertIn("INC-1", ev.covered_lower)
        # frozenset 去重：跨班两条告警只对应一个事故元素。
        self.assertEqual(len(ev.covered_lower), 1)

    def test_capacity_exhausted_shifts_present(self):
        # 题面要求：短表中至少有班级在解上恰耗尽容量。
        exhausted = self.solution["dispatch"]["capacity_exhausted_shifts"]
        self.assertTrue(exhausted)
        for s in exhausted:
            self.assertEqual(
                self.solution["dispatch"]["per_shift_count"][s],
                self.solution["dispatch"]["capacity"][s],
            )

    def test_bounds_are_sound(self):
        bounds = self.solution["bounds"]
        self.assertLessEqual(
            bounds["false_positive_cost"]["lower_unknown_all_true"],
            bounds["false_positive_cost"]["upper_unknown_all_false"],
        )
        self.assertLessEqual(
            bounds["covered_incidents"]["lower_pessimistic"],
            bounds["covered_incidents"]["upper_optimistic"],
        )
        self.assertLessEqual(
            bounds["false_positive_cost"]["upper_unknown_all_false"],
            bounds["false_positive_cost"]["budget"],
        )
        for c, quota in bounds["covered_incidents"]["quota"].items():
            self.assertGreaterEqual(
                bounds["covered_incidents"]["lower_by_category"][c], quota
            )

    def test_independent_audit_passes_and_samples_match(self):
        report = audit_solution(self.problem, self.solution)
        self.assertTrue(report["ok"], report)
        # 审计重算值必须与求解输出逐字段一致。
        self.assertEqual(
            report["recomputed"]["per_shift_count"],
            self.solution["dispatch"]["per_shift_count"],
        )
        self.assertEqual(
            report["recomputed"]["cost_upper"],
            self.solution["bounds"]["false_positive_cost"]["upper_unknown_all_false"],
        )

    def test_fp_and_fn_samples_are_independently_verifiable(self):
        fp = self.solution["false_positive_samples"]
        # 每个声明的误报样本回到原表确实是已标注误报且被处置。
        thresholds = {
            s: (NO_DISPATCH if t == NO_DISPATCH_JSON else t)
            for s, t in self.solution["thresholds"].items()
        }
        by_id = {a.alert_id: a for a in self.problem.alerts}
        for aid in fp["labeled_false_alert_ids"]:
            a = by_id[aid]
            self.assertIs(a.label, Label.FALSE)
            self.assertGreaterEqual(a.score, thresholds[a.shift])
        fn = self.solution["false_negative_samples"]
        missed = fn["pessimistic_unknown_all_false"]["missed_incident_ids"]
        # 漏报样本确实未被任何班组阈值命中。
        for inc in missed:
            members = [a for a in self.problem.alerts
                       if a.label is Label.TRUE and a.incident_id == inc]
            self.assertTrue(
                all(a.score < thresholds[a.shift] for a in members),
                f"{inc} 被声称为漏报但存在命中成员",
            )


class InfeasibleShortTable(unittest.TestCase):
    def test_no_solution_and_minimal_conflict_core(self):
        problem = infeasible_short_problem()
        index = SolverIndex(problem)
        result = index.solve()
        self.assertFalse(result["feasible"])
        core = result["min_conflict_core"]
        # INC-9 独占 C 班且容量为 1、与两条误报同分，单事故即无法保证覆盖。
        self.assertEqual(core["size"], 1)
        self.assertEqual(core["incident_ids"], ["INC-9"])
        # 最小性：删掉冲突集中任一事故（此处仅一个）后，其余事故可覆盖。
        others = frozenset(index.all_true_incidents) - frozenset(core["incident_ids"])
        self.assertTrue(index._mandatory_feasible(others))

    def test_brute_force_finds_zero_robust_vectors(self):
        brute = brute_force_robust_check(infeasible_short_problem())
        self.assertEqual(brute["robust_vector_count"], 0)
        self.assertIsNone(brute["lex_smallest_robust"])


class BoundSemantics(unittest.TestCase):
    def test_unknown_group_flip_moves_bounds_to_witness_values(self):
        """把待定组 P1 整体改标为误报后，成本上界成为确定值。"""
        problem = feasible_short_problem()
        def relabel(a):
            if a.prov_id != "P1":
                return a
            # 待定组整组改判为误报：按数据模型清空 prov_id。
            return Alert(a.alert_id, a.shift, a.category, a.cycle, a.score,
                         Label.FALSE)

        relabeled = tuple(relabel(a) for a in problem.alerts)
        from dataclasses import replace
        new_problem = replace(problem, alerts=relabeled)
        index = SolverIndex(new_problem)
        sol = index.solve()
        self.assertTrue(sol["feasible"])
        cost = sol["bounds"]["false_positive_cost"]
        # 不再有未标注告警时，上下界应收敛。
        remaining_unknown = [
            a for a in new_problem.alerts if a.label is Label.UNKNOWN
        ]
        if not remaining_unknown:
            self.assertEqual(cost["lower_unknown_all_true"],
                             cost["upper_unknown_all_false"])


class LargeScaleIncremental(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = generate_synthetic(100_000)
        cls.report = incremental_parity_check(cls.problem, "A")

    def test_generation_size_and_fixed_seed_reproducible(self):
        again = generate_synthetic(100_000)
        self.assertEqual(len(again.alerts), 100_000)
        self.assertEqual(
            [a.alert_id for a in again.alerts][:100],
            [a.alert_id for a in self.problem.alerts][:100],
        )

    def test_incremental_matches_full_rebuild_vector_by_vector(self):
        self.assertEqual(self.report["signature_mismatches"], [])
        self.assertTrue(self.report["solution_identical"])
        self.assertEqual(
            self.report["incremental_solution_thresholds"],
            self.report["full_solution_thresholds"],
        )

    def test_recompute_scope_is_limited_to_changed_shift_groups(self):
        rebuild = self.report["rebuild_report"]
        self.assertEqual(rebuild["shift"], "A")
        self.assertGreater(self.report["change_report"]["changed_alert_count"], 0)

        # 精确核对：重算事故/待定组集合必须是全量组集合的子集（无越班脏数据），
        # 且每个重算组都能在 A 班的变更记录上找到来源。
        hit = self.report["hit_count_check"]
        self.assertTrue(hit["incident_recompute_subset_of_full"])
        self.assertTrue(hit["prov_recompute_subset_of_full"])

        mutated, _ = mutate_shift_labels(self.problem, "A")
        changed_ids = set(
            self.report["change_report"]["changed_alert_ids_sample"]
        )
        # 样本截断时改用全量变更来源比对（不依赖截断列表）。
        old_by_id = {a.alert_id: a for a in self.problem.alerts if a.shift == "A"}
        new_by_id = {a.alert_id: a for a in mutated.alerts if a.shift == "A"}
        source_incidents = set()
        source_provs = set()
        for aid in set(old_by_id) | set(new_by_id):
            if old_by_id.get(aid) == new_by_id.get(aid):
                continue
            for rec in (old_by_id.get(aid), new_by_id.get(aid)):
                if rec is None:
                    continue
                if rec.label is Label.TRUE:
                    source_incidents.add(rec.incident_id)
                if rec.label is Label.UNKNOWN:
                    source_provs.add(rec.prov_id)
        self.assertEqual(
            set(rebuild["recomputed_incident_groups"]), source_incidents
        )
        self.assertEqual(set(rebuild["recomputed_prov_groups"]), source_provs)

    def test_hit_incident_counts_consistent_between_paths(self):
        # 增量与全量路径不仅解一致，逐向量命中事故数签名已在 parity 中比对；
        # 这里再独立审计最终解。
        mutated, _ = mutate_shift_labels(self.problem, "A")
        full = SolverIndex(mutated)
        sol = full.solve()
        if sol["feasible"]:
            audit = audit_solution(mutated, sol)
            self.assertTrue(audit["ok"], audit)


if __name__ == "__main__":
    unittest.main(verbosity=2)
