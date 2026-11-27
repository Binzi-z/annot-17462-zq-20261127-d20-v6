# -*- coding: utf-8 -*-
"""
Windows 离线安全值班 —— 高风险告警处置阈值求解器
==================================================

只使用 Python 3.12 标准库。所有判定都可以从原始告警记录重新独立验算。

问题模型
--------
* 每条告警 :class:`Alert` 属于一个处置班组 ``shift``、一个高风险类别 ``category``、
  一个处置周期 ``cycle``、一个风险分 ``score``，标签为 真事故 / 误报 / 未标注。
* 若干条告警可以通过 ``incident_id`` 归并为同一个真实事故；同一事故在同一处置周期
  无论被多少条告警、多少个班组命中，覆盖统计只计一次。
* 未标注告警按 ``prov_id`` 归并成“待定组”，整组在一次标签赋值中只能取同一个标签。
* 每个班组选择一个分数阈值（只允许取该班组实际出现过的分数，或“本班不处置”）：
  分数不低于阈值的告警进入处置。
* 三类硬约束必须同时成立，且对未标注标签的**任意可行赋值**都成立（稳健）：
    1. 班组容量：每个班组处置条数不超过容量；
    2. 每类高风险保底覆盖：每个类别被命中的事故数不低于保底值（悲观赋值下仍满足）；
    3. 分层误报成本：按告警分数所在成本层求和，不超过预算（悲观赋值下仍满足）。
* 在全部稳健可行的阈值向量中，输出字典序最小的一个（班组按 id 排序，阈值按数值
  升序，“本班不处置”排在最后）。
* 无解时输出最小冲突事故集：规模最小的、已标注真事故子集，使其“必须被覆盖”的
  派生问题在同样的容量/成本约束下仍然无解。

审计友好性
----------
* :func:`audit_solution` 不读取求解过程中的任何预聚合，直接扫描原始告警重算。
* :func:`brute_force_robust_check` 对短表穷举全部阈值向量 × 全部未知标签赋值，
  用于交叉验证求解器给出的上下界与字典序最小性。
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass, replace
from enum import Enum
from itertools import combinations, product
from typing import Optional

# “本班不处置”哨兵：阈值取它时该班组一条告警都不处置。
NO_DISPATCH = math.inf
NO_DISPATCH_JSON = "NO_DISPATCH"

# 样本清单在大规模数据下的截断长度（短表不受此限制）。
SAMPLE_CAP = 20


class Label(str, Enum):
    """告警真值标签。"""

    TRUE = "true"        # 已标注：真实事故记录
    FALSE = "false"      # 已标注：误报
    UNKNOWN = "unknown"  # 未标注，需要按可行的最坏标签组合界定上下界


@dataclass(frozen=True)
class Alert:
    """一条高风险告警记录。

    incident_id 仅真事故告警使用；prov_id 仅未标注告警使用（同组同标签）。
    """

    alert_id: str
    shift: str
    category: str
    cycle: str
    score: float
    label: Label
    incident_id: Optional[str] = None
    prov_id: Optional[str] = None


@dataclass(frozen=True)
class Problem:
    """一次求解的完整输入（固定单一处置周期）。"""

    alerts: tuple[Alert, ...]
    shift_capacity: dict[str, int]
    category_quota: dict[str, int]
    tier_cost: dict[float, float]   # 分数层 -> 该层每条误报的成本
    fp_budget: float                # 分层误报成本总预算
    cycle: str

    def validate(self) -> None:
        """输入一致性检查；任何审计方都可以先跑这一步。"""
        if not self.alerts:
            raise ValueError("告警集合为空")
        ids = [a.alert_id for a in self.alerts]
        if len(set(ids)) != len(ids):
            raise ValueError("alert_id 存在重复")
        for a in self.alerts:
            if a.cycle != self.cycle:
                raise ValueError(f"本求解器固定单周期，发现越界周期: {a.alert_id}")
            if a.shift not in self.shift_capacity:
                raise ValueError(f"告警 {a.alert_id} 的班组无容量配置")
            if a.category not in self.category_quota:
                raise ValueError(f"告警 {a.alert_id} 的类别无保底配置")
            if a.score not in self.tier_cost:
                raise ValueError(f"告警 {a.alert_id} 的分数 {a.score} 缺分层成本")
            if a.label is Label.TRUE and not a.incident_id:
                raise ValueError(f"真事故告警 {a.alert_id} 缺 incident_id")
            if a.label is Label.UNKNOWN and not a.prov_id:
                raise ValueError(f"未标注告警 {a.alert_id} 缺 prov_id")
            if a.label is Label.FALSE and (a.incident_id or a.prov_id):
                raise ValueError(f"误报告警 {a.alert_id} 不应携带事故/待定组 id")
        prov_cat: dict[str, str] = {}
        for a in self.alerts:
            if a.label is Label.UNKNOWN:
                if a.prov_id in prov_cat and prov_cat[a.prov_id] != a.category:
                    raise ValueError(f"待定组 {a.prov_id} 跨类别，无法整组赋值")
                prov_cat[a.prov_id] = a.category
        if any(q < 0 for q in self.category_quota.values()):
            raise ValueError("保底覆盖不能为负")


# --------------------------------------------------------------------------- #
# 预聚合：每个班组按分数门槛做前缀累计，求解时只做集合/数值拼接，不再扫全表。
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class LevelAgg:
    """某个班组在某个阈值下，处置集合（score >= threshold）的全部聚合量。"""

    level: int
    threshold: float
    count: int
    false_count: int
    unknown_count: int
    false_cost: float                       # 已标注误报的分层成本（确定发生）
    unknown_fp_cost: float                  # 未标注若全部为误报时的追加成本
    true_incidents: frozenset[str]
    unknown_provs: frozenset[str]
    true_by_category: dict[str, frozenset[str]]
    prov_by_category: dict[str, frozenset[str]]
    true_alert_ids: frozenset[str]
    false_alert_ids: frozenset[str]
    unknown_alert_ids: frozenset[str]


class ShiftTable:
    """一个班组的全部可选阈值及其前缀聚合（阈值 = 实际分数升序 + 不处置哨兵）。"""

    __slots__ = ("shift_id", "thresholds", "levels", "_idx")

    def __init__(self, shift_id: str, thresholds: tuple[float, ...],
                 levels: tuple[LevelAgg, ...]):
        self.shift_id = shift_id
        self.thresholds = thresholds
        self.levels = levels
        self._idx = {lv.threshold: lv for lv in levels}

    def level(self, threshold: float) -> LevelAgg:
        return self._idx[threshold]


def build_shift_table(shift_id: str, alerts: tuple[Alert, ...],
                      tier_cost: dict[float, float]) -> ShiftTable:
    """对一个班组的告警构建全部可选阈值的聚合。

    阈值语义：阈值 t 处置所有 ``score >= t`` 的告警。因此枚举顺序与聚合方向
    必须分开：阈值按升序枚举（字典序），而“处置集合”随 t 升高而缩小。
    为避免每层全量扫描，这里按阈值**降序**增量累计（逐步纳入更低分告警），
    最后把层按阈值升序存放。
    """
    ours = [a for a in alerts if a.shift == shift_id]
    scores = sorted({a.score for a in ours})

    by_score: dict[float, list[Alert]] = {}
    for a in ours:
        by_score.setdefault(a.score, []).append(a)

    count = 0
    false_count = 0
    unknown_count = 0
    false_cost = 0.0
    unknown_fp_cost = 0.0
    true_incidents: set[str] = set()
    unknown_provs: set[str] = set()
    true_by_cat: dict[str, set[str]] = {}
    prov_by_cat: dict[str, set[str]] = {}
    true_ids: set[str] = set()
    false_ids: set[str] = set()
    unknown_ids: set[str] = set()

    descending: list[LevelAgg] = []
    # 从最严门槛（最高分）开始，逐档放宽，增量纳入本分数层的告警。
    for level_from_top, threshold in enumerate(reversed(scores)):
        for a in by_score[threshold]:
            count += 1
            if a.label is Label.TRUE:
                true_incidents.add(a.incident_id)
                true_by_cat.setdefault(a.category, set()).add(a.incident_id)
                true_ids.add(a.alert_id)
            elif a.label is Label.FALSE:
                false_count += 1
                false_cost += tier_cost[a.score]
                false_ids.add(a.alert_id)
            else:
                unknown_count += 1
                unknown_fp_cost += tier_cost[a.score]
                unknown_provs.add(a.prov_id)
                prov_by_cat.setdefault(a.category, set()).add(a.prov_id)
                unknown_ids.add(a.alert_id)
        descending.append(LevelAgg(
            level=0,  # 占位，下面统一按升序重排后赋正确 level
            threshold=threshold, count=count,
            false_count=false_count, unknown_count=unknown_count,
            false_cost=false_cost, unknown_fp_cost=unknown_fp_cost,
            true_incidents=frozenset(true_incidents),
            unknown_provs=frozenset(unknown_provs),
            true_by_category={c: frozenset(v) for c, v in true_by_cat.items()},
            prov_by_category={c: frozenset(v) for c, v in prov_by_cat.items()},
            true_alert_ids=frozenset(true_ids),
            false_alert_ids=frozenset(false_ids),
            unknown_alert_ids=frozenset(unknown_ids),
        ))

    levels = tuple(
        replace(agg, level=level) for level, agg in enumerate(reversed(descending))
    )

    # 哨兵层：本班不处置，所有集合为空。
    no_dispatch = LevelAgg(
        level=len(scores), threshold=NO_DISPATCH, count=0,
        false_count=0, unknown_count=0, false_cost=0.0, unknown_fp_cost=0.0,
        true_incidents=frozenset(), unknown_provs=frozenset(),
        true_by_category={}, prov_by_category={},
        true_alert_ids=frozenset(), false_alert_ids=frozenset(),
        unknown_alert_ids=frozenset(),
    )
    return ShiftTable(shift_id, tuple(scores + [NO_DISPATCH]),
                      levels + (no_dispatch,))


# --------------------------------------------------------------------------- #
# 全局评估与求解
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Evaluation:
    thresholds: dict[str, float]
    feasible: bool
    reason: Optional[str]
    per_shift_count: dict[str, int]
    total_count: int
    cost_lower: float          # 未标注全部为真时的误报成本
    cost_upper: float          # 未标注全部为误报时的误报成本（最坏）
    covered_lower: frozenset[str]   # 只计已标注真事故
    covered_upper: frozenset[str]   # 已标注真事故 ∪ 被命中待定组
    lower_by_category: dict[str, frozenset[str]]
    upper_by_category: dict[str, frozenset[str]]
    false_alert_ids: frozenset[str]
    unknown_dispatched_ids: frozenset[str]
    true_dispatched_ids: frozenset[str]


def _cap(items) -> list:
    """大表输出时截断样本清单，短表天然不会超过 SAMPLE_CAP。"""
    items = list(items)
    return items if len(items) <= SAMPLE_CAP else items[:SAMPLE_CAP] + [
        f"...(+{len(items) - SAMPLE_CAP} more)"
    ]


class SolverIndex:
    """可增量维护的求解索引：改一个班组的标签时只需重建该班组的表。"""

    def __init__(self, problem: Problem):
        self.problem = problem
        problem.validate()
        self.shifts = sorted(problem.shift_capacity)
        self.tables: dict[str, ShiftTable] = {
            s: build_shift_table(s, problem.alerts, problem.tier_cost)
            for s in self.shifts
        }
        self._refresh_derived()
        self.vectors_tested = 0
        self.vectors_pruned_capacity = 0

    def _refresh_derived(self) -> None:
        p = self.problem
        self.all_true_incidents = frozenset(
            a.incident_id for a in p.alerts if a.label is Label.TRUE
        )
        self.all_provs = frozenset(
            a.prov_id for a in p.alerts if a.label is Label.UNKNOWN
        )
        self.incident_category = {
            a.incident_id: a.category
            for a in p.alerts if a.label is Label.TRUE
        }
        self.incident_representative: dict[str, str] = {}
        for a in p.alerts:
            if a.label is Label.TRUE and a.incident_id not in self.incident_representative:
                self.incident_representative[a.incident_id] = a.alert_id

    # ----------------------------- 评估 ----------------------------------- #

    def evaluate(self, thresholds: dict[str, float]) -> Optional[Evaluation]:
        """评估一个阈值向量；容量不过返回 None，其余不可行原因写入 reason。"""
        self.vectors_tested += 1
        aggs: dict[str, LevelAgg] = {}
        per_shift_count: dict[str, int] = {}
        for s in self.shifts:
            agg = self.tables[s].level(thresholds[s])
            if agg.count > self.problem.shift_capacity[s]:
                self.vectors_pruned_capacity += 1
                return None
            aggs[s] = agg
            per_shift_count[s] = agg.count

        cost_lower = sum(ag.false_cost for ag in aggs.values())
        cost_upper = sum(ag.false_cost + ag.unknown_fp_cost for ag in aggs.values())

        covered_lower: set[str] = set()
        covered_upper: set[str] = set()
        lower_cat: dict[str, set[str]] = {}
        upper_cat: dict[str, set[str]] = {}
        false_ids: set[str] = set()
        unknown_ids: set[str] = set()
        true_ids: set[str] = set()
        for ag in aggs.values():
            # 同周期事故去重：集合并集天然保证跨班、跨条只计一次。
            covered_lower |= ag.true_incidents
            covered_upper |= ag.true_incidents | ag.unknown_provs
            for c, vals in ag.true_by_category.items():
                lower_cat.setdefault(c, set()).update(vals)
                upper_cat.setdefault(c, set()).update(vals)
            for c, vals in ag.prov_by_category.items():
                upper_cat.setdefault(c, set()).update(vals)
            false_ids |= ag.false_alert_ids
            unknown_ids |= ag.unknown_alert_ids
            true_ids |= ag.true_alert_ids

        reason = None
        for c, quota in self.problem.category_quota.items():
            if len(lower_cat.get(c, set())) < quota:
                reason = f"类别 {c} 悲观覆盖 {len(lower_cat.get(c, set()))} < 保底 {quota}"
                break
        if reason is None and cost_upper > self.problem.fp_budget:
            reason = f"最坏误报成本 {cost_upper} > 预算 {self.problem.fp_budget}"

        return Evaluation(
            thresholds=dict(thresholds), feasible=reason is None, reason=reason,
            per_shift_count=per_shift_count,
            total_count=sum(per_shift_count.values()),
            cost_lower=cost_lower, cost_upper=cost_upper,
            covered_lower=frozenset(covered_lower),
            covered_upper=frozenset(covered_upper),
            lower_by_category={c: frozenset(v) for c, v in lower_cat.items()},
            upper_by_category={c: frozenset(v) for c, v in upper_cat.items()},
            false_alert_ids=frozenset(false_ids),
            unknown_dispatched_ids=frozenset(unknown_ids),
            true_dispatched_ids=frozenset(true_ids),
        )

    # ----------------------------- 求解 ----------------------------------- #

    def iter_vectors(self):
        """按字典序枚举全部阈值向量（itertools.product 即字典序）。"""
        level_lists = [self.tables[s].thresholds for s in self.shifts]
        for combo in product(*level_lists):
            yield dict(zip(self.shifts, combo))

    def solve(self) -> dict:
        """返回字典序最小的稳健方案，或带最小冲突事故集的无解报告。"""
        self.vectors_tested = 0
        self.vectors_pruned_capacity = 0
        for vec in self.iter_vectors():
            ev = self.evaluate(vec)
            if ev is not None and ev.feasible:
                return self._build_solution(ev)
        return {
            "feasible": False,
            "reason": "全部阈值向量均无法同时满足容量/保底覆盖/误报预算",
            "min_conflict_core": self._min_conflict_core(),
            "search_stats": self._stats(),
        }

    def _build_solution(self, ev: Evaluation) -> dict:
        p = self.problem
        missed_pessimistic = self.all_true_incidents - ev.covered_lower
        missed_optimistic = self.all_true_incidents - ev.covered_upper
        unhit_provs = self.all_provs - ev.covered_upper
        capacity_exhausted = [
            s for s in self.shifts
            if ev.per_shift_count[s] == p.shift_capacity[s] and p.shift_capacity[s] > 0
        ]
        return {
            "feasible": True,
            "thresholds": {
                s: (NO_DISPATCH_JSON if t is NO_DISPATCH else t)
                for s, t in ev.thresholds.items()
            },
            "lex_order": {
                "shifts": self.shifts,
                "rule": "阈值按数值升序枚举，NO_DISPATCH 视为最大值；product 字典序首个可行向量",
            },
            "dispatch": {
                "per_shift_count": ev.per_shift_count,
                "capacity": dict(p.shift_capacity),
                "capacity_exhausted_shifts": capacity_exhausted,
                "total_count": ev.total_count,
            },
            "bounds": {
                "false_positive_cost": {
                    "lower_unknown_all_true": ev.cost_lower,
                    "upper_unknown_all_false": ev.cost_upper,
                    "budget": p.fp_budget,
                },
                "covered_incidents": {
                    "lower_pessimistic": len(ev.covered_lower),
                    "upper_optimistic": len(ev.covered_upper),
                    "lower_by_category": {
                        c: len(ev.lower_by_category.get(c, frozenset()))
                        for c in sorted(p.category_quota)
                    },
                    "upper_by_category": {
                        c: len(ev.upper_by_category.get(c, frozenset()))
                        for c in sorted(p.category_quota)
                    },
                    "quota": dict(sorted(p.category_quota.items())),
                },
            },
            "false_positive_samples": {
                "description": "可直接按 alert_id 回原始记录独立验算",
                "labeled_false_alert_ids": _cap(sorted(ev.false_alert_ids)),
                "worst_case_unknown_alert_ids": _cap(sorted(ev.unknown_dispatched_ids)),
                "labeled_false_total": len(ev.false_alert_ids),
                "unknown_dispatched_total": len(ev.unknown_dispatched_ids),
            },
            "false_negative_samples": {
                "pessimistic_unknown_all_false": {
                    "missed_incident_count": len(missed_pessimistic),
                    "missed_incident_ids": _cap(sorted(missed_pessimistic)),
                    "representative_alert_ids": _cap(sorted(
                        self.incident_representative[i] for i in missed_pessimistic
                    )),
                },
                "optimistic_unknown_all_true": {
                    "missed_known_incident_count": len(missed_optimistic),
                    "missed_known_incident_ids": _cap(sorted(missed_optimistic)),
                    "representative_alert_ids": _cap(sorted(
                        self.incident_representative[i] for i in missed_optimistic
                    )),
                    "potential_missed_unknown_groups": _cap(sorted(unhit_provs)),
                },
            },
            "witness_assignments": {
                # 两种极端赋值即上下界的见证；大表下只给规则与组样本，避免输出膨胀。
                "pessimistic_all_unknown_false": {
                    "rule": "每个待定组整体赋为误报（同时达到成本上界、覆盖下界）",
                    "unknown_group_count": len(self.all_provs),
                    "groups_sample": _cap(sorted(self.all_provs)),
                },
                "optimistic_all_unknown_true": {
                    "rule": "每个待定组整体赋为真事故（同时达到成本下界、覆盖上界）",
                    "unknown_group_count": len(self.all_provs),
                    "groups_sample": _cap(sorted(self.all_provs)),
                },
            },
            "search_stats": self._stats(),
        }

    def _stats(self) -> dict:
        return {
            "total_threshold_vectors":
                math.prod(len(t.thresholds) for t in self.tables.values()),
            "vectors_tested": self.vectors_tested,
            "vectors_pruned_by_capacity": self.vectors_pruned_capacity,
        }

    # --------------------- 无解：最小冲突事故集 ---------------------------- #

    def _mandatory_feasible(self, mandatory: frozenset[str]) -> bool:
        """派生问题：mandatory 中的具体真事故必须被命中（不是配额可由他者凑数）。

        保底覆盖清零，只保留容量与误报预算（未标注仍按最坏全误报计入）。
        """
        original = self.problem
        zero_quota = {c: 0 for c in original.category_quota}
        self.problem = replace(original, category_quota=zero_quota)
        try:
            for vec in self.iter_vectors():
                ev = self.evaluate(vec)
                if ev is None or not ev.feasible:
                    continue
                if mandatory <= ev.covered_lower:
                    return True
            return False
        finally:
            self.problem = original

    def _min_conflict_core(self) -> dict:
        """按规模升序枚举真事故子集，首个“必须覆盖却无解”的子集即最小冲突集。"""
        incidents = sorted(self.all_true_incidents)
        for size in range(1, len(incidents) + 1):
            for subset in combinations(incidents, size):
                if not self._mandatory_feasible(frozenset(subset)):
                    return {
                        "size": size,
                        "incident_ids": list(subset),
                        "incident_categories":
                            {i: self.incident_category[i] for i in subset},
                        "representative_alert_ids":
                            [self.incident_representative[i] for i in subset],
                        "minimality_note": "按规模升序枚举，首个无解子集即最小冲突集",
                    }
        return {
            "size": 0,
            "incident_ids": [],
            "note": "真事故全覆盖本身可行，无解源于误报预算/容量等结构性约束",
        }

    # ------------------------- 增量重建 ----------------------------------- #

    def rebuild_shift(self, shift_id: str, new_alerts: tuple[Alert, ...]) -> dict:
        """只用新告警重建单个班组的聚合表，返回实际重算组统计。"""
        if shift_id not in self.tables:
            raise ValueError(f"未知班组: {shift_id}")
        before = self.tables[shift_id]
        old_alerts = [a for a in self.problem.alerts if a.shift == shift_id]
        old_by_id = {a.alert_id: a for a in old_alerts}
        new_by_id = {a.alert_id: a for a in new_alerts}

        changed = sorted(
            aid for aid in (set(old_by_id) | set(new_by_id))
            if old_by_id.get(aid) != new_by_id.get(aid)
        )
        touched_incidents = set()
        touched_provs = set()
        for aid in changed:
            old = old_by_id.get(aid)
            new = new_by_id.get(aid)
            for rec in (old, new):
                if rec is None:
                    continue
                if rec.label is Label.TRUE:
                    touched_incidents.add(rec.incident_id)
                if rec.label is Label.UNKNOWN:
                    touched_provs.add(rec.prov_id)

        rebuilt = build_shift_table(shift_id, tuple(new_alerts), self.problem.tier_cost)
        self.tables[shift_id] = rebuilt

        rest = tuple(a for a in self.problem.alerts if a.shift != shift_id)
        refreshed = replace(self.problem, alerts=rest + tuple(new_alerts))
        refreshed.validate()
        self.problem = refreshed
        self._refresh_derived()

        return {
            "shift": shift_id,
            "changed_alert_count": len(changed),
            "changed_alert_ids_sample": _cap(changed),
            "recomputed_incident_groups": sorted(touched_incidents),
            "recomputed_prov_groups": sorted(touched_provs),
            "levels_before": len(before.levels),
            "levels_after": len(rebuilt.levels),
        }


# --------------------------------------------------------------------------- #
# 独立审计：不依赖任何预聚合，直接从原始告警重算，并校验样本归属。
# --------------------------------------------------------------------------- #

def _json_threshold(value) -> float:
    return NO_DISPATCH if value == NO_DISPATCH_JSON else float(value)


def audit_solution(problem: Problem, solution: dict) -> dict:
    """从原始告警独立重算方案的全部约束与样本，返回逐项核对结果。"""
    problem.validate()
    thresholds = {
        s: _json_threshold(t) for s, t in solution["thresholds"].items()
    }
    dispatched = [
        a for a in problem.alerts
        if thresholds[a.shift] is not NO_DISPATCH and a.score >= thresholds[a.shift]
    ]

    per_shift_count: dict[str, int] = {s: 0 for s in problem.shift_capacity}
    cost_lower = 0.0
    cost_upper = 0.0
    covered_lower: set[str] = set()
    covered_upper: set[str] = set()
    lower_cat: dict[str, set[str]] = {c: set() for c in problem.category_quota}
    upper_cat: dict[str, set[str]] = {c: set() for c in problem.category_quota}
    false_ids: set[str] = set()
    unknown_ids: set[str] = set()

    for a in dispatched:
        per_shift_count[a.shift] += 1
        if a.label is Label.FALSE:
            cost_lower += problem.tier_cost[a.score]
            cost_upper += problem.tier_cost[a.score]
            false_ids.add(a.alert_id)
        elif a.label is Label.UNKNOWN:
            cost_upper += problem.tier_cost[a.score]
            unknown_ids.add(a.alert_id)
            upper_cat[a.category].add(f"prov:{a.prov_id}")
            covered_upper.add(f"prov:{a.prov_id}")
        else:
            covered_lower.add(a.incident_id)
            covered_upper.add(a.incident_id)
            lower_cat[a.category].add(a.incident_id)
            upper_cat[a.category].add(a.incident_id)

    checks = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    for s, cap in problem.shift_capacity.items():
        check(f"capacity:{s}", per_shift_count[s] <= cap,
              f"{per_shift_count[s]} <= {cap}")
    for c, quota in problem.category_quota.items():
        check(f"quota:{c}", len(lower_cat[c]) >= quota,
              f"pessimistic covered {len(lower_cat[c])} >= {quota}")
    check("fp_budget", cost_upper <= problem.fp_budget,
          f"worst cost {cost_upper} <= {problem.fp_budget}")

    # 样本归属核对：声明的误报/处置未标注样本必须与独立重算集合一致（截断前缀）。
    fp_decl = solution["false_positive_samples"]["labeled_false_alert_ids"]
    fp_real = sorted(false_ids)
    fp_head = fp_decl[: min(len(fp_decl), SAMPLE_CAP)]
    check("fp_sample_membership", fp_head == fp_real[:len(fp_head)],
          f"declared {len(fp_head)} ids match independent recomputation")
    uk_decl = solution["false_positive_samples"]["worst_case_unknown_alert_ids"]
    uk_real = sorted(unknown_ids)
    uk_head = uk_decl[: min(len(uk_decl), SAMPLE_CAP)]
    check("unknown_sample_membership", uk_head == uk_real[:len(uk_head)],
          f"declared {len(uk_head)} ids match independent recomputation")

    recomputed = {
        "per_shift_count": per_shift_count,
        "cost_lower": cost_lower,
        "cost_upper": cost_upper,
        "covered_lower": len(covered_lower),
        "covered_upper": len(covered_upper),
        "lower_by_category": {c: len(v) for c, v in lower_cat.items()},
        "upper_by_category": {c: len(v) for c, v in upper_cat.items()},
    }
    return {
        "ok": all(c["ok"] for c in checks),
        "checks": checks,
        "recomputed": recomputed,
    }


# --------------------------------------------------------------------------- #
# 短表交叉验证：穷举全部阈值向量 × 全部未知标签赋值（独立实现，不走预聚合）。
# --------------------------------------------------------------------------- #

def brute_force_robust_check(problem: Problem) -> dict:
    """对每个阈值向量穷举待定组的 2^k 种标签赋值，判定稳健可行性。"""
    problem.validate()
    shifts = sorted(problem.shift_capacity)
    choices = {
        s: sorted({a.score for a in problem.alerts if a.shift == s}) + [NO_DISPATCH]
        for s in shifts
    }
    provs = sorted({a.prov_id for a in problem.alerts if a.label is Label.UNKNOWN})

    robust_vectors: list[dict] = []
    total_vectors = 0
    total_assignments = 0

    for combo in product(*[choices[s] for s in shifts]):
        total_vectors += 1
        thresholds = dict(zip(shifts, combo))
        dispatched = [
            a for a in problem.alerts
            if thresholds[a.shift] is not NO_DISPATCH
            and a.score >= thresholds[a.shift]
        ]
        per_shift = {s: 0 for s in shifts}
        for a in dispatched:
            per_shift[a.shift] += 1
        if any(per_shift[s] > problem.shift_capacity[s] for s in shifts):
            continue

        robust = True
        # 待定组的每种真假赋值（product 空序列给出唯一的空赋值）。
        for truth_values in product((Label.FALSE, Label.TRUE), repeat=len(provs)):
            total_assignments += 1
            assignment = dict(zip(provs, truth_values))
            cost = 0.0
            cat_incidents: dict[str, set[str]] = {
                c: set() for c in problem.category_quota
            }
            for a in dispatched:
                if a.label is Label.FALSE:
                    cost += problem.tier_cost[a.score]
                elif a.label is Label.UNKNOWN:
                    if assignment[a.prov_id] is Label.FALSE:
                        cost += problem.tier_cost[a.score]
                    else:
                        cat_incidents[a.category].add(f"prov:{a.prov_id}")
                else:
                    cat_incidents[a.category].add(a.incident_id)
            if cost > problem.fp_budget:
                robust = False
                break
            if any(len(cat_incidents[c]) < problem.category_quota[c]
                   for c in problem.category_quota):
                robust = False
                break
        if robust:
            robust_vectors.append(thresholds)

    return {
        "total_threshold_vectors": total_vectors,
        "unknown_groups": provs,
        "assignments_per_vector": 2 ** len(provs),
        "total_assignments_evaluated": total_assignments,
        "robust_vector_count": len(robust_vectors),
        "lex_smallest_robust":
            {s: (NO_DISPATCH_JSON if t is NO_DISPATCH else t)
             for s, t in robust_vectors[0].items()} if robust_vectors else None,
        "robust_vectors_json": [
            {s: (NO_DISPATCH_JSON if t is NO_DISPATCH else t) for s, t in v.items()}
            for v in robust_vectors
        ],
    }


# --------------------------------------------------------------------------- #
# 固定规模十万合成告警生成（固定种子，可复现）。
# --------------------------------------------------------------------------- #

def generate_synthetic(n: int = 100_000, seed: int = 20261128) -> Problem:
    """生成 n 条告警：3 班组 × 4 类别 × 8 分数层，含跨班同事故、未标注待定组。"""
    rng = random.Random(seed)
    shifts = ["A", "B", "C"]
    categories = ["ransomware", "lateral", "exfil", "privilege"]
    tiers = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
    tier_cost = {s: s / 10.0 for s in tiers}
    cycle = "cycle-1"

    alerts: list[Alert] = []
    seq = 0

    def next_id(prefix: str) -> str:
        nonlocal seq
        seq += 1
        return f"{prefix}{seq:06d}"

    # 约 65% 真事故，20% 误报，15% 未标注；事故组大小 1~4，约 1/4 跨班重复。
    n_true = int(n * 0.65)
    n_false = int(n * 0.20)
    n_unknown = n - n_true - n_false
    produced_true = 0
    incident_seq = 0

    while produced_true < n_true:
        incident_seq += 1
        incident_id = f"INC{incident_seq:05d}"
        cat = rng.choice(categories)
        size = min(rng.randint(1, 4), n_true - produced_true)
        cross_shift = rng.random() < 0.25 and size >= 2
        anchor = rng.choice(shifts)
        for k in range(size):
            shift = anchor
            if cross_shift and k > 0:
                shift = rng.choice(shifts)
            alerts.append(Alert(
                alert_id=next_id("E"), shift=shift, category=cat, cycle=cycle,
                score=rng.choice(tiers), label=Label.TRUE,
                incident_id=incident_id,
            ))
            produced_true += 1

    for _ in range(n_false):
        alerts.append(Alert(
            alert_id=next_id("E"), shift=rng.choice(shifts),
            category=rng.choice(categories), cycle=cycle,
            score=rng.choice(tiers), label=Label.FALSE,
        ))

    # 未标注按 1~3 条归入待定组。
    produced_unknown = 0
    prov_seq = 0
    while produced_unknown < n_unknown:
        prov_seq += 1
        prov_id = f"PROV{prov_seq:05d}"
        cat = rng.choice(categories)
        size = min(rng.randint(1, 3), n_unknown - produced_unknown)
        for _ in range(size):
            alerts.append(Alert(
                alert_id=next_id("E"), shift=rng.choice(shifts),
                category=cat, cycle=cycle, score=rng.choice(tiers),
                label=Label.UNKNOWN, prov_id=prov_id,
            ))
            produced_unknown += 1

    assert len(alerts) == n
    rng.shuffle(alerts)

    return Problem(
        alerts=tuple(alerts),
        shift_capacity={"A": 12_000, "B": 12_000, "C": 12_000},
        category_quota={c: 1_200 for c in categories},
        tier_cost=tier_cost,
        fp_budget=60_000.0,
        cycle=cycle,
    )


# --------------------------------------------------------------------------- #
# 单班改标签：增量索引 vs 从零全量构建的逐向量一致性核对。
# --------------------------------------------------------------------------- #

def mutate_shift_labels(problem: Problem, shift_id: str, seed: int = 7) -> tuple[Problem, dict]:
    """改动指定班组上一批告警的标签，返回新问题与变更清单。"""
    rng = random.Random(seed)
    alerts = list(problem.alerts)
    idx_by_shift = [i for i, a in enumerate(alerts) if a.shift == shift_id]
    flip_targets = rng.sample(idx_by_shift, min(300, len(idx_by_shift)))
    changed: list[str] = []
    new_incident_seq = 1 + max(
        (int(a.incident_id[3:]) for a in alerts
         if a.label is Label.TRUE and a.incident_id.startswith("INC")),
        default=0,
    )
    for i in flip_targets[:150]:
        a = alerts[i]
        if a.label is Label.FALSE:
            alerts[i] = Alert(
                alert_id=a.alert_id, shift=a.shift, category=a.category,
                cycle=a.cycle, score=a.score, label=Label.TRUE,
                incident_id=f"INC{new_incident_seq:05d}",
            )
            new_incident_seq += 1
            changed.append(a.alert_id)
        elif a.label is Label.UNKNOWN:
            alerts[i] = Alert(
                alert_id=a.alert_id, shift=a.shift, category=a.category,
                cycle=a.cycle, score=a.score, label=Label.FALSE,
            )
            changed.append(a.alert_id)
    for i in flip_targets[150:]:
        a = alerts[i]
        if a.label is Label.UNKNOWN:
            alerts[i] = Alert(
                alert_id=a.alert_id, shift=a.shift, category=a.category,
                cycle=a.cycle, score=a.score, label=Label.FALSE,
            )
            changed.append(a.alert_id)
    return replace(problem, alerts=tuple(alerts)), {
        "shift": shift_id,
        "changed_alert_count": len(changed),
        "changed_alert_ids_sample": _cap(sorted(changed)),
    }


def vector_signature(index: SolverIndex) -> list[dict]:
    """对全部阈值向量计算可对比签名（处置量、成本上下界、命中事故上下界）。"""
    sig = []
    for vec in index.iter_vectors():
        ev = index.evaluate(vec)
        if ev is None:
            sig.append({"thresholds": vec, "capacity_rejected": True})
        else:
            sig.append({
                "thresholds": {s: t for s, t in vec.items()},
                "per_shift_count": dict(ev.per_shift_count),
                "total_count": ev.total_count,
                "cost_lower": ev.cost_lower,
                "cost_upper": ev.cost_upper,
                "hit_incidents_lower": len(ev.covered_lower),
                "hit_incidents_upper": len(ev.covered_upper),
                "feasible": ev.feasible,
            })
    return sig


def incremental_parity_check(problem: Problem, shift_id: str = "A") -> dict:
    """改一个班的标签：增量重算结果必须与全量从零构建逐向量、逐解一致。"""
    # 1) 原始问题：增量索引与全量索引各解一次。
    inc_index = SolverIndex(problem)
    inc_solution_before = inc_index.solve()

    # 2) 改标签，只重建受影响班组。
    mutated, change_report = mutate_shift_labels(problem, shift_id)
    new_shift_alerts = tuple(a for a in mutated.alerts if a.shift == shift_id)
    rebuild_report = inc_index.rebuild_shift(shift_id, new_shift_alerts)
    inc_solution_after = inc_index.solve()
    inc_signature = vector_signature(inc_index)

    # 3) 用变更后的完整问题从零构建，逐向量对比。
    full_index = SolverIndex(mutated)
    full_solution = full_index.solve()
    full_signature = vector_signature(full_index)

    mismatches = []
    for k, (s1, s2) in enumerate(zip(inc_signature, full_signature)):
        if s1 != s2:
            mismatches.append({"vector_index": k, "incremental": s1, "full": s2})

    # 精确核对“命中的事故数”：以变更前后全量数据独立统计受影响组。
    # 注意 unknown->误报 可能让单成员待定组整体消失，因此并集必须取旧∪新。
    full_true_groups = {
        a.incident_id for a in mutated.alerts if a.label is Label.TRUE
    } | {
        a.incident_id for a in problem.alerts if a.label is Label.TRUE
    }
    full_prov_groups = {
        a.prov_id for a in mutated.alerts if a.label is Label.UNKNOWN
    } | {
        a.prov_id for a in problem.alerts if a.label is Label.UNKNOWN
    }
    return {
        "change_report": change_report,
        "rebuild_report": rebuild_report,
        "vectors_compared": len(inc_signature),
        "signature_mismatches": mismatches,
        "solution_identical": inc_solution_after == full_solution,
        "incremental_solution_thresholds": inc_solution_after.get("thresholds"),
        "full_solution_thresholds": full_solution.get("thresholds"),
        "before_mutation_feasible": inc_solution_before.get("feasible"),
        "after_mutation_feasible": full_solution.get("feasible"),
        "hit_count_check": {
            "recomputed_incident_group_count":
                len(rebuild_report["recomputed_incident_groups"]),
            "recomputed_prov_group_count":
                len(rebuild_report["recomputed_prov_groups"]),
            "true_incident_groups_after_mutation": len(full_true_groups),
            "prov_groups_after_mutation": len(full_prov_groups),
            # 重算组必须是全量事故/待定组集合的子集（没有越出该班范围的脏数据）。
            "incident_recompute_subset_of_full":
                set(rebuild_report["recomputed_incident_groups"]) <= full_true_groups,
            "prov_recompute_subset_of_full":
                set(rebuild_report["recomputed_prov_groups"]) <= full_prov_groups,
        },
    }


# --------------------------------------------------------------------------- #
# 演示用短表（同时在 tests 中做严格断言）。
# --------------------------------------------------------------------------- #

def _a(alert_id, shift, category, score, label,
       incident_id=None, prov_id=None, cycle="cyc-1") -> Alert:
    return Alert(alert_id, shift, category, cycle, float(score),
                 Label(label), incident_id=incident_id, prov_id=prov_id)


def feasible_short_problem() -> Problem:
    """可行短表：跨班同分值重复事故、待定组、B 班在最优解处恰耗尽容量。"""
    alerts = (
        # INC-1 跨 A/B 两班、同分 80，覆盖只能计一次。
        _a("e01", "A", "x", 80, "true", incident_id="INC-1"),
        _a("e02", "B", "x", 80, "true", incident_id="INC-1"),
        _a("e03", "A", "x", 60, "true", incident_id="INC-2"),
        _a("e04", "B", "x", 50, "true", incident_id="INC-3"),
        _a("e05", "C", "x", 70, "true", incident_id="INC-4"),
        _a("e06", "C", "y", 40, "true", incident_id="INC-5"),
        # 误报：不同成本层。
        _a("e07", "A", "x", 60, "false"),
        _a("e08", "B", "x", 50, "false"),
        _a("e09", "B", "y", 30, "false"),
        _a("e10", "C", "y", 40, "false"),
        # 未标注：P1 两条同组（跨班），P2 单条。
        _a("e11", "A", "y", 50, "unknown", prov_id="P1"),
        _a("e12", "B", "y", 50, "unknown", prov_id="P1"),
        _a("e13", "C", "x", 30, "unknown", prov_id="P2"),
    )
    return Problem(
        alerts=alerts,
        shift_capacity={"A": 3, "B": 2, "C": 4},
        category_quota={"x": 2, "y": 1},
        tier_cost={30.0: 3.0, 40.0: 4.0, 50.0: 5.0,
                   60.0: 6.0, 70.0: 7.0, 80.0: 8.0},
        fp_budget=20.0,
        cycle="cyc-1",
    )


def infeasible_short_problem() -> Problem:
    """无解短表：INC-9 高分独占 C 班，但 C 班容量被压到无法处置它。"""
    alerts = (
        _a("f01", "A", "x", 80, "true", incident_id="INC-7"),
        _a("f02", "B", "x", 70, "true", incident_id="INC-8"),
        _a("f03", "C", "x", 90, "true", incident_id="INC-9"),
        _a("f04", "C", "x", 90, "false"),
        _a("f05", "C", "x", 90, "false"),
    )
    return Problem(
        alerts=alerts,
        shift_capacity={"A": 5, "B": 5, "C": 1},
        category_quota={"x": 3},
        tier_cost={70.0: 7.0, 80.0: 8.0, 90.0: 9.0},
        fp_budget=100.0,
        cycle="cyc-1",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="离线安全值班阈值求解器演示")
    parser.add_argument("mode", choices=("short", "large", "all"))
    args = parser.parse_args()

    def emit(title: str, payload: dict) -> None:
        print(f"\n===== {title} =====")
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))

    if args.mode in ("short", "all"):
        fp = feasible_short_problem()
        idx = SolverIndex(fp)
        sol = idx.solve()
        emit("短表-字典序最小稳健方案", sol)
        emit("短表-独立审计", audit_solution(fp, sol))
        emit("短表-全阈值×全标签赋值穷举", brute_force_robust_check(fp))

        ip = infeasible_short_problem()
        emit("短表-无解与最小冲突事故集", SolverIndex(ip).solve())

    if args.mode in ("large", "all"):
        problem = generate_synthetic(100_000)
        index = SolverIndex(problem)
        emit("十万告警-稳健方案", index.solve())
        emit("十万告警-单班改标签增量核对", incremental_parity_check(problem, "A"))


if __name__ == "__main__":
    main()
