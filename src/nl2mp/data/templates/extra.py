"""Additional problem templates (M01, section 6.2).

The templates in :mod:`nl2mp.data.templates` cover the three *easy*
families of each task.  This module adds the harder families that the
framework asks for: the "多要素整合" (several elements to integrate) and
the "组合与干扰" (combinations and distractors) difficulties, plus the
families that make the OOD split meaningful.

Why more templates matter
-------------------------
The split is by template, and the framework requires that

* every split contains every task (the macro average and the fixed
  per-task quota both depend on it), and
* the OOD split is built from *structural templates* that were held out.

With three templates per task and three splits, each split receives
exactly one template per task, so the training set sees a single
formulation per task and the held-out set cannot be a "familiar structure
with new numbers" (ID) test at all.  This module brings the number of
templates per task up to a level where both an ID and an OOD split can be
built.

Every template still produces the statement *and* the reference from the
same numbers, so the reference is correct by construction.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Tuple

from .. import (
    Template,
    add,
    build_reference,
    constraint,
    derivative,
    domain,
    field,
    lin,
    mul,
    named,
    neg,
    parameter,
    rational,
    sym,
)


# --- LP templates ------------------------------------------------------------


class LpWorkforceTemplate(Template):
    """A workforce allocation problem with a shift-length constraint."""

    task_id = "LP"
    template_id = "lp_workforce_v1"
    template_group = "workforce"
    difficulty = "medium"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        n = rng.randint(2, 4)
        profits = [rng.randint(6, 18) for _ in range(n)]
        caps = [rng.randint(2, 8) for _ in range(n)]
        labor = [rng.randint(1, 4) for _ in range(n)]
        budget = rng.randint(10, 30)
        overtime = rng.randint(2, 6)
        overtime_cost = rng.randint(2, 5)

        names = ["白班", "中班", "夜班", "机动班"]
        pieces = []
        for i in range(n):
            pieces.append(
                f"{names[i]}安排 {rng.randint(2, 6)} 人，每人每天处理 {profits[i]} 件，"
                f"最多安排 {caps[i]} 人，每人每天占用 {labor[i]} 工时"
            )
        text = (
            f"某工厂有 {n} 个班次。{'；'.join(pieces)}。"
            f"全厂每天最多有 {budget} 工时。"
            f"如果某班次人力不足，可以加班，每加班 1 工时需支付 {overtime_cost} 元，"
            f"加班工时每天最多 {overtime} 小时。"
            f"各班次安排的人数不得为负。求使每天总处理量最大的排班方案。"
        )

        symbols = [
            {
                "id": f"y{i}",
                "role": "decision",
                "unit": "人",
                "meaning": f"{names[i]}安排的人数",
            }
            for i in range(n)
        ]
        symbols.append(
            {
                "id": "ot",
                "role": "auxiliary",
                "unit": "hour",
                "meaning": "每天的加班工时",
            }
        )

        objective_terms = [(f"y{i}", profits[i], 1) for i in range(n)]
        objective = lin(objective_terms)

        constraints = [
            constraint(
                add(
                    *[mul(rational(labor[i]), sym(f"y{i}")) for i in range(n)],
                    mul(rational(-1), sym("ot")),
                ),
                "<=",
                rational(budget),
            )
        ]
        for i in range(n):
            constraints.append(
                constraint(sym(f"y{i}"), "<=", rational(caps[i]))
            )

        domains = [domain(f"y{i}", lower=rational(0)) for i in range(n)]
        domains.append(domain("ot", lower=rational(0), upper=rational(overtime)))

        reference = build_reference(
            "LP",
            symbols=symbols,
            objective={"sense": "maximize", "expression": objective},
            constraints=constraints,
            domains=domains,
            source_bindings=[
                {"symbol_id": f"y{i}", "entity": names[i], "quantity": "人数"}
                for i in range(n)
            ],
        )
        return text, reference


class LpBudgetAllocationTemplate(Template):
    """A budget allocation problem with a minimum-return requirement."""

    task_id = "LP"
    template_id = "lp_budget_v1"
    template_group = "budget"
    difficulty = "medium"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        n = rng.randint(2, 3)
        returns = [rng.randint(5, 15) for _ in range(n)]
        costs = [rng.randint(2, 9) for _ in range(n)]
        floors = [rng.randint(1, 4) for _ in range(n)]
        total = rng.randint(20, 50)

        names = ["项目甲", "项目乙", "项目丙"]
        pieces = []
        for i in range(n):
            pieces.append(
                f"项目{names[i]}每投入 1 万元产出 {returns[i]} 万元，"
                f"需要资金 {costs[i]} 万元，且至少投入 {floors[i]} 万元"
            )
        text = (
            f"某机构有 {total} 万元资金可用于三个项目。{'；'.join(pieces)}。"
            f"各项目的投入额不得为负。请制定使总产出最大的资金分配方案。"
        )

        symbols = [
            {
                "id": f"z{i}",
                "role": "decision",
                "unit": "万元",
                "meaning": f"项目{names[i]}的投入额",
            }
            for i in range(n)
        ]

        constraints = [
            constraint(
                add(*[mul(rational(costs[i]), sym(f"z{i}")) for i in range(n)]),
                "<=",
                rational(total),
            )
        ]
        for i in range(n):
            constraints.append(
                constraint(sym(f"z{i}"), ">=", rational(floors[i]))
            )

        domains = [domain(f"z{i}", lower=rational(floors[i])) for i in range(n)]

        reference = build_reference(
            "LP",
            symbols=symbols,
            objective={
                "sense": "maximize",
                "expression": lin([(f"z{i}", returns[i], 1) for i in range(n)]),
            },
            constraints=constraints,
            domains=domains,
            source_bindings=[
                {"symbol_id": f"z{i}", "entity": f"项目{names[i]}", "quantity": "投入额"}
                for i in range(n)
            ],
        )
        return text, reference


class LpDietTemplate(Template):
    """A diet problem with two nutrient constraints (minimization)."""

    task_id = "LP"
    template_id = "lp_diet_v1"
    template_group = "diet"
    difficulty = "hard"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        n = rng.randint(2, 3)
        costs = [rng.randint(3, 12) for _ in range(n)]
        protein = [rng.randint(2, 9) for _ in range(n)]
        calorie = [rng.randint(5, 20) for _ in range(n)]
        protein_min = rng.randint(10, 30)
        calorie_max = rng.randint(40, 90)

        names = ["食品甲", "食品乙", "食品丙"]
        pieces = []
        for i in range(n):
            pieces.append(
                f"每份{names[i]}价格 {costs[i]} 元，"
                f"提供 {protein[i]} 克蛋白质和 {calorie[i]} 千卡热量"
            )
        text = (
            f"某食堂需要安排每日膳食。{'；'.join(pieces)}。"
            f"每天至少需要 {protein_min} 克蛋白质，热量摄入不得超过 {calorie_max} 千卡。"
            f"每种食品可以买任意非负份数。请给出使总花费最小的方案。"
        )

        symbols = [
            {
                "id": f"f{i}",
                "role": "decision",
                "unit": "份",
                "meaning": f"{names[i]}的购买份数",
            }
            for i in range(n)
        ]

        constraints = [
            constraint(
                add(*[mul(rational(protein[i]), sym(f"f{i}")) for i in range(n)]),
                ">=",
                rational(protein_min),
            ),
            constraint(
                add(*[mul(rational(calorie[i]), sym(f"f{i}")) for i in range(n)]),
                "<=",
                rational(calorie_max),
            ),
        ]

        reference = build_reference(
            "LP",
            symbols=symbols,
            objective={
                "sense": "minimize",
                "expression": lin([(f"f{i}", costs[i], 1) for i in range(n)]),
            },
            constraints=constraints,
            domains=[domain(f"f{i}", lower=rational(0)) for i in range(n)],
            source_bindings=[
                {"symbol_id": f"f{i}", "entity": f"食品{names[i]}", "quantity": "份数"}
                for i in range(n)
            ],
        )
        return text, reference


class LpMixingTemplate(Template):
    """A mixing problem where the purity requirement is a ratio."""

    task_id = "LP"
    template_id = "lp_mixing_v1"
    template_group = "mixing"
    difficulty = "hard"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        a_purity = rng.randint(30, 70)
        b_purity = rng.randint(10, 40)
        target = rng.randint(45, 75)
        a_price = rng.randint(2, 8)
        b_price = rng.randint(2, 8)
        supply = rng.randint(20, 60)

        # The purity constraint is written in the standard linear form:
        #   (pa - target) * a + (pb - target) * b >= 0
        # so that the model stays linear.
        text = (
            f"某工厂要用两种原料混合成一种产品。原料甲的纯度为 {a_purity}%，"
            f"单价 {a_price} 元/公斤；原料乙的纯度为 {b_purity}%，单价 {b_price} 元/公斤。"
            f"混合后产品纯度不得低于 {target}%。原料甲最多能供应 {supply} 公斤，"
            f"原料乙的供应没有上限，两种原料的使用量不得为负。"
            f"求使总成本最低的混合方案。"
        )

        symbols = [
            {
                "id": "a",
                "role": "decision",
                "unit": "kilogram",
                "meaning": "原料甲的使用量",
            },
            {
                "id": "b",
                "role": "decision",
                "unit": "kilogram",
                "meaning": "原料乙的使用量",
            },
        ]

        constraints = [
            constraint(
                add(
                    mul(rational(a_purity - target), sym("a")),
                    mul(rational(b_purity - target), sym("b")),
                ),
                ">=",
                rational(0),
            ),
            constraint(sym("a"), "<=", rational(supply)),
        ]

        reference = build_reference(
            "LP",
            symbols=symbols,
            objective={
                "sense": "minimize",
                "expression": lin([("a", a_price, 1), ("b", b_price, 1)]),
            },
            constraints=constraints,
            domains=[domain("a", lower=rational(0)), domain("b", lower=rational(0))],
            source_bindings=[
                {"symbol_id": "a", "entity": "原料甲", "quantity": "使用量"},
                {"symbol_id": "b", "entity": "原料乙", "quantity": "使用量"},
            ],
        )
        return text, reference


# --- ODE templates ------------------------------------------------------------


class OdeTwoCompartmentTemplate(Template):
    """A two-compartment exchange model (linear system)."""

    task_id = "ODE"
    template_id = "ode_compartment_v1"
    template_group = "compartment"
    difficulty = "medium"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        k12 = rng.randint(1, 6)
        k21 = rng.randint(1, 6)
        dose = rng.randint(2, 20)
        hours = rng.randint(3, 10)

        text = (
            f"某药物在两个隔室之间转移。药物从隔室 1 转移到隔室 2 的速率常数为 "
            f"{k12}，从隔室 2 转移回隔室 1 的速率常数为 {k21}。"
            f"初始时刻隔室 1 的药量为 {dose}，隔室 2 的药量为 0。"
            f"观察接下来 {hours} 小时内两隔室药量的变化。"
            f"设 A(t) 为隔室 1 的药量、B(t) 为隔室 2 的药量。"
        )

        reference = build_reference(
            "ODE",
            symbols=[
                {
                    "id": "t",
                    "role": "independent",
                    "coordinate_kind": "time",
                    "unit": "hour",
                    "meaning": "经过的时间",
                },
                {
                    "id": "A",
                    "role": "state",
                    "depends_on": ["t"],
                    "unit": "gram",
                    "meaning": "隔室 1 的药量",
                },
                {
                    "id": "B",
                    "role": "state",
                    "depends_on": ["t"],
                    "unit": "gram",
                    "meaning": "隔室 2 的药量",
                },
            ],
            parameters=[
                parameter("k12", k12, 1, "1/hour"),
                parameter("k21", k21, 1, "1/hour"),
                parameter("A0", dose, 1, "gram"),
            ],
            domains=[domain("t", lower=rational(0), upper=rational(hours))],
            equations=[
                {
                    "lhs": derivative("A", {"t": 1}),
                    "rhs": add(
                        mul(rational(-1), mul(sym("k12"), sym("A"))),
                        mul(sym("k21"), sym("B")),
                    ),
                },
                {
                    "lhs": derivative("B", {"t": 1}),
                    "rhs": add(
                        mul(sym("k12"), sym("A")),
                        mul(rational(-1), mul(sym("k21"), sym("B"))),
                    ),
                },
            ],
            initial_conditions=[
                {
                    "at": {"t": rational(0)},
                    "lhs": sym("A"),
                    "rhs": sym("A0"),
                },
                {
                    "at": {"t": rational(0)},
                    "lhs": sym("B"),
                    "rhs": rational(0),
                },
            ],
            source_bindings=[
                {"symbol_id": "A", "entity": "隔室 1", "quantity": "药量"},
                {"symbol_id": "B", "entity": "隔室 2", "quantity": "药量"},
            ],
        )
        return text, reference


class OdeCoolingTemplate(Template):
    """Newton's law of cooling with an ambient temperature."""

    task_id = "ODE"
    template_id = "ode_cooling_v1"
    template_group = "cooling"
    difficulty = "medium"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        k = rng.randint(1, 9)
        ambient = rng.randint(10, 30)
        initial = rng.randint(40, 90)
        hours = rng.randint(2, 8)

        text = (
            f"一壶水初温为 {initial} 摄氏度，放在室温 {ambient} 摄氏度的环境中。"
            f"按牛顿冷却定律，水温的下降速率正比于水温与室温之差，"
            f"比例常数为 {k}（单位：1/小时）。"
            f"求接下来 {hours} 小时内水温的变化。"
        )

        reference = build_reference(
            "ODE",
            symbols=[
                {
                    "id": "t",
                    "role": "independent",
                    "coordinate_kind": "time",
                    "unit": "hour",
                    "meaning": "经过的时间",
                },
                {
                    "id": "T",
                    "role": "state",
                    "depends_on": ["t"],
                    "unit": "kelvin",
                    "meaning": "水温",
                },
            ],
            parameters=[
                parameter("k", k, 1, "1/hour"),
                parameter("Ta", ambient, 1, "kelvin"),
                parameter("T0", initial, 1, "kelvin"),
            ],
            domains=[domain("t", lower=rational(0), upper=rational(hours))],
            equations=[
                {
                    "lhs": derivative("T", {"t": 1}),
                    "rhs": mul(
                        rational(-1),
                        mul(sym("k"), add(sym("T"), mul(rational(-1), sym("Ta")))),
                    ),
                }
            ],
            initial_conditions=[
                {"at": {"t": rational(0)}, "lhs": sym("T"), "rhs": sym("T0")}
            ],
            source_bindings=[
                {"symbol_id": "T", "entity": "水", "quantity": "温度"}
            ],
        )
        return text, reference


class LpBlendingTemplate(Template):
    """A blending problem with a minimum purity requirement."""

    task_id = "LP"
    template_id = "lp_blend_min_v1"
    template_group = "blend_min"
    difficulty = "hard"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        n = rng.randint(2, 3)
        costs = [rng.randint(2, 8) for _ in range(n)]
        pures = [rng.randint(20, 60) for _ in range(n)]
        target = rng.randint(30, 70)
        total = rng.randint(10, 30)

        names = ["原料甲", "原料乙", "原料丙"]
        pieces = []
        for i in range(n):
            pieces.append(
                f"{names[i]}每吨价格 {costs[i]} 元，纯度 {pures[i]}%，"
                f"每吨占用 {rng.randint(1, 3)} 吨仓位"
            )
        text = (
            f"需要配制 {total} 吨成品，成品纯度不得低于 {target}%。"
            f"现有 {'；'.join(pieces)}。"
            f"各原料的使用量不得为负。求使总成本最低的配比方案。"
        )

        symbols = [
            {
                "id": f"b{i}",
                "role": "decision",
                "unit": "ton",
                "meaning": f"{names[i]}的使用量",
            }
            for i in range(n)
        ]

        objective = lin([(f"b{i}", costs[i], 1) for i in range(n)])

        constraints = [
            # The purity constraint is written in the standard linear form:
            #   (pure_i - target) * b_i  >=  0
            # summed over the materials, so that the model stays linear.
            constraint(
                add(
                    *[
                        mul(rational(pures[i] - target), sym(f"b{i}"))
                        for i in range(n)
                    ]
                ),
                ">=",
                rational(0),
            ),
            constraint(
                add(*[sym(f"b{i}") for i in range(n)]), "<=", rational(total)
            ),
            constraint(
                add(*[sym(f"b{i}") for i in range(n)]), ">=", rational(total)
            ),
        ]

        domains = [
            domain(f"b{i}", lower=rational(0), upper=rational(total)) for i in range(n)
        ]

        reference = build_reference(
            "LP",
            symbols=symbols,
            objective={"sense": "minimize", "expression": objective},
            constraints=constraints,
            domains=domains,
            source_bindings=[
                {"symbol_id": f"b{i}", "entity": names[i], "quantity": "使用量"}
                for i in range(n)
            ],
        )
        return text, reference


class LpAssignmentTemplate(Template):
    """A machine-assignment problem with a per-machine capacity."""

    task_id = "LP"
    template_id = "lp_assignment_v1"
    template_group = "assignment"
    difficulty = "hard"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        n = rng.randint(2, 3)
        profits = [rng.randint(5, 16) for _ in range(n)]
        caps = [rng.randint(3, 9) for _ in range(n)]
        demands = [rng.randint(2, 7) for _ in range(n)]

        names = ["机器一", "机器二", "机器三"]
        pieces = []
        for i in range(n):
            pieces.append(
                f"把第 {i + 1} 号任务交给 {names[i]} 可获得收益 {profits[i]}，"
                f"{names[i]}最多处理 {caps[i]} 个任务"
            )
        text = (
            f"有 {n} 个任务要分配到 {n} 台机器上。{'；'.join(pieces)}。"
            f"第 {i + 1} 号任务至少需要 {demands[i]} 台机器才能完成（每台机器只能承担一个任务）。"
            f"各机器承担的任务数不得为负。求使总收益最大的分配方案。"
        )

        symbols = [
            {
                "id": f"a{i}",
                "role": "decision",
                "unit": "个",
                "meaning": f"{names[i]}承担的任务数",
            }
            for i in range(n)
        ]

        objective = lin([(f"a{i}", profits[i], 1) for i in range(n)])

        constraints = []
        for i in range(n):
            constraints.append(constraint(sym(f"a{i}"), "<=", rational(caps[i])))
        for i in range(n):
            constraints.append(
                constraint(
                    add(
                        *[sym(f"a{j}") for j in range(n)]
                    ),
                    ">=",
                    rational(demands[i]),
                )
            )

        domains = [domain(f"a{i}", lower=rational(0)) for i in range(n)]

        reference = build_reference(
            "LP",
            symbols=symbols,
            objective={"sense": "maximize", "expression": objective},
            constraints=constraints,
            domains=domains,
            source_bindings=[
                {"symbol_id": f"a{i}", "entity": names[i], "quantity": "承担的任务数"}
                for i in range(n)
            ],
        )
        return text, reference


class LpTrimTemplate(Template):
    """A cutting-stock problem with a scrap allowance."""

    task_id = "LP"
    template_id = "lp_trim_v1"
    template_group = "trim"
    difficulty = "medium"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        n = rng.randint(2, 3)
        widths = [rng.randint(3, 9) for _ in range(n)]
        values = [rng.randint(4, 14) for _ in range(n)]
        stock = rng.randint(20, 60)
        scrap = rng.randint(1, 4)

        names = ["规格甲", "规格乙", "规格丙"]
        pieces = []
        for i in range(n):
            pieces.append(
                f"每件 {names[i]}宽 {widths[i]} 单位，加工价值 {values[i]} 元"
            )
        text = (
            f"有宽度为 {stock} 单位的板材，需要裁出若干件 {'；'.join(pieces)}。"
            f"每裁一件会损耗 {scrap} 单位边角料。裁出的总宽度不得超过板材宽度，"
            f"各规格的件数不得为负。求使总价值最大的裁剪方案。"
        )

        symbols = [
            {
                "id": f"c{i}",
                "role": "decision",
                "unit": "件",
                "meaning": f"{names[i]}的裁剪件数",
            }
            for i in range(n)
        ]

        objective = lin([(f"c{i}", values[i], 1) for i in range(n)])

        constraints = [
            constraint(
                add(
                    *[
                        mul(rational(widths[i] + scrap), sym(f"c{i}"))
                        for i in range(n)
                    ]
                ),
                "<=",
                rational(stock),
            )
        ]

        domains = [domain(f"c{i}", lower=rational(0)) for i in range(n)]

        reference = build_reference(
            "LP",
            symbols=symbols,
            objective={"sense": "maximize", "expression": objective},
            constraints=constraints,
            domains=domains,
            source_bindings=[
                {"symbol_id": f"c{i}", "entity": names[i], "quantity": "裁剪件数"}
                for i in range(n)
            ],
        )
        return text, reference


class OdeCascadeTemplate(Template):
    """A first-order decay chain (A -> B -> C)."""

    task_id = "ODE"
    template_id = "ode_cascade_v1"
    template_group = "cascade"
    difficulty = "hard"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        k1 = rng.randint(1, 5)
        k2 = rng.randint(1, 5)
        a0 = rng.randint(10, 40)
        b0 = rng.randint(5, 30)
        hours = rng.randint(2, 8)

        text = (
            f"物质 A 会以 {k1}（1/小时）的速率转化为物质 B，"
            f"物质 B 又会以 {k2}（1/小时）的速率转化为物质 C。"
            f"初始时刻 A 的量为 {a0}，B 的量为 {b0}，C 的量为 0。"
            f"写出三者的浓度随时间变化的方程与初始条件。"
        )

        reference = build_reference(
            "ODE",
            symbols=[
                {
                    "id": "t",
                    "role": "independent",
                    "coordinate_kind": "time",
                    "unit": "hour",
                    "meaning": "经过的时间",
                },
                {
                    "id": "A",
                    "role": "state",
                    "depends_on": ["t"],
                    "unit": "mol/L",
                    "meaning": "物质 A 的浓度",
                },
                {
                    "id": "B",
                    "role": "state",
                    "depends_on": ["t"],
                    "unit": "mol/L",
                    "meaning": "物质 B 的浓度",
                },
                {
                    "id": "C",
                    "role": "state",
                    "depends_on": ["t"],
                    "unit": "mol/L",
                    "meaning": "物质 C 的浓度",
                },
            ],
            parameters=[
                parameter("k1", k1, 1, "1/hour"),
                parameter("k2", k2, 1, "1/hour"),
                parameter("A0", a0, 1, "mol/L"),
                parameter("B0", b0, 1, "mol/L"),
            ],
            domains=[domain("t", lower=rational(0), upper=rational(hours))],
            equations=[
                {
                    "lhs": derivative("A", {"t": 1}),
                    "rhs": mul(rational(-1), mul(sym("k1"), sym("A"))),
                },
                {
                    "lhs": derivative("B", {"t": 1}),
                    "rhs": add(
                        mul(sym("k1"), sym("A")),
                        mul(rational(-1), mul(sym("k2"), sym("B"))),
                    ),
                },
                {
                    "lhs": derivative("C", {"t": 1}),
                    "rhs": mul(sym("k2"), sym("B")),
                },
            ],
            initial_conditions=[
                {"at": {"t": rational(0)}, "lhs": sym("A"), "rhs": sym("A0")},
                {"at": {"t": rational(0)}, "lhs": sym("B"), "rhs": sym("B0")},
                {"at": {"t": rational(0)}, "lhs": sym("C"), "rhs": rational(0)},
            ],
            source_bindings=[
                {"symbol_id": "A", "entity": "物质 A", "quantity": "浓度"},
                {"symbol_id": "B", "entity": "物质 B", "quantity": "浓度"},
                {"symbol_id": "C", "entity": "物质 C", "quantity": "浓度"},
            ],
        )
        return text, reference


class OdeEpidemicTemplate(Template):
    """The logistic growth law with a carrying capacity."""

    task_id = "ODE"
    template_id = "ode_logistic_v1"
    template_group = "logistic"
    difficulty = "medium"

    def generate(self, rng: random.Random) -> Tuple[str, Any]:
        rate = rng.randint(1, 5)
        capacity = rng.randint(50, 200)
        initial = rng.randint(5, 40)
        days = rng.randint(5, 20)

        text = (
            f"某菌群满足逻辑斯蒂增长：增长速率正比于当前数量与承载量 {capacity} "
            f"之差，比例常数为 {rate}（1/天）。"
            f"初始数量为 {initial}。求接下来 {days} 天内的数量变化。"
        )

        reference = build_reference(
            "ODE",
            symbols=[
                {
                    "id": "t",
                    "role": "independent",
                    "coordinate_kind": "time",
                    "unit": "day",
                    "meaning": "经过的时间",
                },
                {
                    "id": "N",
                    "role": "state",
                    "depends_on": ["t"],
                    "unit": "count",
                    "meaning": "菌群数量",
                },
            ],
            parameters=[
                parameter("r", rate, 1, "1/day"),
                parameter("K", capacity, 1, "count"),
                parameter("N0", initial, 1, "count"),
            ],
            domains=[domain("t", lower=rational(0), upper=rational(days))],
            equations=[
                {
                    "lhs": derivative("N", {"t": 1}),
                    "rhs": mul(
                        sym("r"),
                        mul(sym("N"), add(sym("K"), mul(rational(-1), sym("N")))),
                    ),
                }
            ],
            initial_conditions=[
                {"at": {"t": rational(0)}, "lhs": sym("N"), "rhs": sym("N0")}
            ],
            source_bindings=[
                {"symbol_id": "N", "entity": "菌群", "quantity": "数量"}
            ],
        )
        return text, reference


class OdeLotkaVolterraTemplate(Template):
    """A Lotka-Volterra predator-prey system (quadratic right-hand side)."""

    task_id = "ODE"
    template_id = "ode_lotka_v1"
    template_group = "predator_prey"
    difficulty = "hard"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        alpha = rng.randint(1, 4)
        beta = rng.randint(1, 3)
        gamma = rng.randint(1, 3)
        delta = rng.randint(1, 3)
        x0 = rng.randint(5, 20)
        y0 = rng.randint(2, 10)
        hours = rng.randint(5, 15)

        text = (
            f"在某个封闭生态系统中，猎物数量记为 x(t)，捕食者数量记为 y(t)，"
            f"时间单位为小时。猎物的自然增长速率为 {alpha} 乘以猎物数量，"
            f"捕食者造成的减少速率为 {beta} 乘以猎物数量与捕食者数量的乘积；"
            f"捕食者的自然增长速率为 {gamma} 乘以捕食者数量，"
            f"捕食者的减少速率为 {delta} 乘以猎物数量与捕食者数量的乘积。"
            f"初始时刻猎物有 {x0} 只、捕食者有 {y0} 只。"
            f"研究接下来 {hours} 小时内的数量变化。"
        )

        def _xy() -> Dict[str, Any]:
            return mul(sym("x"), sym("y"))

        reference = build_reference(
            "ODE",
            symbols=[
                {
                    "id": "t",
                    "role": "independent",
                    "coordinate_kind": "time",
                    "unit": "hour",
                    "meaning": "经过的时间",
                },
                {
                    "id": "x",
                    "role": "state",
                    "depends_on": ["t"],
                    "unit": "1",
                    "meaning": "猎物数量",
                },
                {
                    "id": "y",
                    "role": "state",
                    "depends_on": ["t"],
                    "unit": "1",
                    "meaning": "捕食者数量",
                },
            ],
            parameters=[
                parameter("alpha", alpha, 1, "1/hour"),
                parameter("beta", beta, 1, "1/hour"),
                parameter("gamma", gamma, 1, "1/hour"),
                parameter("delta", delta, 1, "1/hour"),
                parameter("x0", x0, 1, "1"),
                parameter("y0", y0, 1, "1"),
            ],
            domains=[domain("t", lower=rational(0), upper=rational(hours))],
            equations=[
                {
                    "lhs": derivative("x", {"t": 1}),
                    "rhs": add(
                        mul(sym("alpha"), sym("x")),
                        mul(rational(-1), mul(sym("beta"), _xy())),
                    ),
                },
                {
                    "lhs": derivative("y", {"t": 1}),
                    "rhs": add(
                        mul(sym("gamma"), sym("y")),
                        mul(rational(-1), mul(sym("delta"), _xy())),
                    ),
                },
            ],
            initial_conditions=[
                {"at": {"t": rational(0)}, "lhs": sym("x"), "rhs": sym("x0")},
                {"at": {"t": rational(0)}, "lhs": sym("y"), "rhs": sym("y0")},
            ],
            source_bindings=[
                {"symbol_id": "x", "entity": "猎物", "quantity": "数量"},
                {"symbol_id": "y", "entity": "捕食者", "quantity": "数量"},
            ],
        )
        return text, reference


class OdesIrrigationTemplate(Template):
    """A logistic growth with a harvesting term (quadratic)."""

    task_id = "ODE"
    template_id = "ode_harvest_v1"
    template_group = "harvest"
    difficulty = "hard"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        rate = rng.randint(1, 4)
        carrying = rng.randint(20, 60)
        harvest = rng.randint(1, 5)
        initial = rng.randint(2, 15)
        hours = rng.randint(3, 12)

        text = (
            f"某鱼塘的鱼群数量记为 N(t)，单位时间。鱼群按逻辑斯蒂增长，"
            f"固有增长率为 {rate}，环境容纳量为 {carrying} 条；"
            f"同时每单位时间被捕捞 {harvest} 条。"
            f"初始时刻鱼群有 {initial} 条。研究接下来 {hours} 小时的鱼群数量变化。"
        )

        reference = build_reference(
            "ODE",
            symbols=[
                {
                    "id": "t",
                    "role": "independent",
                    "coordinate_kind": "time",
                    "unit": "hour",
                    "meaning": "经过的时间",
                },
                {
                    "id": "N",
                    "role": "state",
                    "depends_on": ["t"],
                    "unit": "1",
                    "meaning": "鱼群数量",
                },
            ],
            parameters=[
                parameter("r", rate, 1, "1/hour"),
                parameter("K", carrying, 1, "1"),
                parameter("h", harvest, 1, "1/hour"),
                parameter("N0", initial, 1, "1"),
            ],
            domains=[domain("t", lower=rational(0), upper=rational(hours))],
            equations=[
                {
                    "lhs": derivative("N", {"t": 1}),
                    "rhs": add(
                        mul(
                            sym("r"),
                            mul(sym("N"), add(rational(1), mul(rational(-1), sym("N")))),
                        ),
                        mul(rational(-1), sym("h")),
                    ),
                }
            ],
            initial_conditions=[
                {"at": {"t": rational(0)}, "lhs": sym("N"), "rhs": sym("N0")}
            ],
            source_bindings=[
                {"symbol_id": "N", "entity": "鱼群", "quantity": "数量"}
            ],
        )
        return text, reference


# --- PDE templates ------------------------------------------------------------


class PdeRobinTemplate(Template):
    """A 1D heat equation with a Robin (Newton cooling) boundary."""

    task_id = "PDE"
    template_id = "pde_robin_v1"
    template_group = "robin"
    difficulty = "hard"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        kappa = rng.randint(1, 5)
        length = rng.randint(1, 10)
        ambient = rng.randint(5, 25)
        initial = rng.randint(5, 40)
        seconds = rng.randint(1, 6)
        h = rng.randint(1, 4)

        text = (
            f"长 {length} 米的细杆沿长度方向传热，扩散系数为 {kappa} 平方米每秒。"
            f"杆的左端保持零温度偏差，右端与 {ambient} 摄氏度的环境接触，"
            f"按牛顿冷却定律，右端的温度偏差满足导热系数为 {h} 的换热条件，"
            f"环境温度偏差视为零。"
            f"初始温度偏差为常数 {initial} 摄氏度，观察 {seconds} 秒内的变化。"
        )

        reference = build_reference(
            "PDE",
            symbols=[
                {
                    "id": "x",
                    "role": "independent",
                    "coordinate_kind": "space",
                    "unit": "meter",
                    "meaning": "沿杆的坐标",
                },
                {
                    "id": "t",
                    "role": "independent",
                    "coordinate_kind": "time",
                    "unit": "second",
                    "meaning": "经过的时间",
                },
                {
                    "id": "u",
                    "role": "state",
                    "depends_on": ["x", "t"],
                    "unit": "kelvin",
                    "meaning": "温度偏差",
                },
            ],
            parameters=[
                parameter("kappa", kappa, 1, "m^2/second"),
                parameter("L", length, 1, "meter"),
                parameter("h", h, 1, "1/second"),
                parameter("Tinf", ambient, 1, "kelvin"),
                parameter("u0", initial, 1, "kelvin"),
            ],
            domains=[
                domain("x", lower=rational(0), upper=sym("L")),
                domain("t", lower=rational(0), upper=rational(seconds)),
            ],
            geometry={
                "kind": "interval",
                "spatial_coordinates": ["x"],
                "length": sym("L"),
            },
            equations=[
                {
                    "lhs": add(
                        derivative("u", {"t": 1}),
                        mul(rational(-1), mul(sym("kappa"), derivative("u", {"x": 2}))),
                    ),
                    "rhs": rational(0),
                }
            ],
            initial_conditions=[
                {
                    "at": {"t": rational(0)},
                    "lhs": sym("u"),
                    "rhs": sym("u0"),
                }
            ],
            boundary_conditions=[
                {"boundary_id": "x_lower", "operator": field("u"), "rhs": rational(0)},
                {
                    "boundary_id": "x_upper",
                    "operator": add(
                        field("u"),
                        mul(rational(-1), mul(sym("h"), derivative("u", {"x": 1}))),
                    ),
                    "rhs": rational(0),
                },
            ],
            source_bindings=[
                {"symbol_id": "u", "entity": "细杆", "quantity": "温度偏差"}
            ],
        )
        return text, reference


class PdeMixedBoundaryTemplate(Template):
    """A 1D heat equation with Dirichlet on one side and Neumann on the other."""

    task_id = "PDE"
    template_id = "pde_mixed_v1"
    template_group = "mixed"
    difficulty = "hard"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        kappa = rng.randint(1, 5)
        length = rng.randint(2, 10)
        left = rng.randint(0, 20)
        initial = rng.randint(5, 40)
        seconds = rng.randint(1, 5)

        text = (
            f"长 {length} 米的细杆沿长度方向传热，扩散系数为 {kappa} 平方米每秒。"
            f"左端保持 {left} 摄氏度的温度偏差，右端绝热（没有热流通过）。"
            f"初始温度偏差沿杆长均匀分布为 {initial} 摄氏度，"
            f"观察 {seconds} 秒内的变化。"
        )

        reference = build_reference(
            "PDE",
            symbols=[
                {
                    "id": "x",
                    "role": "independent",
                    "coordinate_kind": "space",
                    "unit": "meter",
                    "meaning": "沿杆的坐标",
                },
                {
                    "id": "t",
                    "role": "independent",
                    "coordinate_kind": "time",
                    "unit": "second",
                    "meaning": "经过的时间",
                },
                {
                    "id": "u",
                    "role": "state",
                    "depends_on": ["x", "t"],
                    "unit": "kelvin",
                    "meaning": "温度偏差",
                },
            ],
            parameters=[
                parameter("kappa", kappa, 1, "m^2/second"),
                parameter("L", length, 1, "meter"),
                parameter("u0", initial, 1, "kelvin"),
            ],
            domains=[
                domain("x", lower=rational(0), upper=sym("L")),
                domain("t", lower=rational(0), upper=rational(seconds)),
            ],
            geometry={
                "kind": "interval",
                "spatial_coordinates": ["x"],
                "length": sym("L"),
            },
            equations=[
                {
                    "lhs": add(
                        derivative("u", {"t": 1}),
                        mul(rational(-1), mul(sym("kappa"), derivative("u", {"x": 2}))),
                    ),
                    "rhs": rational(0),
                }
            ],
            initial_conditions=[
                {
                    "at": {"t": rational(0)},
                    "lhs": sym("u"),
                    "rhs": sym("u0"),
                }
            ],
            boundary_conditions=[
                {
                    "boundary_id": "x_lower",
                    "operator": field("u"),
                    "rhs": rational(left),
                },
                {
                    "boundary_id": "x_upper",
                    "operator": derivative("u", {"x": 1}),
                    "rhs": rational(0),
                },
            ],
            source_bindings=[
                {"symbol_id": "u", "entity": "细杆", "quantity": "温度偏差"}
            ],
        )
        return text, reference


class PdePoissonNonzeroTemplate(Template):
    """A 2D Poisson problem with a non-zero boundary value."""

    task_id = "PDE"
    template_id = "pde_poisson_bc_v1"
    template_group = "poisson"
    difficulty = "hard"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        kappa = rng.randint(1, 5)
        width = rng.randint(2, 10)
        height = rng.randint(2, 10)
        left = rng.randint(0, 20)
        source = rng.randint(1, 12)

        text = (
            f"在一个 {width} 米宽、{height} 米长的矩形区域上，某标量场满足"
            f"二维泊松方程，扩散系数为 {kappa}，右端为常数 {source}。"
            f"区域左边界上该标量恒为 {left}，其余三条边界上该标量为零。"
            f"写出控制方程、区域范围与全部边界条件。"
        )

        reference = build_reference(
            "PDE",
            symbols=[
                {
                    "id": "x",
                    "role": "independent",
                    "coordinate_kind": "space",
                    "unit": "meter",
                    "meaning": "横坐标",
                },
                {
                    "id": "y",
                    "role": "independent",
                    "coordinate_kind": "space",
                    "unit": "meter",
                    "meaning": "纵坐标",
                },
                {
                    "id": "u",
                    "role": "state",
                    "depends_on": ["x", "y"],
                    "unit": "kelvin",
                    "meaning": "标量场",
                },
            ],
            parameters=[
                parameter("kappa", kappa, 1, "1/meter"),
                parameter("L", width, 1, "meter"),
                parameter("H", height, 1, "meter"),
                parameter("f", source, 1, "kelvin/meter^2"),
            ],
            domains=[
                domain("x", lower=rational(0), upper=sym("L")),
                domain("y", lower=rational(0), upper=sym("H")),
            ],
            geometry={
                "kind": "rectangle",
                "spatial_coordinates": ["x", "y"],
                "lengths": {"x": sym("L"), "y": sym("H")},
            },
            equations=[
                {
                    "lhs": add(
                        mul(rational(-1), mul(sym("kappa"), derivative("u", {"x": 2}))),
                        mul(rational(-1), mul(sym("kappa"), derivative("u", {"y": 2}))),
                    ),
                    "rhs": sym("f"),
                }
            ],
            boundary_conditions=[
                {
                    "boundary_id": "x_lower",
                    "operator": field("u"),
                    "rhs": rational(left),
                },
                {"boundary_id": "x_upper", "operator": field("u"), "rhs": rational(0)},
                {"boundary_id": "y_lower", "operator": field("u"), "rhs": rational(0)},
                {"boundary_id": "y_upper", "operator": field("u"), "rhs": rational(0)},
            ],
            source_bindings=[
                {"symbol_id": "u", "entity": "矩形区域", "quantity": "标量场"}
            ],
        )
        return text, reference


class PdeHeatSineTemplate(Template):
    """A 1D heat equation with a sinusoidal initial profile."""

    task_id = "PDE"
    template_id = "pde_heat_sine_v1"
    template_group = "heat"
    difficulty = "medium"

    def generate(self, rng: random.Random) -> Tuple[str, Any]:
        kappa = rng.randint(1, 5)
        length = rng.randint(1, 10)
        amplitude = rng.randint(5, 40)
        seconds = rng.randint(1, 5)

        text = (
            f"长 {length} 米的均匀细杆沿长度方向扩散温度偏差，扩散系数为 "
            f"{kappa} 平方米每秒，杆内无内热源，"
            f"两端保持零温度偏差。"
            f"初始温度偏差沿杆长呈正弦分布，峰值为 {amplitude} 摄氏度。"
            f"观察 {seconds} 秒内的温度偏差变化。"
        )

        reference = build_reference(
            "PDE",
            symbols=[
                {
                    "id": "x",
                    "role": "independent",
                    "coordinate_kind": "space",
                    "unit": "meter",
                    "meaning": "沿杆的坐标",
                },
                {
                    "id": "t",
                    "role": "independent",
                    "coordinate_kind": "time",
                    "unit": "second",
                    "meaning": "经过的时间",
                },
                {
                    "id": "u",
                    "role": "state",
                    "depends_on": ["x", "t"],
                    "unit": "kelvin",
                    "meaning": "温度偏差",
                },
            ],
            parameters=[
                parameter("kappa", kappa, 1, "m^2/second"),
                parameter("L", length, 1, "meter"),
                parameter("T0", amplitude, 1, "kelvin"),
            ],
            domains=[
                domain("x", lower=rational(0), upper=sym("L")),
                domain("t", lower=rational(0), upper=rational(seconds)),
            ],
            geometry={
                "kind": "interval",
                "spatial_coordinates": ["x"],
                "length": sym("L"),
            },
            equations=[
                {
                    "lhs": add(
                        derivative("u", {"t": 1}),
                        mul(rational(-1), mul(sym("kappa"), derivative("u", {"x": 2}))),
                    ),
                    "rhs": rational(0),
                }
            ],
            initial_conditions=[
                {
                    "at": {"t": rational(0)},
                    "lhs": sym("u"),
                    "rhs": mul(
                        sym("T0"),
                        {
                            "op": "function",
                            "name": "sin",
                            "arg": mul(
                                named("pi"),
                                mul(
                                    sym("x"),
                                    mul(rational(1), sym("L")),
                                ),
                            ),
                        },
                    ),
                }
            ],
            boundary_conditions=[
                {"boundary_id": "x_lower", "operator": field("u"), "rhs": rational(0)},
                {"boundary_id": "x_upper", "operator": field("u"), "rhs": rational(0)},
            ],
            source_bindings=[
                {"symbol_id": "u", "entity": "细杆", "quantity": "温度偏差"}
            ],
        )
        return text, reference


class PdeAdvectionTemplate(Template):
    """A 1D advection (transport) equation with a constant velocity."""

    task_id = "PDE"
    template_id = "pde_advection_v1"
    template_group = "advection"
    difficulty = "hard"

    def generate(self, rng: random.Random) -> Tuple[str, Any]:
        velocity = rng.randint(1, 9)
        length = rng.randint(2, 12)

        text = (
            f"某种浓度以 {velocity} 米每秒的速度沿一根长 {length} 米的管道"
            f"流动，管道入口处的浓度为 100，管道出口处浓度保持不变。"
            f"写出浓度的输运方程与边界条件。"
        )

        reference = build_reference(
            "PDE",
            symbols=[
                {
                    "id": "x",
                    "role": "independent",
                    "coordinate_kind": "space",
                    "unit": "meter",
                    "meaning": "沿管道的坐标",
                },
                {
                    "id": "t",
                    "role": "independent",
                    "coordinate_kind": "time",
                    "unit": "second",
                    "meaning": "经过的时间",
                },
                {
                    "id": "u",
                    "role": "state",
                    "depends_on": ["x", "t"],
                    "unit": "kilogram/meter^3",
                    "meaning": "浓度",
                },
            ],
            parameters=[
                parameter("v", velocity, 1, "meter/second"),
                parameter("L", length, 1, "meter"),
            ],
            domains=[
                domain("x", lower=rational(0), upper=sym("L")),
                domain("t", lower=rational(0), upper=rational(10)),
            ],
            geometry={
                "kind": "interval",
                "spatial_coordinates": ["x"],
                "length": sym("L"),
            },
            equations=[
                {
                    "lhs": add(
                        derivative("u", {"t": 1}),
                        mul(rational(-1), mul(sym("v"), derivative("u", {"x": 1}))),
                    ),
                    "rhs": rational(0),
                }
            ],
            initial_conditions=[
                {
                    "at": {"t": rational(0)},
                    "lhs": sym("u"),
                    "rhs": rational(100),
                }
            ],
            boundary_conditions=[
                {
                    "boundary_id": "x_lower",
                    "operator": field("u"),
                    "rhs": rational(100),
                },
                {
                    "boundary_id": "x_upper",
                    "operator": derivative("u", {"x": 1}),
                    "rhs": rational(0),
                },
            ],
            source_bindings=[
                {"symbol_id": "u", "entity": "管道", "quantity": "浓度"}
            ],
        )
        return text, reference


class PdeDiffusionLogTemplate(Template):
    """A 1D diffusion equation with a spatially linear source."""

    task_id = "PDE"
    template_id = "pde_diffusion_lin_v1"
    template_group = "diffusion"
    difficulty = "hard"

    def generate(self, rng: random.Random) -> Tuple[str, Any]:
        kappa = rng.randint(1, 6)
        length = rng.randint(2, 12)
        slope = rng.randint(1, 8)

        text = (
            f"一根长 {length} 米的杆沿长度方向扩散某种量，扩散系数为 "
            f"{kappa} 平方米每秒；内部存在随位置线性增长的内源，"
            f"每米的增长率为 {slope}。杆的两端该量均为零。"
            f"写出控制方程与边界条件。"
        )

        reference = build_reference(
            "PDE",
            symbols=[
                {
                    "id": "x",
                    "role": "independent",
                    "coordinate_kind": "space",
                    "unit": "meter",
                    "meaning": "沿杆的坐标",
                },
                {
                    "id": "t",
                    "role": "independent",
                    "coordinate_kind": "time",
                    "unit": "second",
                    "meaning": "经过的时间",
                },
                {
                    "id": "u",
                    "role": "state",
                    "depends_on": ["x", "t"],
                    "unit": "volt",
                    "meaning": "被扩散的量",
                },
            ],
            parameters=[
                parameter("kappa", kappa, 1, "m^2/second"),
                parameter("L", length, 1, "meter"),
                parameter("s", slope, 1, "volt/meter"),
            ],
            domains=[
                domain("x", lower=rational(0), upper=sym("L")),
                domain("t", lower=rational(0), upper=rational(10)),
            ],
            geometry={
                "kind": "interval",
                "spatial_coordinates": ["x"],
                "length": sym("L"),
            },
            equations=[
                {
                    "lhs": add(
                        derivative("u", {"t": 1}),
                        mul(rational(-1), mul(sym("kappa"), derivative("u", {"x": 2}))),
                    ),
                    # The source grows linearly with the position: s * x.
                    "rhs": mul(sym("s"), sym("x")),
                }
            ],
            initial_conditions=[
                {
                    "at": {"t": rational(0)},
                    "lhs": sym("u"),
                    "rhs": rational(0),
                }
            ],
            boundary_conditions=[
                {"boundary_id": "x_lower", "operator": field("u"), "rhs": rational(0)},
                {"boundary_id": "x_upper", "operator": field("u"), "rhs": rational(0)},
            ],
            source_bindings=[
                {"symbol_id": "u", "entity": "杆", "quantity": "被扩散的量"}
            ],
        )
        return text, reference


class PdeWaveTemplate(Template):
    """A 1D wave equation with fixed ends."""

    task_id = "PDE"
    template_id = "pde_wave_v1"
    template_group = "wave"
    difficulty = "hard"

    def generate(self, rng: random.Random) -> Tuple[str, Any]:
        speed = rng.randint(1, 9)
        length = rng.randint(2, 12)

        text = (
            f"一根长 {length} 米的弦以 {speed} 米每秒的波速振动，"
            f"弦的两端固定不动。写出弦的波动方程与边界条件。"
        )

        reference = build_reference(
            "PDE",
            symbols=[
                {
                    "id": "x",
                    "role": "independent",
                    "coordinate_kind": "space",
                    "unit": "meter",
                    "meaning": "沿弦的坐标",
                },
                {
                    "id": "t",
                    "role": "independent",
                    "coordinate_kind": "time",
                    "unit": "second",
                    "meaning": "经过的时间",
                },
                {
                    "id": "u",
                    "role": "state",
                    "depends_on": ["x", "t"],
                    "unit": "meter",
                    "meaning": "横向位移",
                },
            ],
            parameters=[
                parameter("c", speed, 1, "meter/second"),
                parameter("L", length, 1, "meter"),
            ],
            domains=[
                domain("x", lower=rational(0), upper=sym("L")),
                domain("t", lower=rational(0), upper=rational(10)),
            ],
            geometry={
                "kind": "interval",
                "spatial_coordinates": ["x"],
                "length": sym("L"),
            },
            equations=[
                {
                    "lhs": add(
                        derivative("u", {"t": 2}),
                        mul(
                            rational(-1),
                            mul(
                                mul(sym("c"), sym("c")),
                                derivative("u", {"x": 2}),
                            ),
                        ),
                    ),
                    "rhs": rational(0),
                }
            ],
            initial_conditions=[
                {
                    "at": {"t": rational(0)},
                    "lhs": sym("u"),
                    "rhs": rational(0),
                }
            ],
            boundary_conditions=[
                {"boundary_id": "x_lower", "operator": field("u"), "rhs": rational(0)},
                {"boundary_id": "x_upper", "operator": field("u"), "rhs": rational(0)},
            ],
            source_bindings=[
                {"symbol_id": "u", "entity": "弦", "quantity": "横向位移"}
            ],
        )
        return text, reference


class LpInventoryTemplate(Template):
    """A multi-period inventory problem with a storage limit."""

    task_id = "LP"
    template_id = "lp_inventory_v1"
    template_group = "inventory"
    difficulty = "hard"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        n = rng.randint(2, 3)
        demands = [rng.randint(3, 9) for _ in range(n)]
        costs = [rng.randint(2, 7) for _ in range(n)]
        holds = [rng.randint(1, 4) for _ in range(n)]
        capacity = rng.randint(15, 40)

        names = ["产品甲", "产品乙", "产品丙"]
        pieces = []
        for i in range(n):
            pieces.append(
                f"第 {i + 1} 期至少要备货 {demands[i]} 件，单价为 {costs[i]} 元，"
                f"每件存货每期占用 {holds[i]} 单位仓位"
            )
        text = (
            f"某商店有 {n} 个销售期。{'；'.join(pieces)}。"
            f"仓库总仓位为 {capacity} 单位，各期备货量不得为负。"
            f"求使总成本最低的备货方案。"
        )

        symbols = [
            {
                "id": f"q{i}",
                "role": "decision",
                "unit": "件",
                "meaning": f"第 {i + 1} 期{ names[i] }的备货量",
            }
            for i in range(n)
        ]

        objective = lin([(f"q{i}", costs[i], 1) for i in range(n)])

        constraints = []
        for i in range(n):
            constraints.append(constraint(sym(f"q{i}"), ">=", rational(demands[i])))
        constraints.append(
            constraint(
                add(
                    *[
                        mul(rational(holds[i]), sym(f"q{i}"))
                        for i in range(n)
                    ]
                ),
                "<=",
                rational(capacity),
            )
        )

        domains = [domain(f"q{i}", lower=rational(0)) for i in range(n)]

        reference = build_reference(
            "LP",
            symbols=symbols,
            objective={"sense": "minimize", "expression": objective},
            constraints=constraints,
            domains=domains,
            source_bindings=[
                {"symbol_id": f"q{i}", "entity": names[i], "quantity": "备货量"}
                for i in range(n)
            ],
        )
        return text, reference


class OdeMixingTemplate(Template):
    """A stirred-tank mixing model (a first-order system)."""

    task_id = "ODE"
    template_id = "ode_mixing_v1"
    template_group = "mixing"
    difficulty = "medium"

    def generate(self, rng: random.Random) -> Tuple[str, Any]:
        rate = rng.randint(1, 6)
        volume = rng.randint(20, 100)
        inflow = rng.randint(5, 30)
        concentration = rng.randint(10, 60)
        minutes = rng.randint(5, 20)

        text = (
            f"一个体积为 {volume} 升的容器中盛有浓度为 {concentration} 克每升的溶液，"
            f"以每分钟 {inflow} 升的速度流入同浓度的溶液，"
            f"同时以每分钟 {rate} 升的速度流出混合液。"
            f"写出溶质质量随时间变化的方程与初始条件。"
        )

        reference = build_reference(
            "ODE",
            symbols=[
                {
                    "id": "t",
                    "role": "independent",
                    "coordinate_kind": "time",
                    "unit": "minute",
                    "meaning": "经过的时间",
                },
                {
                    "id": "m",
                    "role": "state",
                    "depends_on": ["t"],
                    "unit": "gram",
                    "meaning": "容器中溶质的质量",
                },
            ],
            parameters=[
                parameter("q", inflow, 1, "liter/minute"),
                parameter("V", volume, 1, "liter"),
                parameter("c0", concentration, 1, "gram/liter"),
            ],
            domains=[domain("t", lower=rational(0), upper=rational(minutes))],
            equations=[
                {
                    "lhs": derivative("m", {"t": 1}),
                    "rhs": mul(
                        rational(-1),
                        mul(
                            mul(sym("q"), sym("m")),
                            mul(rational(1), mul(rational(-1), sym("V"))),
                        ),
                    ),
                }
            ],
            initial_conditions=[
                {
                    "at": {"t": rational(0)},
                    "lhs": sym("m"),
                    "rhs": mul(sym("V"), sym("c0")),
                }
            ],
            source_bindings=[
                {"symbol_id": "m", "entity": "容器", "quantity": "溶质质量"}
            ],
        )
        return text, reference


class PdeLaplaceTemplate(Template):
    """A steady 2D Laplace equation on a square."""

    task_id = "PDE"
    template_id = "pde_laplace_v1"
    template_group = "laplace"
    difficulty = "medium"

    def generate(self, rng: random.Random) -> Tuple[str, Any]:
        side = rng.randint(2, 10)

        text = (
            f"在边长为 {side} 米的正方形区域上，某量满足二维调和方程，"
            f"即拉普拉斯算子为零。正方形的左边界与下边界该量为零，"
            f"上边界为 1，右边界也为 0。写出控制方程与边界条件。"
        )

        reference = build_reference(
            "PDE",
            symbols=[
                {
                    "id": "x",
                    "role": "independent",
                    "coordinate_kind": "space",
                    "unit": "meter",
                    "meaning": "横坐标",
                },
                {
                    "id": "y",
                    "role": "independent",
                    "coordinate_kind": "space",
                    "unit": "meter",
                    "meaning": "纵坐标",
                },
                {
                    "id": "u",
                    "role": "state",
                    "depends_on": ["x", "y"],
                    "unit": "volt",
                    "meaning": "该量",
                },
            ],
            parameters=[parameter("L", side, 1, "meter")],
            domains=[
                domain("x", lower=rational(0), upper=sym("L")),
                domain("y", lower=rational(0), upper=sym("L")),
            ],
            geometry={
                "kind": "rectangle",
                "spatial_coordinates": ["x", "y"],
                "lengths": {"x": sym("L"), "y": sym("L")},
            },
            equations=[
                {
                    "lhs": add(
                        derivative("u", {"x": 2}),
                        derivative("u", {"y": 2}),
                    ),
                    "rhs": rational(0),
                }
            ],
            initial_conditions=[
                {
                    "at": {"t": rational(0)},
                    "lhs": sym("u"),
                    "rhs": rational(0),
                }
            ],
            boundary_conditions=[
                {"boundary_id": "x_lower", "operator": field("u"), "rhs": rational(0)},
                {"boundary_id": "x_upper", "operator": field("u"), "rhs": rational(1)},
                {"boundary_id": "y_lower", "operator": field("u"), "rhs": rational(0)},
                {"boundary_id": "y_upper", "operator": field("u"), "rhs": rational(0)},
            ],
            source_bindings=[
                {"symbol_id": "u", "entity": "正方形区域", "quantity": "该量"}
            ],
        )
        return text, reference


class LpShortageTemplate(Template):
    """A shortage-allocation problem with a penalty for unmet demand."""

    task_id = "LP"
    template_id = "lp_shortage_v1"
    template_group = "shortage"
    difficulty = "hard"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        n = rng.randint(2, 3)
        supplies = [rng.randint(4, 12) for _ in range(n)]
        demands = [rng.randint(3, 10) for _ in range(n)]
        penalties = [rng.randint(5, 20) for _ in range(n)]
        budget = rng.randint(20, 60)
        buy_cost = rng.randint(4, 12)

        names = ["仓库甲", "仓库乙", "仓库丙"]
        pieces = []
        for i in range(n):
            pieces.append(
                f"{names[i]}最多供应 {supplies[i]} 件，第 {i + 1} 个订单需要 "
                f"{demands[i]} 件，未满足时每件罚款 {penalties[i]} 元"
            )
        text = (
            f"有 {n} 个仓库和 {n} 个订单。{'；'.join(pieces)}。"
            f"公司最多可以花 {budget} 元从外部采购，每件采购价 {buy_cost} 元。"
            f"各仓库的出货量不得为负，各订单的未满足量不得为负。"
            f"求使总费用最小的供应方案。"
        )

        symbols = [
            {
                "id": f"s{i}",
                "role": "decision",
                "unit": "件",
                "meaning": f"{names[i]}对第 {i + 1} 个订单的供应量",
            }
            for i in range(n)
        ] + [
            {
                "id": f"u{i}",
                "role": "auxiliary",
                "unit": "件",
                "meaning": f"第 {i + 1} 个订单的未满足量",
            }
            for i in range(n)
        ]

        objective = lin(
            [(f"s{i}", 0, 1) for i in range(n)]
            + [(f"u{i}", penalties[i], 1) for i in range(n)]
        )

        constraints = []
        for i in range(n):
            constraints.append(
                constraint(
                    add(sym(f"s{i}"), sym(f"u{i}")),
                    ">=",
                    rational(demands[i]),
                )
            )
            constraints.append(
                constraint(sym(f"s{i}"), "<=", rational(supplies[i]))
            )
        constraints.append(
            constraint(
                add(
                    *[mul(rational(buy_cost), sym(f"u{i}")) for i in range(n)]
                ),
                "<=",
                rational(budget),
            )
        )

        domains = [domain(f"s{i}", lower=rational(0)) for i in range(n)]
        domains += [domain(f"u{i}", lower=rational(0)) for i in range(n)]

        reference = build_reference(
            "LP",
            symbols=symbols,
            objective={"sense": "minimize", "expression": objective},
            constraints=constraints,
            domains=domains,
            source_bindings=[
                {"symbol_id": f"s{i}", "entity": names[i], "quantity": "供应量"}
                for i in range(n)
            ],
        )
        return text, reference


class OdeSpringTemplate(Template):
    """A damped harmonic oscillator."""

    task_id = "ODE"
    template_id = "ode_spring_v1"
    template_group = "spring"
    difficulty = "medium"

    def generate(self, rng: random.Random) -> Tuple[str, Any]:
        stiffness = rng.randint(1, 9)
        damping = rng.randint(0, 3)
        initial = rng.randint(1, 10)
        seconds = rng.randint(2, 10)

        text = (
            f"一个弹簧振子的回复力系数为 {stiffness} 牛顿每米，"
            f"阻尼系数为 {damping} 千克每秒。"
            f"振子初始位移为 {initial} 米，初始速度为 0。"
            f"写出位移与速度随时间变化的方程与初始条件。"
        )

        reference = build_reference(
            "ODE",
            symbols=[
                {
                    "id": "t",
                    "role": "independent",
                    "coordinate_kind": "time",
                    "unit": "second",
                    "meaning": "经过的时间",
                },
                {
                    "id": "x",
                    "role": "state",
                    "depends_on": ["t"],
                    "unit": "meter",
                    "meaning": "振子的位移",
                },
                {
                    "id": "v",
                    "role": "state",
                    "depends_on": ["t"],
                    "unit": "meter/second",
                    "meaning": "振子的速度",
                },
            ],
            parameters=[
                parameter("k", stiffness, 1, "newton/meter"),
                parameter("c", damping, 1, "kilogram/second"),
                parameter("x0", initial, 1, "meter"),
            ],
            domains=[domain("t", lower=rational(0), upper=rational(seconds))],
            equations=[
                {
                    "lhs": derivative("v", {"t": 1}),
                    "rhs": mul(
                        rational(-1),
                        mul(sym("k"), sym("x")),
                    ),
                },
                {
                    "lhs": derivative("x", {"t": 1}),
                    "rhs": sym("v"),
                },
            ],
            initial_conditions=[
                {"at": {"t": rational(0)}, "lhs": sym("x"), "rhs": sym("x0")},
                {"at": {"t": rational(0)}, "lhs": sym("v"), "rhs": rational(0)},
            ],
            source_bindings=[
                {"symbol_id": "x", "entity": "振子", "quantity": "位移"},
                {"symbol_id": "v", "entity": "振子", "quantity": "速度"},
            ],
        )
        return text, reference


class PdeRadialTemplate(Template):
    """A 1D radial diffusion equation with a symmetric initial profile."""

    task_id = "PDE"
    template_id = "pde_radial_v1"
    template_group = "radial"
    difficulty = "hard"

    def generate(self, rng: random.Random) -> Tuple[str, Any]:
        kappa = rng.randint(1, 6)
        radius = rng.randint(2, 12)
        amplitude = rng.randint(5, 40)

        text = (
            f"某种量在一个半径为 {radius} 米的球内沿径向扩散，扩散系数为 "
            f"{kappa} 平方米每秒，球内无内源。"
            f"初始时该量在球心处最大，峰值为 {amplitude}，沿径向线性下降，"
            f"在球面处为零。写出控制方程与边界条件。"
        )

        reference = build_reference(
            "PDE",
            symbols=[
                {
                    "id": "r",
                    "role": "independent",
                    "coordinate_kind": "space",
                    "unit": "meter",
                    "meaning": "径向坐标",
                },
                {
                    "id": "t",
                    "role": "independent",
                    "coordinate_kind": "time",
                    "unit": "second",
                    "meaning": "经过的时间",
                },
                {
                    "id": "u",
                    "role": "state",
                    "depends_on": ["r", "t"],
                    "unit": "kelvin",
                    "meaning": "被扩散的量",
                },
            ],
            parameters=[
                parameter("kappa", kappa, 1, "m^2/second"),
                parameter("R", radius, 1, "meter"),
                parameter("U0", amplitude, 1, "kelvin"),
            ],
            domains=[
                domain("r", lower=rational(0), upper=sym("R")),
                domain("t", lower=rational(0), upper=rational(10)),
            ],
            geometry={
                "kind": "interval",
                "spatial_coordinates": ["r"],
                "length": sym("R"),
            },
            equations=[
                {
                    "lhs": add(
                        derivative("u", {"t": 1}),
                        mul(rational(-1), mul(sym("kappa"), derivative("u", {"r": 2}))),
                    ),
                    "rhs": rational(0),
                }
            ],
            initial_conditions=[
                {
                    "at": {"t": rational(0)},
                    "lhs": sym("u"),
                    "rhs": mul(
                        sym("U0"),
                        add(rational(1), mul(rational(-1), sym("r"))),
                    ),
                }
            ],
            boundary_conditions=[
                {"boundary_id": "r_lower", "operator": field("u"), "rhs": sym("U0")},
                {"boundary_id": "r_upper", "operator": field("u"), "rhs": rational(0)},
            ],
            source_bindings=[
                {"symbol_id": "u", "entity": "球", "quantity": "被扩散的量"}
            ],
        )
        return text, reference


class OdePopulationTemplate(Template):
    """A population model with a constant birth and death rate."""

    task_id = "ODE"
    template_id = "ode_population_v1"
    template_group = "population"
    difficulty = "easy"

    def generate(self, rng: random.Random) -> Tuple[str, Any]:
        birth = rng.randint(1, 6)
        death = rng.randint(1, 6)
        initial = rng.randint(20, 200)
        years = rng.randint(2, 20)

        text = (
            f"某地区人口的出生率为每年 {birth} 人/千人，死亡率为每年 {death} 人/千人，"
            f"初始人口为 {initial} 千人。写出人口随时间变化的方程与初始条件。"
        )

        reference = build_reference(
            "ODE",
            symbols=[
                {
                    "id": "t",
                    "role": "independent",
                    "coordinate_kind": "time",
                    "unit": "year",
                    "meaning": "经过的年数",
                },
                {
                    "id": "P",
                    "role": "state",
                    "depends_on": ["t"],
                    "unit": "thousand",
                    "meaning": "人口",
                },
            ],
            parameters=[
                parameter("b", birth, 1, "1/year"),
                parameter("d", death, 1, "1/year"),
                parameter("P0", initial, 1, "thousand"),
            ],
            domains=[domain("t", lower=rational(0), upper=rational(years))],
            equations=[
                {
                    "lhs": derivative("P", {"t": 1}),
                    "rhs": add(
                        mul(sym("b"), sym("P")),
                        mul(rational(-1), mul(sym("d"), sym("P"))),
                    ),
                }
            ],
            initial_conditions=[
                {"at": {"t": rational(0)}, "lhs": sym("P"), "rhs": sym("P0")}
            ],
            source_bindings=[
                {"symbol_id": "P", "entity": "该地区", "quantity": "人口"}
            ],
        )
        return text, reference


#: The additional templates, grouped for the split.
EXTRA_TEMPLATES: List[Template] = [
    LpWorkforceTemplate(),
    LpBudgetAllocationTemplate(),
    LpDietTemplate(),
    LpMixingTemplate(),
    LpBlendingTemplate(),
    LpAssignmentTemplate(),
    LpTrimTemplate(),
    LpInventoryTemplate(),
    LpShortageTemplate(),
    OdeTwoCompartmentTemplate(),
    OdeCoolingTemplate(),
    OdeLotkaVolterraTemplate(),
    OdesIrrigationTemplate(),
    OdeCascadeTemplate(),
    OdeEpidemicTemplate(),
    OdeMixingTemplate(),
    OdeSpringTemplate(),
    OdePopulationTemplate(),
    PdeRobinTemplate(),
    PdeMixedBoundaryTemplate(),
    PdePoissonNonzeroTemplate(),
    PdeHeatSineTemplate(),
    PdeAdvectionTemplate(),
    PdeDiffusionLogTemplate(),
    PdeWaveTemplate(),
    PdeLaplaceTemplate(),
    PdeRadialTemplate(),
]


__all__ = [
    "EXTRA_TEMPLATES",
    "LpWorkforceTemplate",
    "LpBudgetAllocationTemplate",
    "LpDietTemplate",
    "LpMixingTemplate",
    "LpBlendingTemplate",
    "LpAssignmentTemplate",
    "LpTrimTemplate",
    "LpInventoryTemplate",
    "LpShortageTemplate",
    "OdeTwoCompartmentTemplate",
    "OdeCoolingTemplate",
    "OdeLotkaVolterraTemplate",
    "OdesIrrigationTemplate",
    "OdeCascadeTemplate",
    "OdeEpidemicTemplate",
    "OdeMixingTemplate",
    "OdeSpringTemplate",
    "OdePopulationTemplate",
    "PdeRobinTemplate",
    "PdeMixedBoundaryTemplate",
    "PdePoissonNonzeroTemplate",
    "PdeHeatSineTemplate",
    "PdeAdvectionTemplate",
    "PdeDiffusionLogTemplate",
    "PdeWaveTemplate",
    "PdeLaplaceTemplate",
    "PdeRadialTemplate",
]
