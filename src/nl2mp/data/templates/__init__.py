"""Problem templates (M01, section 3.2).

Each template produces a natural-language problem *and* the matching
reference specification.  Because both come from the same numbers, the
reference is correct by construction.

The templates are grouped so that the held-out set can be built from
*different* templates: the framework's split is by template, so a template
that appears in training never appears in testing.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Sequence, Tuple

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
from .extra import EXTRA_TEMPLATES


# --- LP templates ------------------------------------------------------------


class LpProductionTemplate(Template):
    """A two-product production planning problem."""

    task_id = "LP"
    template_id = "lp_production_v1"
    template_group = "production"
    difficulty = "easy"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        p1 = rng.randint(2, 8)
        p2 = rng.randint(3, 12)
        a1 = rng.randint(1, 4)
        a2 = rng.randint(2, 6)
        b1 = rng.randint(1, 4)
        b2 = rng.randint(1, 5)
        r1 = rng.randint(8, 20)
        r2 = rng.randint(8, 25)
        c1 = rng.randint(3, 10)
        c2 = rng.randint(4, 14)

        text = (
            f"某工厂生产产品一和产品二。产品一每件占用原料 {a1} 公斤、"
            f"产能 {b1} 小时，每件净赚 {c1} 元；产品二每件占用原料 {a2} 公斤、"
            f"产能 {b2} 小时，每件净赚 {c2} 元。原料上限 {r1} 公斤，"
            f"总可用产能 {r2} 小时。两种产品的产量都必须是非负数。"
            f"求使总利润最大的生产计划。"
        )

        reference = build_reference(
            "LP",
            symbols=[
                {
                    "id": "x1",
                    "role": "decision",
                    "unit": "件",
                    "meaning": "产品一的产量",
                },
                {
                    "id": "x2",
                    "role": "decision",
                    "unit": "件",
                    "meaning": "产品二的产量",
                },
            ],
            objective={"sense": "maximize", "expression": lin([("x1", c1, 1), ("x2", c2, 1)])},
            constraints=[
                constraint(
                    lin([("x1", a1, 1), ("x2", a2, 1)]), "<=", rational(r1)
                ),
                constraint(
                    lin([("x1", b1, 1), ("x2", b2, 1)]), "<=", rational(r2)
                ),
            ],
            domains=[
                domain("x1", lower=rational(0)),
                domain("x2", lower=rational(0)),
            ],
            source_bindings=[
                {"symbol_id": "x1", "entity": "产品一", "quantity": "产量"},
                {"symbol_id": "x2", "entity": "产品二", "quantity": "产量"},
            ],
        )
        return text, reference


class LpBlendingTemplate(Template):
    """A blending problem with two resources and two products."""

    task_id = "LP"
    template_id = "lp_blending_v1"
    template_group = "blending"
    difficulty = "medium"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        profit1 = rng.randint(4, 12)
        profit2 = rng.randint(4, 14)
        a11 = rng.randint(1, 5)
        a12 = rng.randint(1, 5)
        a21 = rng.randint(1, 5)
        a22 = rng.randint(1, 5)
        b1 = rng.randint(10, 25)
        b2 = rng.randint(10, 25)

        text = (
            f"某工厂混合两种原料得到产品甲和产品乙。产品甲每吨含原料一 "
            f"{a11} 公斤、原料二 {a12} 公斤，每吨利润 {profit1} 元；"
            f"产品乙每吨含原料一 {a21} 公斤、原料二 {a22} 公斤，"
            f"每吨利润 {profit2} 元。原料一库存 {b1} 公斤，原料二库存 {b2} 公斤。"
            f"生产量不能为负。求总利润最大的生产组合。"
        )

        reference = build_reference(
            "LP",
            symbols=[
                {"id": "y1", "role": "decision", "unit": "吨", "meaning": "产品甲的产量"},
                {"id": "y2", "role": "decision", "unit": "吨", "meaning": "产品乙的产量"},
            ],
            objective={
                "sense": "maximize",
                "expression": lin([("y1", profit1, 1), ("y2", profit2, 1)]),
            },
            constraints=[
                constraint(lin([("y1", a11, 1), ("y2", a21, 1)]), "<=", rational(b1)),
                constraint(lin([("y1", a12, 1), ("y2", a22, 1)]), "<=", rational(b2)),
            ],
            domains=[domain("y1", lower=rational(0)), domain("y2", lower=rational(0))],
            source_bindings=[
                {"symbol_id": "y1", "entity": "产品甲", "quantity": "产量"},
                {"symbol_id": "y2", "entity": "产品乙", "quantity": "产量"},
            ],
        )
        return text, reference


class LpKnapsackTemplate(Template):
    """A capital budgeting problem with a budget constraint."""

    task_id = "LP"
    template_id = "lp_knapsack_v1"
    template_group = "investment"
    difficulty = "medium"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        ret1 = rng.randint(5, 15)
        ret2 = rng.randint(5, 18)
        ret3 = rng.randint(5, 20)
        cost1 = rng.randint(2, 6)
        cost2 = rng.randint(3, 8)
        cost3 = rng.randint(4, 10)
        budget = rng.randint(20, 40)
        limit = rng.randint(4, 10)

        text = (
            f"某公司有三个投资项目。项目的预期收益分别为 {ret1}、{ret2}、{ret3} "
            f"万元，投入资金分别为 {cost1}、{cost2}、{cost3} 万元。"
            f"公司可用资金 {budget} 万元，最多只能选 {limit} 个项目。"
            f"每个项目的投资额可以是连续的非负实数。求最大总收益。"
        )

        reference = build_reference(
            "LP",
            symbols=[
                {"id": "i1", "role": "decision", "unit": "万元", "meaning": "项目一的投资额"},
                {"id": "i2", "role": "decision", "unit": "万元", "meaning": "项目二的投资额"},
                {"id": "i3", "role": "decision", "unit": "万元", "meaning": "项目三的投资额"},
            ],
            objective={
                "sense": "maximize",
                "expression": lin(
                    [("i1", ret1, 1), ("i2", ret2, 1), ("i3", ret3, 1)]
                ),
            },
            constraints=[
                constraint(
                    lin([("i1", cost1, 1), ("i2", cost2, 1), ("i3", cost3, 1)]),
                    "<=",
                    rational(budget),
                ),
                constraint(
                    add(
                        lin([("i1", 1, 1)]),
                        lin([("i2", 1, 1)]),
                        lin([("i3", 1, 1)]),
                    ),
                    "<=",
                    rational(limit),
                ),
            ],
            domains=[
                domain("i1", lower=rational(0)),
                domain("i2", lower=rational(0)),
                domain("i3", lower=rational(0)),
            ],
            source_bindings=[
                {"symbol_id": "i1", "entity": "项目一", "quantity": "投资额"},
                {"symbol_id": "i2", "entity": "项目二", "quantity": "投资额"},
                {"symbol_id": "i3", "entity": "项目三", "quantity": "投资额"},
            ],
        )
        return text, reference


class LpTransportationTemplate(Template):
    """A two-warehouse, two-customer transportation problem."""

    task_id = "LP"
    template_id = "lp_transport_v1"
    template_group = "transport"
    difficulty = "hard"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        c11 = rng.randint(2, 9)
        c12 = rng.randint(2, 9)
        c21 = rng.randint(2, 9)
        c22 = rng.randint(2, 9)
        s1 = rng.randint(10, 30)
        s2 = rng.randint(10, 30)
        d1 = rng.randint(8, 25)
        d2 = rng.randint(8, 25)

        text = (
            f"某公司有两个仓库和两个客户。从仓库一到客户一、仓库一到客户二、"
            f"仓库二到客户一、仓库二到客户二的单位运费分别为 {c11}、{c12}、"
            f"{c21}、{c22} 元。仓库一的库存分别为 {s1}、{s2}，"
            f"两个客户的需求量分别为 {d1}、{d2}。"
            f"所有运输量都不能为负。求总运费的最小值。"
        )

        reference = build_reference(
            "LP",
            symbols=[
                {"id": "x11", "role": "decision", "unit": "件", "meaning": "仓库一到客户一的运输量"},
                {"id": "x12", "role": "decision", "unit": "件", "meaning": "仓库一到客户二的运输量"},
                {"id": "x21", "role": "decision", "unit": "件", "meaning": "仓库二到客户一的运输量"},
                {"id": "x22", "role": "decision", "unit": "件", "meaning": "仓库二到客户二的运输量"},
            ],
            objective={
                "sense": "minimize",
                "expression": lin(
                    [
                        ("x11", c11, 1),
                        ("x12", c12, 1),
                        ("x21", c21, 1),
                        ("x22", c22, 1),
                    ]
                ),
            },
            constraints=[
                constraint(
                    lin([("x11", 1, 1), ("x12", 1, 1)]), "<=", rational(s1)
                ),
                constraint(
                    lin([("x21", 1, 1), ("x22", 1, 1)]), "<=", rational(s2)
                ),
                constraint(
                    lin([("x11", 1, 1), ("x21", 1, 1)]), "=", rational(d1)
                ),
                constraint(
                    lin([("x12", 1, 1), ("x22", 1, 1)]), "=", rational(d2)
                ),
            ],
            domains=[
                domain(v, lower=rational(0))
                for v in ("x11", "x12", "x21", "x22")
            ],
            source_bindings=[
                {"symbol_id": "x11", "entity": "仓库一到客户一", "quantity": "运输量"},
                {"symbol_id": "x12", "entity": "仓库一到客户二", "quantity": "运输量"},
                {"symbol_id": "x21", "entity": "仓库二到客户一", "quantity": "运输量"},
                {"symbol_id": "x22", "entity": "仓库二到客户二", "quantity": "运输量"},
            ],
        )
        return text, reference


# --- ODE templates ------------------------------------------------------------


class OdeDecayTemplate(Template):
    """A first-order exponential decay problem."""

    task_id = "ODE"
    template_id = "ode_decay_v1"
    template_group = "decay"
    difficulty = "easy"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        m0 = rng.randint(5, 50)
        num = rng.randint(1, 9)
        den = rng.choice([1, 2, 3, 4, 5, 10])
        horizon = rng.randint(2, 20)

        text = (
            f"某物质初始质量为 {m0} 克，其衰变速度与当前质量成正比，"
            f"比例常数为 {num}/{den} 每小时。求物质质量随时间的变化方程，"
            f"并给出初始条件。观察时间范围是 0 到 {horizon} 小时。"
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
                    "id": "M",
                    "role": "state",
                    "depends_on": ["t"],
                    "unit": "gram",
                    "meaning": "剩余质量",
                },
            ],
            parameters=[
                parameter("k", num, den, "1/hour"),
                parameter("M0", m0, 1, "gram"),
            ],
            domains=[
                domain("t", lower=rational(0), upper=rational(horizon))
            ],
            equations=[
                {
                    "lhs": derivative("M", {"t": 1}),
                    "rhs": neg(mul(sym("k"), field("M"))),
                }
            ],
            initial_conditions=[
                {
                    "at": {"t": rational(0)},
                    "lhs": field("M"),
                    "rhs": sym("M0"),
                }
            ],
            source_bindings=[
                {"symbol_id": "M", "entity": "物质", "quantity": "质量"}
            ],
        )
        return text, reference


class OdeGrowthTemplate(Template):
    """A logistic-style growth problem with a harvesting term."""

    task_id = "ODE"
    template_id = "ode_growth_v1"
    template_group = "growth"
    difficulty = "medium"

    def generate(self, rng: random.Random) -> Tuple[str, Any]:
        r_num = rng.randint(1, 5)
        r_den = rng.choice([1, 2, 4])
        k = rng.randint(20, 200)
        h_num = rng.randint(1, 6)
        h_den = rng.choice([1, 2, 3])
        p0 = rng.randint(5, 40)
        horizon = rng.randint(5, 30)

        text = (
            f"某地区人口满足：人口的自然增长率与现有人口成正比，"
            f"比例常数为 {r_num}/{r_den}；同时每年有固定的迁出量 "
            f"{h_num}/{h_den}（以相同的单位计）。初始人口为 {p0}，"
            f"考察 0 到 {horizon} 年。写出人口变化的微分方程与初始条件。"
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
                    "unit": "人",
                    "meaning": "人口数量",
                },
            ],
            parameters=[
                parameter("r", r_num, r_den, "1/year"),
                parameter("h", h_num, h_den, "1/year"),
                parameter("P0", p0, 1, "人"),
            ],
            domains=[domain("t", lower=rational(0), upper=rational(horizon))],
            equations=[
                {
                    "lhs": derivative("P", {"t": 1}),
                    "rhs": add(
                        mul(sym("r"), field("P")),
                        neg(sym("h")),
                    ),
                }
            ],
            initial_conditions=[
                {
                    "at": {"t": rational(0)},
                    "lhs": field("P"),
                    "rhs": sym("P0"),
                }
            ],
            source_bindings=[
                {"symbol_id": "P", "entity": "人口", "quantity": "数量"}
            ],
        )
        return text, reference


class OdeSecondOrderTemplate(Template):
    """A damped harmonic oscillator."""

    task_id = "ODE"
    template_id = "ode_oscillator_v1"
    template_group = "oscillator"
    difficulty = "hard"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        k = rng.randint(1, 9)
        c = rng.randint(0, 4)
        m = rng.randint(1, 4)
        x0 = rng.randint(1, 10)
        v0 = rng.randint(-5, 5)

        text = (
            f"一个质量为 {m} 千克的物体挂在弹簧上做阻尼振动，"
            f"弹簧劲度系数为 {k} 牛顿每米，阻尼系数为 {c} 牛顿秒每米。"
            f"初始位移为 {x0} 米，初速度为 {v0} 米每秒。"
            f"写出位移关于时间的微分方程和初始条件。"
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
                    "meaning": "位移",
                },
                {
                    "id": "v",
                    "role": "state",
                    "depends_on": ["t"],
                    "unit": "meter/second",
                    "meaning": "速度",
                },
            ],
            parameters=[
                parameter("m", m, 1, "kilogram"),
                parameter("k", k, 1, "newton/meter"),
                parameter("c", c, 1, "newton*second/meter"),
            ],
            domains=[domain("t", lower=rational(0), upper=rational(10))],
            equations=[
                {
                    "lhs": derivative("x", {"t": 1}),
                    "rhs": field("v"),
                },
                {
                    "lhs": derivative("v", {"t": 1}),
                    "rhs": add(
                        mul(rational(-1), mul(sym("k"), field("x"))),
                        mul(rational(-1), mul(sym("c"), field("v"))),
                    ),
                },
            ],
            initial_conditions=[
                {"at": {"t": rational(0)}, "lhs": field("x"), "rhs": rational(x0)},
                {"at": {"t": rational(0)}, "lhs": field("v"), "rhs": rational(v0)},
            ],
            source_bindings=[
                {"symbol_id": "x", "entity": "物体", "quantity": "位移"},
                {"symbol_id": "v", "entity": "物体", "quantity": "速度"},
            ],
        )
        return text, reference


# --- PDE templates ------------------------------------------------------------


class PdeHeatTemplate(Template):
    """One-dimensional heat conduction with Dirichlet boundaries."""

    task_id = "PDE"
    template_id = "pde_heat_v1"
    template_group = "heat"
    difficulty = "easy"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        kappa_num = rng.randint(1, 9)
        kappa_den = rng.choice([1, 2, 4, 10])
        length_num = rng.randint(1, 9)
        length_den = rng.choice([1, 2])
        horizon = rng.randint(1, 10)

        text = (
            f"一根长度为 {length_num}/{length_den} 米的均匀金属棒，"
            f"热扩散系数为 {kappa_num}/{kappa_den} 平方米每秒。"
            f"棒上各点的温度偏差满足一维热传导方程。"
            f"棒的两端保持温度不变（偏差为零）。初始温度偏差按正弦分布。"
            f"考察时间范围 0 到 {horizon} 秒。"
            f"写出控制方程、初始条件和边界条件。"
        )

        reference = build_reference(
            "PDE",
            symbols=[
                {
                    "id": "x",
                    "role": "independent",
                    "coordinate_kind": "space",
                    "unit": "meter",
                    "meaning": "棒上的位置",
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
                parameter("kappa", kappa_num, kappa_den, "m^2/s"),
                parameter("L", length_num, length_den, "meter"),
                parameter("T", horizon, 1, "second"),
            ],
            domains=[
                domain("x", lower=rational(0), upper=sym("L")),
                domain("t", lower=rational(0), upper=sym("T")),
            ],
            geometry={
                "kind": "interval",
                "spatial_coordinates": ["x"],
                "length": sym("L"),
            },
            equations=[
                {
                    "lhs": derivative("u", {"t": 1}),
                    "rhs": mul(sym("kappa"), derivative("u", {"x": 2})),
                }
            ],
            initial_conditions=[
                {
                    "at": {"t": rational(0)},
                    "lhs": field("u"),
                    "rhs": rational(0),
                }
            ],
            boundary_conditions=[
                {
                    "boundary_id": "x_lower",
                    "operator": field("u"),
                    "rhs": rational(0),
                },
                {
                    "boundary_id": "x_upper",
                    "operator": field("u"),
                    "rhs": rational(0),
                },
            ],
            source_bindings=[
                {"symbol_id": "u", "entity": "金属棒", "quantity": "温度"}
            ],
        )
        return text, reference


class PdeHeatSourceTemplate(Template):
    """Heat conduction with a constant internal source."""

    task_id = "PDE"
    template_id = "pde_heat_source_v1"
    template_group = "heat"
    difficulty = "medium"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        kappa_num = rng.randint(1, 5)
        source_num = rng.randint(1, 20)
        length = rng.randint(1, 10)
        horizon = rng.randint(1, 8)

        text = (
            f"考虑一根长度为 {length} 米的棒，热扩散系数为 {kappa_num}。"
            f"棒内部每单位长度每单位时间有恒定热源 {source_num}。"
            f"两端温度偏差为零，初始温度偏差为零。"
            f"时间范围是 0 到 {horizon} 秒。"
            f"写出控制方程、初始条件与边界条件。"
        )

        reference = build_reference(
            "PDE",
            symbols=[
                {
                    "id": "x",
                    "role": "independent",
                    "coordinate_kind": "space",
                    "unit": "meter",
                    "meaning": "棒上的位置",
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
                parameter("kappa", kappa_num, 1, "m^2/s"),
                parameter("L", length, 1, "meter"),
                parameter("T", horizon, 1, "second"),
                parameter("q", source_num, 1, "kelvin/second"),
            ],
            domains=[
                domain("x", lower=rational(0), upper=sym("L")),
                domain("t", lower=rational(0), upper=sym("T")),
            ],
            geometry={
                "kind": "interval",
                "spatial_coordinates": ["x"],
                "length": sym("L"),
            },
            equations=[
                {
                    "lhs": derivative("u", {"t": 1}),
                    "rhs": add(
                        mul(sym("kappa"), derivative("u", {"x": 2})),
                        sym("q"),
                    ),
                }
            ],
            initial_conditions=[
                {
                    "at": {"t": rational(0)},
                    "lhs": field("u"),
                    "rhs": rational(0),
                }
            ],
            boundary_conditions=[
                {
                    "boundary_id": "x_lower",
                    "operator": field("u"),
                    "rhs": rational(0),
                },
                {
                    "boundary_id": "x_upper",
                    "operator": field("u"),
                    "rhs": rational(0),
                },
            ],
            source_bindings=[
                {"symbol_id": "u", "entity": "金属棒", "quantity": "温度"}
            ],
        )
        return text, reference


class PdePoissonTemplate(Template):
    """A two-dimensional Poisson problem on a rectangle."""

    task_id = "PDE"
    template_id = "pde_poisson_v1"
    template_group = "poisson"
    difficulty = "hard"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        kappa = rng.randint(1, 6)
        width = rng.randint(2, 12)
        height = rng.randint(2, 12)
        source = rng.randint(1, 15)

        text = (
            f"在一个 {width} 米宽、{height} 米长的矩形区域上，"
            f"某个量满足二维泊松方程，拉普拉斯项的系数为 {kappa}，"
            f"右端项为常数 {source}。矩形四条边上的该量都为零。"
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
                    "meaning": "电势",
                },
            ],
            parameters=[
                parameter("kappa", kappa, 1, "1/meter"),
                parameter("L", width, 1, "meter"),
                parameter("H", height, 1, "meter"),
                parameter("f", source, 1, "volt/meter^2"),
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
                {"boundary_id": "x_lower", "operator": field("u"), "rhs": rational(0)},
                {"boundary_id": "x_upper", "operator": field("u"), "rhs": rational(0)},
                {"boundary_id": "y_lower", "operator": field("u"), "rhs": rational(0)},
                {"boundary_id": "y_upper", "operator": field("u"), "rhs": rational(0)},
            ],
            source_bindings=[
                {"symbol_id": "u", "entity": "矩形区域", "quantity": "电势"}
            ],
        )
        return text, reference


#: The template registry.  The order matters: the split is deterministic.
BASE_TEMPLATES: List[Template] = [
    LpProductionTemplate(),
    LpBlendingTemplate(),
    LpKnapsackTemplate(),
    LpTransportationTemplate(),
    OdeDecayTemplate(),
    OdeGrowthTemplate(),
    OdeSecondOrderTemplate(),
    PdeHeatTemplate(),
    PdeHeatSourceTemplate(),
    PdePoissonTemplate(),
]

#: Every template of the framework: the easy families plus the harder ones.
#: The extra families give the split enough material for both an ID and an
#: OOD held-out set; with the easy families alone a task with three
#: templates would hand one template to each split and the training set
#: would see a single formulation per task.
ALL_TEMPLATES: List[Template] = BASE_TEMPLATES + list(EXTRA_TEMPLATES)


def templates_for_task(task_id: str) -> List[Template]:
    """All templates of one task."""
    return [t for t in ALL_TEMPLATES if t.task_id == task_id]


__all__ = [
    "ALL_TEMPLATES",
    "BASE_TEMPLATES",
    "templates_for_task",
    "LpProductionTemplate",
    "LpBlendingTemplate",
    "LpKnapsackTemplate",
    "LpTransportationTemplate",
    "OdeDecayTemplate",
    "OdeGrowthTemplate",
    "OdeSecondOrderTemplate",
    "PdeHeatTemplate",
    "PdeHeatSourceTemplate",
    "PdePoissonTemplate",
]
