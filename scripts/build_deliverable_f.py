"""Generate the demonstration document with real, verified data.

Every number and every model in the document comes from running the actual
code, so the document cannot drift away from the implementation.
"""
from __future__ import annotations

import json
import subprocess
import sys
from typing import Any, Dict, List

sys.path.insert(0, ".")

from nl2mp.artifacts.exporters import (
    export_lp,
    export_ode_python,
    export_pde_latex,
)
from nl2mp.data import read_records
from nl2mp.ir.model import ModelIR
from nl2mp.verify.runtime import ProblemContext, VerificationRuntime, VerifierConfig

LINES: List[str] = []


def w(text: str = "") -> None:
    LINES.append(text)


def block(text: str, lang: str = "") -> None:
    w("```" + lang)
    w(text)
    w("```")
    w()


def main() -> int:
    records = read_records("data/dataset/test.jsonl")
    runtime = VerificationRuntime(VerifierConfig(cache_enabled=False))

    w("# 交付物 F：演示案例")
    w()
    w("**范围**：一次从自然语言题面到可运行数学模型的完整演示，以及验证器在")
    w("典型错误上的判定行为。")
    w()
    w("**完成状态**：本文档由 `scripts/build_deliverable_f.py` 自动生成，其中每一个")
    w("模型、每一个判定都由当前代码实际运行产生，不存在手写的示意性输出。")
    w()
    w("---")
    w()
    w("## F.1 演示的总体结构")
    w()
    w("一次完整演示包含五步，每一步都留下可追溯的产物：")
    w()
    w("```")
    w("题面 (ProblemPublic)")
    w("   │  prompts.build_prompt_from_record")
    w("   ▼")
    w("提示词 (只含公开字段)")
    w("   │  策略生成")
    w("   ▼")
    w("候选 ModelIR (JSON)")
    w("   │  ir/parser (白名单 AST，有界资源)")
    w("   ▼")
    w("规范化 CanonicalIR (对齐 + 等价变换)")
    w("   │  verify/{lp,ode,pde}")
    w("   ▼")
    w("验证报告 (PASS / FAIL / UNKNOWN + 证书)")
    w("   │  artifacts/exporters")
    w("   ▼")
    w("多格式产物 (.lp / Python / LaTeX)")
    w("```")
    w()
    w("下面的三个案例分别走 LP、ODE、PDE 三条路径。")
    w()

    # --- one case per task ---------------------------------------------
    for task in ("LP", "ODE", "PDE"):
        record = next(r for r in records if r.task_id == task)
        _demo_case(task, record, runtime)

    # --- the error behaviour -------------------------------------------
    _error_cases(records, runtime)

    # --- the audit matrix ----------------------------------------------
    _audit_section()

    with open("docs/deliverable_F_demonstration.md", "w", encoding="utf-8") as handle:
        handle.write("\n".join(LINES) + "\n")
    print(f"wrote docs/deliverable_F_demonstration.md ({len(LINES)} lines)")
    return 0


def _context(record: Any) -> ProblemContext:
    return ProblemContext(
        problem_id=record.problem_id,
        task_id=record.task_id,
        text=record.text,
        reference_ir=record.reference_ir(),
        allowed_renames=record.allowed_renames,
        unit_labels=record.unit_labels,
        requirements=tuple(record.requirements),
    )


def _demo_case(task: str, record: Any, runtime: VerificationRuntime) -> None:
    w(f"## F.2 {task} 的端到端演示")
    w()
    w(f"**题目**：`{record.problem_id}`（模板 `{record.template_id}`）")
    w()
    w("### 题面")
    w()
    w(f"> {record.text}")
    w()
    w("### 参考 ModelIR")
    w()
    payload = json.dumps(record.reference, ensure_ascii=False, indent=2)
    block(payload, "json")

    # Verify the reference against itself.
    report = runtime.verify(
        _context(record), json.dumps(record.reference, ensure_ascii=False), "ref"
    )
    w("### 验证器对参考规格的判定")
    w()
    w(f"- 判定：`{report.verdict.value}`")
    w(f"- 证据等级：`{report.evidence_level.value}`")
    for component in report.components:
        w(f"- `{component.name}` = {component.score}：{component.detail}")
    w()

    # A defective candidate.
    defective = _defect(record)
    if defective is not None:
        report2 = runtime.verify(
            _context(record), json.dumps(defective, ensure_ascii=False), "bad"
        )
        w("### 验证器对缺陷候选的判定")
        w()
        w(f"- 判定：`{report2.verdict.value}`")
        w(f"- 失败类别：`{getattr(report2.failure_class, 'value', None)}`")
        for component in report2.components:
            w(f"- `{component.name}` = {component.score}：{component.detail}")
        if report2.counterexample_or_certificate:
            w(f"- 证书：`{report2.counterexample_or_certificate}`")
        w()

    # The exported artefacts.
    w("### 导出产物")
    w()
    ir = ModelIR.from_dict(record.reference)
    if task == "LP":
        content = export_lp(ir, name=record.problem_id)
        w(f"**CPLEX `.lp` 格式**")
        w()
        block(content, "text")
    elif task == "ODE":
        content = export_ode_python(ir, name=f"rhs_{record.problem_id.replace('-', '_')}")
        w("**可运行的 Python 右端函数**")
        w()
        block(content, "python")
    else:
        content = export_pde_latex(ir, name=record.problem_id)
        w("**LaTeX 表述**")
        w()
        block(content, "latex")


def _defect(record: Any) -> Any:
    """A candidate with one specific, documented defect."""
    import copy

    out = copy.deepcopy(record.reference)
    if record.task_id == "LP":
        constraints = out.get("constraints") or []
        if constraints:
            constraints[0]["relation"] = (
                ">=" if constraints[0].get("relation") == "<=" else "<="
            )
            return out
    elif record.task_id == "ODE":
        equations = out.get("equations") or []
        if equations:
            rhs = equations[0].get("rhs") or {}
            if rhs.get("op") == "neg":
                equations[0]["rhs"] = {"op": "neg", "arg": rhs["arg"]}
                return out
            equations[0]["rhs"] = {"op": "neg", "arg": rhs}
            return out
    else:
        conditions = out.get("boundary_conditions") or []
        if conditions:
            conditions[0]["rhs"] = {"op": "rational", "num": 999, "den": 1}
            return out
    return None


def _error_cases(records: List[Any], runtime: VerificationRuntime) -> None:
    w("## F.3 验证器在典型错误上的行为")
    w()
    w("下表中的每一行都是一次真实的验证调用（不是构造出来的示意）。")
    w()
    w("| 案例 | 缺陷 | 判定 | 失败类别 | 关键信息 |")
    w("|---|---|---|---|---|")
    for task in ("LP", "ODE", "PDE"):
        record = next(r for r in records if r.task_id == task)
        defective = _defect(record)
        if defective is None:
            continue
        report = runtime.verify(
            _context(record), json.dumps(defective, ensure_ascii=False), "bad"
        )
        detail = ""
        for component in report.components:
            if component.score == 0.0:
                detail = component.detail
                break
        w(
            f"| `{record.problem_id}` | {_defect_label(task)} | "
            f"`{report.verdict.value}` | "
            f"`{getattr(report.failure_class, 'value', None)}` | {detail} |"
        )
    w()


def _defect_label(task: str) -> str:
    if task == "LP":
        return "把第一条约束的关系符由 `<=` 翻转为 `>=`"
    if task == "ODE":
        return "把方程右端整体取负"
    return "把第一条边界条件的右端改成 999"


def _audit_section() -> None:
    w("## F.4 验证器审计矩阵")
    w()
    w("审计在冻结的测试集上进行，案例分三类：正例（参考本身）、等价变体")
    w("（重命名、等价改写）、缺陷变体（各类具体错误）。判定结果与期望的")
    w("一致率即为审计指标。")
    w()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.build_audit",
            "--data",
            "data/dataset",
            "--split",
            "test",
            "--output",
            "runs/audit_test",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    text = result.stdout or ""
    lines = [line for line in text.splitlines() if line.strip()]
    keep = [
        line
        for line in lines
        if line.startswith("cases:")
        or line.startswith("  the ")
        or line.startswith("by defect type")
        or (line and line[0].isalpha() and " " in line and not line.startswith("Auditing"))
        or line.startswith("defect type")
        or line.startswith("-")
    ]
    block("\n".join(keep[:40]))
    w("审计矩阵的完整机器可读版本在 `runs/audit_test/audit_matrix.json`，")
    w("每一条记录包含：题目 id、模板 id、案例类别、缺陷类型、期望判定、")
    w("实际判定、失败类别、以及 `UNKNOWN` 的原因。")
    w()
    return None


if __name__ == "__main__":
    raise SystemExit(main())
