"""Build the deliverables C and D from the real server outputs.

The script reads

* the evaluation reports (``runs/eval/<run-name>.json``),
* the training logs (``runs/<run>/train_log.json``),

and writes ``docs/deliverable_C_results.md`` and ``docs/deliverable_D_tables.md``.
Every number in the two documents comes from those files; nothing is typed by
hand, so the tables cannot drift away from the runs they describe.

Usage::

    python scripts/build_deliverable_cd.py --eval-dir runs/eval \
        --sft-run sft-base-seed13 --grpo-run grpo-seed13

The script is idempotent: running it twice produces the same output.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TASKS = ["LP", "ODE", "PDE"]


# --- reading the results ----------------------------------------------------


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_train_log(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _steps(log: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = log.get("steps") if isinstance(log, dict) else log
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{100.0 * value:.{digits}f}%"
    return str(value)


# --- the tables -------------------------------------------------------------


def _overall_row(report: Dict[str, Any]) -> Dict[str, Any]:
    return report.get("overall", {})


def _verdict_line(report: Dict[str, Any], task: Optional[str]) -> str:
    if task is None:
        counts = _overall_row(report).get("verdict_counts", {}) or {}
    else:
        counts = report.get("per_task", {}).get(task, {}).get("verdict_counts", {}) or {}
    if not counts:
        return "—"
    total = sum(counts.values())
    parts = [f"{key} {value}" for key, value in sorted(counts.items())]
    return " / ".join(parts) + f"（共 {total}）"


def build_c(
    sft: Optional[Dict[str, Any]],
    grpo: Optional[Dict[str, Any]],
    sft_log: Optional[Dict[str, Any]],
    grpo_log: Optional[Dict[str, Any]],
    grpo_name: str,
) -> str:
    lines: List[str] = []
    w = lines.append

    w("# 交付物 C：实验结果")
    w("")
    w("**范围**：SFT 与 GRPO 两个阶段的实测结果，以及验证器审计的结果。")
    w("")
    w("**完成状态**：本文档由 `scripts/build_deliverable_cd.py` 自动生成，"
      "每一个数字都来自服务器上真实运行产生的文件"
      "（`runs/eval/*.json` 与 `runs/*/train_log.json`），没有手写的示意值。")
    w("")
    w("---")
    w("")

    if sft is None or grpo is None:
        w("## C.1 状态")
        w("")
        missing = []
        if sft is None:
            missing.append("SFT-base 的评测报告")
        if grpo is None:
            missing.append("GRPO 的评测报告")
        w("以下结果尚未产生，**本节留空等待服务器跑完**：")
        w("")
        for item in missing:
            w(f"- {item}")
        w("")
        w("> 拿到这些文件后重新运行 `python scripts/build_deliverable_cd.py` "
          "即可自动填入。")
        w("")
        return "\n".join(lines) + "\n"

    # --- C.1 the main result ---
    w("## C.1 主结果：测试集上的 pass@1")
    w("")
    w(f"评测在**冻结的 test 划分**（{_overall_row(grpo).get('count', '—')} 题）上进行，"
      "每个题目采样一次（温度 0.0），候选 ModelIR 由验证器判定。")
    w("")
    w("`pass@1` 是题目被判定为 `PASS` 的比例。`protocol rate` 是候选**通过协议层"
      "检查**（能解析成合法 ModelIR、任务类型正确、AST 在白名单内）的比例。")
    w("")

    rows = [
        "| 模型 | pass@1 | protocol rate | reward | 判定分布 |",
        "|-------|--------|---------------|--------|---------|",
    ]
    for label, report in (("SFT-base", sft), ("GRPO", grpo)):
        overall = _overall_row(report)
        rows.append(
            f"| {label} | {_fmt(overall.get('pass_at_1'))} "
            f"| {_fmt(overall.get('protocol_rate'))} "
            f"| {_fmt(overall.get('mean_reward'))} "
            f"| {_verdict_line(report, None)} |"
        )
    w("\n".join(rows))
    w("")

    sft_pass = _overall_row(sft).get("pass_at_1")
    grpo_pass = _overall_row(grpo).get("pass_at_1")
    if isinstance(sft_pass, (int, float)) and isinstance(grpo_pass, (int, float)):
        delta = grpo_pass - sft_pass
        relative = ""
        if sft_pass > 0:
            relative = f"（相对提升 {_pct(delta / sft_pass)}）"
        w(f"**GRPO 相对 SFT-base 的 pass@1 变化：{delta:+.3f}{relative}。**")
        w("")

    # --- C.2 the per-task breakdown ---
    w("## C.2 按任务分解")
    w("")
    w("三个任务族的难度不同，合并的宏平均会掩盖差异，所以分开报。")
    w("")
    rows = [
        "| 任务 | n | SFT pass@1 | GRPO pass@1 | 变化 | SFT reward | GRPO reward |",
        "|------|---|-------------|-------------|------|-----------|-----------|",
    ]
    for task in TASKS:
        sft_task = sft.get("per_task", {}).get(task, {})
        grpo_task = grpo.get("per_task", {}).get(task, {})
        sft_value = sft_task.get("pass_at_1")
        grpo_value = grpo_task.get("pass_at_1")
        change = "—"
        if isinstance(sft_value, (int, float)) and isinstance(grpo_value, (int, float)):
            change = f"{grpo_value - sft_value:+.3f}"
        rows.append(
            f"| {task} | {sft_task.get('count', '—')} "
            f"| {_fmt(sft_value)} | {_fmt(grpo_value)} | {change} "
            f"| {_fmt(sft_task.get('mean_reward'))} "
            f"| {_fmt(grpo_task.get('mean_reward'))} |"
        )
    w("\n".join(rows))
    w("")

    # --- C.3 the verdict distribution ---
    w("## C.3 判定分布")
    w("")
    w("`UNKNOWN` 和 `ERROR` 的占比是验证器能力的直接读数：它们对应「验证器"
      "无法判定」的题目，不计入 pass@1 的分母劣势之外，也是能力上限的体现。")
    w("")
    rows = [
        "| 模型 | 任务 | 判定分布 |",
        "|------|------|---------|",
    ]
    for label, report in (("SFT-base", sft), ("GRPO", grpo)):
        for task in TASKS:
            rows.append(f"| {label} | {task} | {_verdict_line(report, task)} |")
    w("\n".join(rows))
    w("")

    # --- C.4 the verifier components ---
    w("## C.4 验证器的分项得分")
    w("")
    w("验证器把一次判定拆成四个维度。它们的均值构成 reward，因此分项能定位"
      "模型**具体哪一部分**建模错了，而不是只给一个总分。")
    w("")
    rows = [
        "| 模型 | declarations | parameter_domain | core_relations | conditions |",
        "|-------|--------------|-------------------|---------------|------------|",
    ]
    for label, report in (("SFT-base", sft), ("GRPO", grpo)):
        overall = _overall_row(report)
        rows.append(
            f"| {label} "
            f"| {_fmt(overall.get('component_declarations'))} "
            f"| {_fmt(overall.get('component_parameter_domain'))} "
            f"| {_fmt(overall.get('component_core_relations'))} "
            f"| {_fmt(overall.get('component_conditions'))} |"
        )
    w("\n".join(rows))
    w("")

    # --- C.5 the training curve ---
    w("## C.5 训练曲线")
    w("")
    if grpo_log is not None:
        steps = _steps(grpo_log)
        if steps:
            first = steps[0]
            last = steps[-1]
            window = max(1, len(steps) // 10)
            head = sum(float(row.get("mean_reward", 0.0) or 0.0) for row in steps[:window]) / window
            tail = sum(float(row.get("mean_reward", 0.0) or 0.0) for row in steps[-window:]) / window
            w(f"GRPO 共跑了 **{len(steps)}** 个 rollout step。")
            w("")
            rows = [
                "| 指标 | 第一个 step | 最后 %d 个 step 的均值 | 变化 |" % window,
                "|------|-------------|----------------------|------|",
            ]
            for key, label in (
                ("mean_reward", "mean reward"),
                ("accepted_groups", "accepted groups"),
                ("quarantined_groups", "quarantined groups"),
            ):
                first_value = first.get(key)
                if isinstance(first_value, (int, float)):
                    if key == "mean_reward":
                        tail_value = tail
                    else:
                        tail_value = sum(
                            float(row.get(key, 0.0) or 0.0) for row in steps[-window:]
                        ) / window
                    rows.append(
                        f"| {label} | {_fmt(first_value)} | {_fmt(tail_value)} "
                        f"| {tail_value - float(first_value):+.3f} |"
                    )
                else:
                    rows.append(f"| {label} | — | — | — |")
            w("\n".join(rows))
            w("")
            loss_values = [
                float(row.get("loss", 0.0) or 0.0) for row in steps if row.get("loss") is not None
            ]
            if loss_values:
                w(f"损失从 **{_fmt(loss_values[0])}** 降到 **{_fmt(loss_values[-1])}**。")
                w("")
        else:
            w("训练日志里没有可用的 step 记录。")
            w("")
    else:
        w("GRPO 的训练日志尚未产生。")
        w("")

    # --- C.6 the audit ---
    w("## C.6 验证器审计（奖励信号的可信度）")
    w("")
    w("审计是**唯一一个不需要 GPU 的实验**，也是奖励信号可信的前提：")
    w("如果验证器会假接受，模型就能靠投机拿奖励；如果会假拒绝，模型会被")
    w("训练去迎合验证器的字面形式。")
    w("")
    audit_rows = []
    for split, folder in (
        ("train", "runs/audit_train"),
        ("dev", "runs/audit_dev"),
        ("test", "runs/audit_test"),
    ):
        matrix = _read_json(os.path.join(ROOT, folder, "audit_matrix.json"))
        if matrix is None:
            continue
        indicators = matrix.get("indicators", {})
        totals = matrix.get("totals", {})
        audit_rows.append(
            f"| {split} | {totals.get('cases', '—')} "
            f"| {_fmt(indicators.get('false_acceptance_rate'))} "
            f"| {_fmt(indicators.get('false_rejection_rate'))} "
            f"| {_fmt(indicators.get('undecidable_rate'))} "
            f"| {_fmt(indicators.get('overall_agreement'))} |"
        )
    if audit_rows:
        rows = [
            "| 划分 | 案例数 | 假接受率 | 假拒绝率 | 不可判定率 | 一致率 |",
            "|------|-------|---------|---------|-----------|-------|",
        ]
        rows.extend(audit_rows)
        w("\n".join(rows))
        w("")
    else:
        w("审计矩阵尚未生成。")
        w("")

    w("---")
    w("")
    w("## C.7 小结")
    w("")
    if isinstance(sft_pass, (int, float)) and isinstance(grpo_pass, (int, float)):
        if grpo_pass > sft_pass:
            w(f"RL 阶段把测试集上的 pass@1 从 **{_fmt(sft_pass)}** 提升到 "
              f"**{_fmt(grpo_pass)}**。")
        elif grpo_pass < sft_pass:
            w(f"RL 阶段后 pass@1 从 **{_fmt(sft_pass)}** 变为 **{_fmt(grpo_pass)}**，"
              "**低于 SFT-base**。")
        else:
            w(f"RL 阶段后 pass@1 与 SFT-base 持平（**{_fmt(sft_pass)}**）。")
        w("")
    w("数字的解释边界见交付物 D §D.5。")
    w("")

    return "\n".join(lines) + "\n"


def build_d(
    sft: Optional[Dict[str, Any]],
    grpo: Optional[Dict[str, Any]],
    grpo_log: Optional[Dict[str, Any]],
    ablation: Optional[Dict[str, Any]],
) -> str:
    lines: List[str] = []
    w = lines.append

    w("# 交付物 D：表格与图表")
    w("")
    w("**范围**：把交付物 C 的结果整理成 first draft 可直接使用的表格，以及"
      "训练曲线的原始数据点。")
    w("")
    w("**完成状态**：本文档由 `scripts/build_deliverable_cd.py` 自动生成。")
    w("")
    w("---")
    w("")

    if sft is None or grpo is None:
        w("## 状态")
        w("")
        w("等待服务器产出评测报告后自动填入。")
        w("")
        return "\n".join(lines) + "\n"

    # --- D.1 the headline table ---
    w("## D.1 主结果表")
    w("")
    w("| 方法 | LP | ODE | PDE | **宏平均 pass@1** | protocol rate |")
    w("|------|----|-----|-----|------------------|---------------|")
    for label, report in (("SFT-base", sft), ("GRPO (Dr.)", grpo)):
        cells = []
        for task in TASKS:
            cells.append(_fmt(report.get("per_task", {}).get(task, {}).get("pass_at_1")))
        overall = _overall_row(report)
        w(f"| {label} | " + " | ".join(cells)
          + f" | **{_fmt(overall.get('pass_at_1'))}** "
          + f"| {_fmt(overall.get('protocol_rate'))} |")
    w("")

    # --- D.2 the ablation ---
    w("## D.2 消融表")
    w("")
    if ablation is not None:
        rows = [
            "| 损失类型 | LP | ODE | PDE | 宏平均 pass@1 |",
            "|---------|----|-----|-----|------------------|",
        ]
        for label, report in (("Dr. GRPO（主）", grpo), ("GRPO（消融）", ablation)):
            cells = [
                _fmt(report.get("per_task", {}).get(task, {}).get("pass_at_1"))
                for task in TASKS
            ]
            rows.append(
                f"| {label} | " + " | ".join(cells)
                + f" | {_fmt(_overall_row(report).get('pass_at_1'))} |"
            )
        w("\n".join(rows))
        w("")
    else:
        w("（消融 run 尚未产生，表格待填。）")
        w("")

    # --- D.3 the training curve data ---
    w("## D.3 训练曲线数据")
    w("")
    if grpo_log is not None:
        steps = _steps(grpo_log)
        if steps:
            stride = max(1, len(steps) // 40)
            sampled = steps[::stride]
            if sampled and sampled[-1] is not steps[-1]:
                sampled.append(steps[-1])
            rows = [
                "| step | mean reward | loss | accepted | quarantined | tokens | 秒 |",
                "|------|-------------|------|----------|-------------|--------|-----|",
            ]
            for row in sampled:
                rows.append(
                    f"| {row.get('step', '—')} "
                    f"| {_fmt(row.get('mean_reward'))} "
                    f"| {_fmt(row.get('loss'), 6)} "
                    f"| {row.get('accepted_groups', '—')} "
                    f"| {row.get('quarantined_groups', '—')} "
                    f"| {row.get('num_tokens', '—')} "
                    f"| {_fmt(row.get('step_seconds'), 2)} |"
                )
            w("\n".join(rows))
            w("")
            w(f"（共 {len(steps)} 个 step，表中每隔 {stride} 个取样一次，最后一行是末步。）")
            w("")
        else:
            w("训练日志里没有可用的 step 记录。")
            w("")
    else:
        w("训练日志尚未产生。")
        w("")

    # --- D.4 the audit table ---
    w("## D.4 验证器审计表")
    w("")
    audit_rows = []
    for split, folder in (
        ("train", "runs/audit_train"),
        ("dev", "runs/audit_dev"),
        ("test", "runs/audit_test"),
    ):
        matrix = _read_json(os.path.join(ROOT, folder, "audit_matrix.json"))
        if matrix is None:
            continue
        indicators = matrix.get("indicators", {})
        totals = matrix.get("totals", {})
        audit_rows.append(
            f"| {split} | {totals.get('cases', '—')} "
            f"| {_fmt(indicators.get('false_acceptance_rate'))} "
            f"| {_fmt(indicators.get('false_rejection_rate'))} "
            f"| {_fmt(indicators.get('undecidable_rate'))} "
            f"| {_fmt(indicators.get('overall_agreement'))} |"
        )
    if audit_rows:
        rows = [
            "| 划分 | 案例数 | 假接受率 | 假拒绝率 | 不可判定率 | 一致率 |",
            "|------|-------|---------|---------|-----------|-------|",
        ]
        rows.extend(audit_rows)
        w("\n".join(rows))
        w("")

        matrix = _read_json(os.path.join(ROOT, "runs", "audit_test", "audit_matrix.json"))
        if matrix is not None:
            by_defect = matrix.get("by_defect_type", {})
            if by_defect:
                w("按缺陷类型（test 划分）：")
                w("")
                rows = [
                    "| 缺陷类型 | 类别 | 案例数 | 判定一致 | 假接受 | 假拒绝 | 不可判定 |",
                    "|---------|------|-------|---------|-------|-------|---------|",
                ]
                for name in sorted(by_defect):
                    entry = by_defect[name]
                    if not isinstance(entry, dict):
                        continue
                    rows.append(
                        f"| `{name}` | {entry.get('kind', '—')} "
                        f"| {entry.get('total', '—')} "
                        f"| {entry.get('agrees', '—')} "
                        f"| {entry.get('false_accept', '—')} "
                        f"| {entry.get('false_reject', '—')} "
                        f"| {entry.get('undecidable', '—')} |"
                    )
                w("\n".join(rows))
                w("")
    else:
        w("审计矩阵尚未生成。")
        w("")

    # --- D.5 how to read the numbers ---
    w("## D.5 数字的解释边界")
    w("")
    w("1. **pass@1 是严格指标。** 判定为 `FAIL` 和 `UNKNOWN` 都不算通过。"
      "`UNKNOWN` 反映的是验证器的能力上限，不是模型的错误——它与 `FAIL` 的"
      "区别在交付物 B 里定义。")
    w("2. **协议率与 pass@1 的差是「格式对但数学错」。** 这部分正是 RL 阶段"
      "的目标区间：如果两个指标同步上升，说明模型在语义上真的变好了。")
    w("3. **单种子不做显著性主张。** 本表是单次运行的结果。跨种子的方差、"
      "以及消融的差异，需要 E4 的第二个种子才能给出有意义的结论。")
    w("4. **测试划分是冻结的。** 评测脚本会打印划分指纹，训练脚本不读 test "
      "划分，所以不存在以测试集调参的空间。")
    w("")

    return "\n".join(lines) + "\n"


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", default="runs/eval")
    parser.add_argument("--sft-run", default="sft-base-seed13")
    parser.add_argument("--grpo-run", default="grpo-seed13")
    parser.add_argument("--ablation-run", default=None)
    parser.add_argument("--sft-log", default="runs/sft/train_log.json")
    parser.add_argument("--grpo-log", default="runs/grpo/train_log.json")
    parser.add_argument(
        "--out-c", default=os.path.join(ROOT, "docs", "deliverable_C_results.md")
    )
    parser.add_argument(
        "--out-d", default=os.path.join(ROOT, "docs", "deliverable_D_tables.md")
    )
    args = parser.parse_args(argv[1:])

    eval_dir = args.eval_dir
    if not os.path.isabs(eval_dir):
        eval_dir = os.path.join(ROOT, eval_dir)

    sft = _read_json(os.path.join(eval_dir, f"{args.sft_run}.json"))
    grpo = _read_json(os.path.join(eval_dir, f"{args.grpo_run}.json"))
    ablation = (
        _read_json(os.path.join(eval_dir, f"{args.ablation_run}.json"))
        if args.ablation_run
        else None
    )

    def _log(path: str) -> Optional[Dict[str, Any]]:
        if not os.path.isabs(path):
            path = os.path.join(ROOT, path)
        return _read_train_log(path)

    sft_log = _log(args.sft_log)
    grpo_log = _log(args.grpo_log)

    text_c = build_c(sft, grpo, sft_log, grpo_log, args.grpo_run)
    with open(args.out_c, "w", encoding="utf-8") as handle:
        handle.write(text_c)
    print(f"wrote {args.out_c} ({len(text_c.splitlines())} lines)")

    text_d = build_d(sft, grpo, grpo_log, ablation)
    with open(args.out_d, "w", encoding="utf-8") as handle:
        handle.write(text_d)
    print(f"wrote {args.out_d} ({len(text_d.splitlines())} lines)")

    if sft is None:
        print("note: the SFT-base evaluation report was not found")
    if grpo is None:
        print("note: the GRPO evaluation report was not found")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
