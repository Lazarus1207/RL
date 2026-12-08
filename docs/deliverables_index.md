# 交付物索引

本项目共六个交付物。这份索引说明每个交付物是什么、在哪里、当前完成度如何。

| 编号 | 交付物 | 文件 | 状态 |
|------|--------|------|------|
| **A** | 方法与形式化 | [`deliverable_A_method.md`](deliverable_A_method.md) | ✅ 完成 |
| **B** | 验证器栈 | [`deliverable_B_verifier.md`](deliverable_B_verifier.md) | ✅ 完成 |
| **C** | 实验结果 | [`deliverable_C_results.md`](deliverable_C_results.md) | ⏳ 等服务器数字 |
| **D** | 表格与图表 | [`deliverable_D_tables.md`](deliverable_D_tables.md) | ⏳ 等服务器数字 |
| **E** | 训练阶段 | [`deliverable_E_training.md`](deliverable_E_training.md) | ✅ 完成 |
| **F** | 演示案例 | [`deliverable_F_demonstration.md`](deliverable_F_demonstration.md) | ✅ 完成（自动生成） |

## 一句话说明每个交付物

**A（方法）** 主张是什么。ModelIR 的 schema、任务规范化、**哪些等价关系被允许**
（以及哪些不允许）、验证器的契约（返回什么、何时返回 `UNKNOWN`）、以及支撑
训练与验证的数学形式化。

**B（验证器）** 怎么判定。三个任务（LP / ODE / PDE）各自的判定逻辑、证据等级
（`EXACT_IN_SCOPE` 等）、失败分类（`SPECIFICATION` / `SYNTAX` / …），以及
**审计矩阵**：在三个划分共 2,700 个案例上，假接受率 / 假拒绝率 / 不可判定率
**全部为 0.000**。

**C（实验结果）** 做出来是什么结果。SFT 与 GRPO 各自的 pass@1、protocol
pass@1、reward，以及按 LP / ODE / PDE 分解的结果。等服务器跑完填入。

**D（表格与图表）** 表格化的呈现。把 C 的数字整理成 first draft 直接可用的表格
（主结果表、消融表、按任务分解表、训练曲线数据），以及配套的图。等服务器跑完填入。

**E（训练阶段）** 怎么训的。SFT 的数据构造与超参、Dr. GRPO 的损失函数推导与
实现细节、参考模型冻结检查、奖励整形、多卡分配，以及训练前的检查清单。

**F（演示案例）** 长什么样。三个端到端的真实案例（LP / ODE / PDE），每个都含
题面、参考 ModelIR、验证判定、导出产物，以及验证器在典型错误上的行为。

## 复现方式

F 是**自动生成**的（`scripts/build_deliverable_f.py`），文档里的每个模型和每个
判定都由当前代码实际运行产生：

```bash
python scripts/build_deliverable_f.py
```

审计矩阵（B §B.8.3）的三个划分：

```bash
python -m scripts.build_audit --data data/dataset --split train --output runs/audit_train
python -m scripts.build_audit --data data/dataset --split dev   --output runs/audit_dev
python -m scripts.build_audit --data data/dataset --split test  --output runs/audit_test
```

## 服务器操作

见 [`h100_training.md`](h100_training.md)。
