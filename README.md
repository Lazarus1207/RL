# NL2MP：自然语言到 LP / ODE / PDE 的可验证奖励建模框架

从自然语言题面生成**可被机器验证**的数学建模（线性规划、常微分方程、偏微分
方程），并用这个验证器作为 RL 的奖励信号。

```
题面 ──▶ LLM ──▶ ModelIR (JSON) ──▶ 验证器 ──▶ PASS / FAIL / UNKNOWN ──▶ 奖励 ──▶ GRPO
```

核心主张：**奖励必须是可验证的**。模型的输出不是被"打分"，而是被*检查*——
解析、规范化、与参考规格逐条比对，结论带证据等级与失败分类。整个奖励栈是纯
CPU 的确定性计算，因此同一份输入永远得到同一个结论。

## 三个任务

| 任务 | 输入 | 输出 | 验证方式 |
|------|------|------|----------|
| **LP** | 生产/混合/背包/运输等 | 目标函数 + 约束 + 定义域 | 与参考规格做等价类比对（线性代数 + 精确有理数） |
| **ODE** | 衰减/增长/振子/守恒等 | 方程组 + 初值 | 符号等价（sympy）+ 闭式解/数值轨迹 |
| **PDE** | 传热/泊松等 | 算子 + 区域 + 边界条件 | 结构与系数比对 + 数值残差 |

## 安装

```bash
pip install -e . --no-build-isolation

# 训练栈（GPU）
pip install -e ".[train,vllm]" --no-build-isolation

# 数值后端（LP 求解器、ODE/PDE 数值校验）
pip install -e ".[backends]" --no-build-isolation

# 开发
pip install -e ".[dev]" --no-build-isolation
```

## 快速开始（无需 GPU）

```bash
# 1. 生成数据集：每条参考规格都会送进验证器自检，不自洽就拒绝写盘
python -m scripts.build_data --output data/dataset --instances 200 --seed 13

# 2. 端到端冒烟测试：rollout -> 验证 -> 奖励 -> advantage
python -m scripts.smoke_pipeline --data data/dataset

# 3. 干跑 GRPO 主循环（确定性生成器，不做参数更新）
python -m scripts.train_grpo --data data/dataset --model runs/placeholder \
    --output runs/grpo_dry --max-steps 2 --dry-run --generator echo
```

## 完整训练（见 `docs/h100_training.md`）

```bash
# 阶段 1：SFT + 合并成 SFT-base
python -m scripts.train_sft --data data/dataset --split train \
    --base-model Qwen/Qwen2.5-7B-Instruct \
    --output runs/sft --merge-output runs/sft_base --seed 13

# 阶段 2：GRPO（从合并后的 SFT-base 出发，它同时是冻结的 KL 参考）
python -m scripts.train_grpo --data data/dataset --split train \
    --model runs/sft_base --output runs/grpo \
    --num-generations 4 --batch-size 6 --max-steps 600 \
    --quotas LP=2,ODE=2,PDE=2 --loss-type dr_grpo --generator vllm --seed 13

# 阶段 3：冻结测试集评测 + 导出
python -m scripts.evaluate --model runs/sft_base --data data/dataset --split test \
    --output runs/eval --run-name grpo-seed13 --num-samples 1 --temperature 0.0
python -m scripts.export --data data/dataset --split dev --output exports
```

一键跑完：`bash scripts/run_all.sh`（`DRY=1` 为无 GPU 干跑）。

## 设计要点

**检查点关系（§3.3）**——这是最容易踩坑的地方：

```
SFT adapter ──合并──▶ SFT-base ──加 RL adapter──▶ RL 策略
                         │
                         └──▶ 冻结的 KL 参考模型
```

GRPO **不能**把 RL adapter 挂在 SFT adapter 上；KL 参考必须是**合并后**的
SFT-base。参考冻结校验在**第一次更新之前**和**之后**各做一次——因为零 adapter
会掩盖配置错误。

**Dr. GRPO（§9.3）**——优势是 `r - mean(r)`，**不再除以组内标准差**；损失按
**有效 token 数**全局归一化，因此 micro-batch 的大小不影响累积梯度。
`--loss-type grpo` 保留原始 GRPO 作为预算对齐的消融。

**分组纪律（§8.3、§9.5）**——一组永远只属于一道题；出现未解决的 `UNKNOWN` 或
`ERROR` 时**整组隔离**而非丢弃单个候选；缺失的配额从**同一任务**补采；补不齐
则整个逻辑更新跳过并记录原因。

## 目录结构

```
src/nl2mp/
  ir/         ModelIR 的定义、序列化、校验
  data/       模板、数据生成、按模板+按任务的划分
  prompts/    提示词构造
  verify/     解析、规范化、任务验证器、UNKNOWN/ERROR 语义
  reward/     奖励函数与失败分类
  rollout/    采样器（HF / vLLM / 确定性 echo）
  models/     模型加载、SFT
  training/   GRPO 目标、调度、token 后端、策略与参考冻结
  evaluation/ 评测与宏平均
  artifacts/  产物登记、哈希、导出（LP .lp / ODE RHS / PDE 算子）
scripts/      入口脚本
tests/        单元测试
docs/         服务器训练文档
```

## 当前状态

已实现并通过测试（**163 项**）：数据生成与自检、验证器栈、奖励函数、Dr. GRPO 目标、
均衡多任务调度、token mask、参考冻结校验、产物导出、评测与宏平均。

**验证器审计**（`scripts/build_audit.py`）在三个划分共 2,700 个案例上：
假接受率 **0.000**、假拒绝率 **0.000**、不可判定率 **0.000**、一致率 **1.000**。

**已知限制**（first draft 边界）：ID/OOD 双划分尚未实现；消融实验（Dr. GRPO vs
GRPO）尚未跑到统计显著性；数据规模受模板数量限制。

## 交付物

| 编号 | 内容 | 文件 |
|------|------|------|
| A | 方法与形式化 | [`docs/deliverable_A_method.md`](docs/deliverable_A_method.md) |
| B | 验证器栈 | [`docs/deliverable_B_verifier.md`](docs/deliverable_B_verifier.md) |
| C | 实验结果 | [`docs/deliverable_C_results.md`](docs/deliverable_C_results.md) |
| D | 表格与图表 | [`docs/deliverable_D_tables.md`](docs/deliverable_D_tables.md) |
| E | 训练阶段 | [`docs/deliverable_E_training.md`](docs/deliverable_E_training.md) |
| F | 演示案例 | [`docs/deliverable_F_demonstration.md`](docs/deliverable_F_demonstration.md) |

索引见 [`docs/deliverables_index.md`](docs/deliverables_index.md)；
服务器操作手册见 [`docs/h100_training.md`](docs/h100_training.md)。

C、D 由 `scripts/build_deliverable_cd.py` 从服务器产出的
`runs/eval/*.json` 与 `runs/*/train_log.json` 自动生成，数字不会与实验脱节。
