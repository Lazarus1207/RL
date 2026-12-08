# LP、ODE、PDE 自然语言建模：研究与训练实施框架

**版本：** v1.0  
**制定日期：** 2026 年 12 月 6 日  
**资源假设：** 暂按单张 NVIDIA H100 80GB；GPU 数量尚未进一步确认。  
**时间假设：** 暂按 2026 年 12 月 31 日提交，12 月 28 日冻结主实验。  
**交付性质：** 研究设计、接口规范、实现任务、验收要求与伪代码；未实现训练代码，也未运行训练或硬件测试。所有超参数、数据规模和验收阈值均为建议起点，须经预实验确认。

## 0. 建议直接确定的方案

项目目标是训练**一个共享的大语言模型**，使其根据自然语言描述，生成 LP、ODE 或 PDE 的完整数学规格。评价对象包括变量含义、方程或约束、参数、定义域，以及适用的初始条件和边界条件。

建议采用：

> **Qwen2.5-7B-Instruct → 三任务混合监督微调（SFT）→ 基于任务专用验证器的均衡多任务 GRPO → 独立测试与错误分析。**

“多任务”描述任务组织方式，“GRPO”描述策略更新方式，两者可以同时采用。第一版用固定的 1:1:1 任务采样；不必先开发复杂的自适应任务调度算法。

| 决策 | 第一版选择 | 理由与限制 |
|---|---|---|
| 主模型 | `Qwen/Qwen2.5-7B-Instruct` | 接近用户的 7B 设想，官方模型卡强调指令遵循与 JSON 输出；实际参数为 7.61B。[R1] |
| 备选模型 | `Qwen/Qwen3-8B`，固定 non-thinking 模式 | 用小开发集比较后再决定；不能由通用数学成绩推定其建模能力更强。[R2] |
| 参数更新 | BF16 + LoRA | 先控制实现复杂度；QLoRA 留作显存实测不足时的备选。[R3] |
| 模型输出 | 带类型的数学中间表示 ModelIR，JSON 序列化 | 统一声明、表达式、条件和验证接口；LP 再由可信导出器生成 `.lp`。 |
| 任务范围 | 受限 LP、显式 ODE、简单几何上的线性 PDE | 三类都做，但各自先限定可实现、可审核的范围。 |
| 主训练器 | 任务均衡的联合 GRPO；采用 Dr. GRPO 风格的仅减组均值与固定长度归一化 | 这是明确的实现选择，不宣称是三类建模任务上的最优算法；原始 GRPO 作为选做对照。[R4–R6] |
| 奖励 | 完整规格验证为主，低权重的可审计分项为辅 | 格式正确、可运行和一次数值结果一致，均不能单独获得完整正确奖励。 |
| 最小研究闭环 | 起始模型、充分训练的 SFT、联合 RL，配合验证器审计与独立测试 | 若要主张“正迁移”，还必须完成单任务或去任务对照。 |
| 实施优先级 | 先协议与验证器，再数据与 SFT，最后 RL | 错误奖励会把训练推向错误目标；GPU 不是唯一瓶颈。 |

### 0.1 月底应交付什么

最低完整交付包含：三个任务的规格说明、版本化数据清单、三个可审计验证器、SFT 与 RL 检查点、独立测试结果、错误案例分析和一次从题目到 ModelIR 的演示。训练收益可能为正，也可能有限；严谨报告结果及原因同样构成完整的课程研究。

本项目的主要输出是**数学模型**。数值求解后端承担辅助检查与演示功能。PINN 训练、通用 PDE 求解器生成、从轨迹发现未知方程，以及 PDE 约束优化，不属于本月首版目标。

---

## 1. 任务定义、正确性的含义与范围

### 1.1 统一学习问题

设任务类型为 \(\tau\in\{\mathrm{LP},\mathrm{ODE},\mathrm{PDE}\}\)，自然语言描述为 \(q\)，模型输出为 \(\widehat M\)：

\[
\widehat M\sim\pi_\theta(\cdot\mid q,\tau,\text{output protocol}).
\]

训练与评测阶段使用经过审核的参考规格 \(M^\star\)。验证器检查 \(\widehat M\) 是否在**声明的变量含义、参数域、输出语法和允许变换范围内**忠实表达参考规格。

这里有三层不同的判断：

1. **协议有效性：**输出能否解析，符号和类型是否合法。
2. **参考规格一致性：**候选模型是否完整表达了可信参考中的数学关系。
3. **题意与现实的正确性：**参考规格是否正确解释了自然语言及物理、经济假设。

自动验证主要覆盖前两层；第三层仍依赖题目与标注的人工审核。参考模型错误时，候选与参考一致也不能证明题意正确。

### 1.2 第一版支持的范围

| 类别 | 必做范围 | 主要输出 | 本月扩展项 |
|---|---|---|---|
| LP | 连续变量；线性目标与约束；有理数或明确十进制参数；约 2–10 个原始变量、2–20 条约束 | 变量域、目标方向与函数、约束、参数；必要时允许受控松弛变量 | 更大规模；已注册的变量拆分；更多冗余约束 |
| ODE | 1–3 维一阶显式系统；多项式右端，优先次数不超过 2；完整初值与时间区间 | 状态量、参数、\(\dot y=f(t,y)\)、初值、定义域 | 二阶机械系统到一阶系统的已知变换；受限外部输入 |
| PDE | 一维空间加时间的热/扩散方程；二维矩形上的 Poisson 方程；常系数；有限白名单源项；明确 IC/BC | 场及依赖变量、微分算子、参数、空间/时间域、全部 IC/BC | 线性反应扩散、简单 Robin 条件、一维波动方程 |

**分类提醒：**一维稳态 Poisson 方程只有一个独立变量，数学上是 ODE 边值问题。若用于训练，应归入 ODE 扩展；不能用它代替真正的 PDE 任务。首版热方程有 \(x,t\) 两个自变量，二维 Poisson 有 \(x,y\) 两个自变量。

首版不覆盖一般 MILP、任意非线性规划、DAE、随机/延迟/分数阶微分方程、任意几何 PDE、Navier–Stokes、自由边界、一般弱解及通用良定性判定。若后续扩展，必须同时扩展协议、数据和验证器。

### 1.3 题型应怎样设计

LP 可选择连续生产分配、资源配置、运输流量、配料。题目应明确变量允许连续取值，避免把天然整数决策默认为 LP。

ODE 可选择指数衰减、带流入流出的储量变化、逻辑增长、简单双状态转移。题目必须提供足够的机制、参数和初值。

PDE 首先采用：

\[
u_t=\kappa u_{xx}+f(x,t),\quad
0<x<L,\quad 0<t\le T,\quad \kappa>0,
\]

以及

\[
-\kappa(u_{xx}+u_{yy})=f(x,y),\quad
(x,y)\in(0,L_x)\times(0,L_y),\quad \kappa>0.
\]

热方程必须包含初值和模板所需的边界条件；二维 Poisson 必须包含区域边界上的规定条件，其后端规格可参考 DOLFINx 官方示例。[R13] 第一版 Poisson 采用 Dirichlet 条件，避开纯 Neumann 情形的兼容性与非唯一性问题。热方程可支持 Dirichlet、齐次 Neumann 及经过审核的混合配置。以上是本项目特定模板的要求，不是一般 PDE 的条件数量法则。

### 1.4 三个贯穿实现的示例

**LP 示例。**两种产品的产量可连续取值，单位利润分别为 3、5；两类资源约束分别为 \(x_1+2x_2\le10\)、\(2x_1+x_2\le12\)，产量非负。目标输出应包含最大化 \(3x_1+5x_2\) 及所有约束和变量界；只输出最优产量不完成建模任务。

**ODE 示例。**某物质在任意时刻的质量减少速率，等于该时刻质量乘以 \(0.2\,\mathrm{h}^{-1}\)，初始质量 10 克，描述未来 5 小时变化。目标为
\[
M'(t)=-0.2M(t),\quad M(0)=10,\quad t\in[0,5].
\]
状态质量、时间、速率单位和初值均属于模型。

**PDE 示例。**长 1 米的均匀细杆沿长度方向扩散温度偏差，扩散系数 \(0.1\,\mathrm{m^2/s}\)，无内源，两端温度偏差保持零，初始分布为 \(10\,\mathrm K\sin(\pi x/L)\)，观察 2 秒。输出需要包括热方程、\(L=1\)、时间域、初值与两端条件。不能只写 \(u_t=0.1u_{xx}\)。

---

## 2. 研究问题与已有工作的关系

### 2.1 建议的研究问题

- **RQ1：RL 的增量价值。**在相同初始化、输出协议与训练题目范围下，验证奖励驱动的 RL 能否在充分训练的 SFT 基础上，提高完整建模的验证通过率？
- **RQ2：奖励的可靠性。**强语义验证奖励与较弱的可运行/数值一致奖励相比，是否减少漏约束、漏初边值条件、错变量含义等错误？
- **RQ3：联合训练的迁移与干扰。**在明确匹配的训练预算下，一个共享模型相对于三个单任务训练模型，各任务表现如何变化？
- **RQ4：泛化。**提升是否保留到未见组合、措辞变化、单位变化和独立人工题目？

月底首先完成 RQ1；优先增加 RQ2。RQ3 必须有对应对照，不能由“一个模型能做三个任务”直接推出。

### 2.2 不能当作新贡献的内容

| 已有工作 | 已覆盖内容 | 对本项目的含义 |
|---|---|---|
| NL4Opt | 自然语言 LP 建模与中间逻辑表示 | 使用结构化表示具有已有基础。[R7] |
| Mamo | 自然语言到 ODE、LP、MILP；用求解结果评价 | 跨 ODE 与优化建模已有直接近邻；需要区分数值答案一致与完整规格一致。[R8] |
| SIRL | 基于求解器反馈和 LP 实例检查的优化建模 RL | “LP + 求解器 + RL”已有工作。[R9] |
| Lang-PINN / Task2PDE | 自然语言到 PDE，再接 PINN 工作流 | 自然语言 PDE 建模本身已有研究。[R10] |
| RLVP | 多 PDE 求解器代码的可验证奖励强化学习 | 与本项目终点不同，但不能忽略基于物理反馈的多 PDE 训练近邻。[R11] |

适合课程项目的定位是：

> 构建一个统一的自然语言数学建模训练框架，为 LP、ODE、PDE 提供范围明确、能够区分错误与未知的验证器，并研究奖励设计及联合训练对完整规格正确性与泛化的影响。

这里提出的是待检验假设，尚不能称为已经发现的新算法、普遍正迁移规律或通用数学等价判定方法。

---

## 3. 模型、训练方式与 H100 资源选择

### 3.1 默认主模型与一次性选择协议

默认选择 **Qwen2.5-7B-Instruct**。官方模型卡给出 7.61B 参数、Apache-2.0 许可，并强调结构化 JSON 输出能力。这些事实使它成为合理起点，但不构成本项目性能保证。[R1]

备选为 **Qwen3-8B**，首轮固定 `enable_thinking=False`。其官方模型卡支持这种模式切换；本项目通过固定模式控制生成长度与输出协议这一实验变量。[R2]

在正式训练前，只做一次小模型选择实验：

1. 准备每任务 50 道开发题，兼有简单与中等难度。
2. 比较两个模型的协议通过率、参考规格验证通过率、输出长度与耗时。
3. 使用相同题目、输出预算和可比较的解码设置。
4. 按预先确定的综合准则选择一个主模型，然后冻结模型 revision、tokenizer、chat template 与输出模式。
5. 正式测试集不参与选模型；月底前不再平行训练多个基座。

Math 或 Coder 专门化模型可作后续对照。首版任务的输出是数学 IR，不能仅因最终会调用求解器就认定 Coder 模型最合适。

### 3.2 为什么先 SFT 再 RL

SFT 负责使模型掌握共同协议、符号声明、三类任务的基本结构及常见建模关系。RL 随后利用候选之间可区分的正确性反馈调整策略。

如果 SFT 后 PDE 输出几乎全错，GRPO 很可能在一组候选中得不到有用的正确/错误差异。此时应先改善监督样本或缩小 PDE 子任务，不能把增加采样数当成必然有效的解决办法。

### 3.3 LoRA 与冻结参考模型

建议采用如下检查点关系：

1. 在 Instruct 模型上进行 SFT LoRA。
2. 将 SFT adapter 合并为不可变的 **SFT-base**，保存原始 SFT adapter 与合并版本的对应关系。
3. 验证合并前后在固定样本上的 token log-prob 和输出一致性，允许已声明的浮点容差。
4. 在 SFT-base 上附加一个新的 RL LoRA adapter。
5. RL 的当前策略为 SFT-base + RL adapter；KL 参考为冻结 SFT-base。

这样，禁用 **RL adapter** 才能回到 SFT 参考。若直接在未合并的预训练 base 上禁用全部 adapter，得到的是预训练模型，不能称为 SFT reference。

LoRA 的冻结、合并、切换方式应依照所固定 PEFT 版本实现，并用验收检查确认。[R3]

参考前向的 adapter 切换需要使用能在异常退出时恢复状态的上下文管理；若并发生成与评分共享对象，需要隔离或加锁。对只读 SFT-base 保留 hash，并在 RL adapter 已有非零更新后再次检查参考前向，避免初始零 adapter 掩盖配置错误。

### 3.4 起步参数：先作为工程假设

| 参数 | 建议起点 | 调整依据 |
|---|---:|---|
| 精度 | BF16 | 实测数值稳定性与后端支持 |
| LoRA rank / alpha | 32 / 64 | 后续有预算再比较 rank 16；不同时大规模搜索 |
| LoRA 目标层 | Attention 与 MLP 的线性投影层 | 记录实际模块名、参数量；不训练整个基座 |
| SFT 学习率 | \(10^{-4}\) | 小开发集检查损失与验证通过率 |
| SFT 轮数 | 1–3，选开发集最佳 | 避免人为欠训练的 SFT 基线 |
| RL 学习率 | \(5\times10^{-6}\) | 试跑可在 \(10^{-6}\) 到 \(10^{-5}\) 范围内小规模调整 |
| 每步独立问题数 \(B\) | 6，三任务各 2 | 逻辑 rollout batch |
| 每题候选数 \(G\) | 4 | 每步共 24 个 completion，可分批生成 |
| 训练 microbatch | 1 起步，实测后可为 2 | 通过梯度累积实现逻辑 batch |
| 每批 rollout 的更新次数 | 1 | 先降低行为策略陈旧问题 |
| 总上下文上限 | 4096 tokens | 含模板、题干和输出 |
| completion 上限 \(C\) | 2048 tokens | 根据金标准长度分布调整；所有任务先共用上限 |
| rollout 温度 | 0.8 | 起步关闭额外 top-k/top-p 截断：top-p=1，top-k 禁用；明确实际概率定义 |
| clip 系数 | 0.2 | 固定并记录 |
| KL 系数 \(\beta\) | 0.02 | 属于拟议正则强度；有预算再做 \(\beta=0\) 对照 |
| 正式 RL 步数 | 先以 300–600 步规划 | 由端到端吞吐和可用 GPU 时间确定 |

这些数值没有被当前项目实测验证。不同库版本对 `batch_size`、`num_generations` 和梯度累积的定义不同；上表定义的是逻辑量，不应直接逐项机械复制为某个 API 配置。

题干加模板必须为输出留下足够空间。**不得静默截去原题中的参数、约束或初边值条件。**超过协议预算的样本需要显式标记、控制题目规模或单列长题实验。

### 3.5 单张 H100 的部署原则

7.61B 参数的 BF16 权重本身约为 \(7.61\times10^9\times2=15.22\) GB，属于十进制权重体积估算；训练峰值还包括激活、LoRA 优化器、KV cache、logits、推理副本及运行时空间。

第一版可先采用同一进程串行生成与训练，配合 activation checkpointing。若吞吐不足，再使用经过版本兼容性检查的 vLLM colocate 路径。不能默认在一张 GPU 上随意启动彼此独立、各自按满卡配置的推理服务和训练进程。[R6]

先运行包含最长合法样本、全部验证流程和一次 backward 的端到端试跑，记录峰值显存。建议预留约 10% 的运行余量；这是工程门槛，不是硬件保证。

---

## 4. 总体架构与模块之间的数据流

### 4.1 主训练回路

```mermaid
flowchart TD
    A["自然语言题目与可信任务标签"] --> B["共享 LLM 策略"]
    B --> C["安全解析与 ModelIR"]
    C --> D["公共类型检查与规范化"]
    D --> E{"可信任务路由"}
    E --> F["LP 验证器"]
    E --> G["ODE 验证器"]
    E --> H["PDE 验证器"]
    R["私有参考规格"] --> F
    R --> G
    R --> H
    F --> I["验证报告"]
    G --> I
    H --> I
    I --> J["奖励汇总与同题分组"]
    J --> K["GRPO 参数更新"]
    K --> B
    C --> L["可信导出器与辅助数值检查"]
```

图中的参考规格只进入验证侧。模型的输入不含金标准、参考答案、隐藏数值探针或内部模板编号。

### 4.2 推理与训练的区别

训练和基准评测有参考模型，可进行参考规格验证。对用户新提出、没有参考模型的开放题目，只能执行协议、类型、单位、已知结构规则等检查，并输出模型与检查范围；不能自动声称已经证明它符合题意。

第一版采用单轮生成：输入自然语言，输出最终 ModelIR。工具调用、多轮自我修复、候选投票等可以单独评价，但不与单次建模准确率混合。

### 4.3 核心数据对象及可见性

| 对象 | 必需字段 | 谁可以读取 |
|---|---|---|
| `ProblemPublic` | `problem_id`、可信 `task_id`、题目文本、明确假设、输出协议版本 | PromptBuilder、策略与 rollout |
| `ProblemPrivate` | 原始及同版本规范化金标准 IR、要求清单、允许变换、单位标签、探针、来源/许可/版本、划分标签 | 数据审计、验证器、评价器 |
| `ModelIR` | 任务、符号、参数、域、目标/约束/方程、IC/BC、变量含义绑定 | 公共检查器、任务验证器、导出器 |
| `CanonicalIR` | 对齐后的符号、规范表达式、规范条件、应用过的变换与前提 | 验证器；不覆盖原始候选 |
| `RolloutRecord` | 问题/候选/组 ID、token IDs、停止原因、策略版本、采样参数、old log-prob | GroupAssembler、训练器、日志 |
| `VerificationReport` | 状态、证据等级、分项、错误码、未知原因、耗时、版本、反例/证书 | RewardAdapter、评价器 |
| `RewardRecord` | 原始报告引用、有限标量奖励或 unavailable、有效性、奖励版本 | GroupAssembler、训练器 |
| `RunManifest` | 所有版本、种子、数据 hash、配置、预算、检查点选择规则 | 实验记录与复现 |

`problem_id` 用于追踪，不作为语义提示。模型输入应避免包含能编码答案的文件名、模板 ID 或参考模型 hash。

---

## 5. ModelIR：共同协议和任务专用字段

### 5.1 设计原则

外层用 JSON；数学表达式用白名单 AST。JSON 负责序列化，AST 负责表达运算关系，类型系统负责符号角色与依赖关系。共享的是协议和训练接口，三类数学结构仍分别定义。

建议顶层字段：

```text
ModelIR
  schema_version
  task_type                  LP | ODE | PDE
  status                     complete | needs_clarification
  symbols[]                  id, role, coordinate_kind, depends_on, unit, meaning
  parameters[]               id, value, unit, assumptions
  domains[]                  variable, lower, upper, endpoint rules
  geometry                   PDE：interval | rectangle, spatial_coordinates
  objective                  LP 专用：sense, expression
  constraints[]              LP 专用：lhs, relation, rhs
  equations[]                ODE/PDE：lhs, rhs
  initial_conditions[]       at, lhs, rhs
  boundary_conditions[]      boundary_id, operator, rhs
  source_bindings[]          变量/条件与原文实体的可核对对应
  missing_information[]      仅澄清任务使用
```

第一版主训练只使用信息充分的 `complete` 样本。`needs_clarification` 是单独的压力测试或后续扩展，不允许模型通过随意弃答获得完整建模奖励。

### 5.2 表达式语法

```text
Expr :=
    Rational(numerator, denominator)
  | NamedConstant(name)              例如 pi
  | Quantity(Rational, unit)         有量纲的内联常数
  | Symbol(id)
  | Field(id)                        依赖关系在 symbols 中声明
  | Add(Expr[])
  | Mul(Expr[])
  | Neg(Expr)
  | Pow(Expr, permitted_integer)
  | Derivative(field_id, multi_index)
  | Function(whitelisted_name, Expr)  首版仅按任务需要开放 sin/cos/exp
```

有限十进制从文本精确转换为有理数，例如 `0.2 → 1/5`；不要先转二进制浮点再猜测分数。未知符号、不允许的函数、超深表达式、超大整数和任意代码均属于协议错误。

第一版 ODE 右端优先采用多项式，PDE 源项和条件采用有限白名单表达式。函数开放范围必须由任务注册表给出，不能让候选自行扩大。

SymPy 的 `parse_expr` 官方文档明确说明其内部使用 `eval`。实现时应从已通过检查的 AST，用可信构造函数建立符号对象，不直接执行模型生成的字符串。[R14]

### 5.3 一个简化的 ODE 输出示例

下面展示接口形状，字段名应在实现前冻结；它不是训练程序。

```json
{
  "schema_version": "mir-v1",
  "task_type": "ODE",
  "status": "complete",
  "symbols": [
    {"id": "t", "role": "independent", "coordinate_kind": "time", "unit": "hour", "meaning": "elapsed time"},
    {"id": "M", "role": "state", "depends_on": ["t"], "unit": "gram", "meaning": "remaining mass"}
  ],
  "parameters": [
    {"id": "k", "value": {"num": 1, "den": 5}, "unit": "1/hour"},
    {"id": "M0", "value": {"num": 10, "den": 1}, "unit": "gram"}
  ],
  "domains": [
    {"variable": "t", "lower": {"num": 0, "den": 1}, "upper": {"num": 5, "den": 1}}
  ],
  "equations": [
    {
      "lhs": {"op": "derivative", "field": "M", "orders": {"t": 1}},
      "rhs": {
        "op": "neg",
        "arg": {"op": "mul", "args": [{"op": "symbol", "id": "k"}, {"op": "field", "id": "M"}]}
      }
    }
  ],
  "initial_conditions": [
    {
      "at": {"t": {"num": 0, "den": 1}},
      "lhs": {"op": "field", "id": "M"},
      "rhs": {"op": "symbol", "id": "M0"}
    }
  ],
  "boundary_conditions": [],
  "source_bindings": [
    {"symbol_id": "M", "entity": "题目中的物质", "quantity": "质量"}
  ]
}
```

语法契约应明确允许省略哪些不适用字段；例如 ODE 无 LP 目标。统一 schema 不应强迫 ODE/PDE 输出虚构的优化目标。

**单位与符号规则。**符号表是 `symbols` 与 `parameters` 的无冲突并集，所以 `Symbol(k)` 和 `Symbol(M0)` 都有定义。普通表达式中的 Rational 默认无量纲；有量纲常数通过带单位参数或 Quantity 节点表达。`parameters[].value` 继承该参数的单位；`domains` 端点和初值条件 `at` 中的数值继承相应坐标变量的单位。字面量零可以在目标量纲已确定的位置进行零值类型化，此规则不适用于非零常数。

参数可命名，也可通过有量纲内联常数表达。验证器在核对题意来源、值和单位后做精确代入；不能仅因候选少了一个参数名称就判错。非零有量纲系数不能被无单位字面量静默替代。

**边界标识规则。**首版 PDE 使用固定枚举 `x_lower/x_upper`，二维矩形再增加 `y_lower/y_upper`；变量改名后由已对齐的物理坐标角色确定对应枚举。可信几何编译器依据 `geometry` 与 `domains` 唯一生成边界位置和外法向，候选不能重新定义标签。条件在对应边界的全部剩余坐标及规定时间区间上成立。`operator` 是作用于指定场的受限表达式，边界位置、值和作用范围均参与验证。

### 5.4 变量对齐与单位

允许变量改名，但候选必须声明变量代表的实体和量。第一版采用经过审核的有限角色映射规则对齐候选与参考；不能仅凭变量名相同就认定含义相同。映射存在歧义时返回 UNKNOWN。

`source_bindings` 只提供可检查线索，不作为候选自证。即使模型自报对应关系正确，实际方程仍需按对齐后的变量检查。

单位检查包括加减量纲、导数量纲及条件值的单位；题目没有提供或无法可靠推断的单位应标为不适用或未知，不臆造“单位检查通过”。对于温度等涉及平移的单位转换，应单独实现，首版可统一使用已声明的标准单位。

### 5.5 导出接口

- LP：`CanonicalIR → LP backend object / .lp`。
- ODE：`CanonicalIR → trusted RHS evaluator + initial data`。
- PDE：`CanonicalIR → operator/IC/BC object`；可选连接小规模固定数值后端。
- 共同：`ModelIR → LaTeX / 可读数学摘要`。

导出器由可信代码实现，不让模型自由生成待执行 Python。导出后还需进行语义保真检查，不能将“导出成功”当作建模正确。

## 6. 数据工程与防泄漏设计

### 6.1 数据来源的使用方式

| 来源 | 建议用途 | 必须做的处理 |
|---|---|---|
| NL4Opt | LP 监督数据和公开基准 | 适配其逻辑表示；核对变量界与默认条件；若原任务提供实体标签，不可悄悄将这些标签加入“仅自然语言输入”的实验。[R7] |
| Mamo | LP/ODE 外部评估，必要时选择适配样本 | 原始条目主要含 Question、Answer、Category、Type 等字段，不能假定已有完整 ModelIR 金标准；需要补标注。[R8] |
| Task2PDE | PDE 建模近邻与候选外部数据 | 论文报告 1,600 个描述—方程对，但本方案未确认可用下载入口，不把取得该数据作为项目关键依赖。[R10] |
| PDEBench | 方程规格与数值后端参考 | 它是 PDE 仿真基准，不是现成的自然语言到 PDE 监督集；轨迹数量不能计作自然语言题目数量。[R17] |
| 自建受控题库 | 三任务主训练与主测试 | 从可信数学规格生成描述，再独立审核；保留生成来源、语义根题、结构模板与改写关系。 |

Mamo 已提供 Complex LP 的 `v1.0.1` 勘误；版本分数不应与原版本混算。首版筛掉 MILP、模糊题和不在支持范围的微分方程，逐条记录排除原因。[R8]

所有导入数据均记录来源 URL、具体 revision、许可证及改写关系；代码仓库的许可证不能自动代表所有数据文件的许可证。

### 6.2 建设流程

采用：

\[
\text{审核过的数学模板}
\rightarrow \text{合法参数实例}
\rightarrow \text{自然语言描述}
\rightarrow \text{独立复核}
\rightarrow \text{划分与扩增}.
\]

参考模型由可信模板实例化，LLM 可帮助改写题面。随后核对题面是否遗漏条件、增加假设或改变物理/经济含义。不能让同一个生成模型的自评分直接代替审核。

语义根题应记录 `root_problem_id`；去掉变量名称和参数值后的结构记录 `structural_template_id`；物理或运筹机制记录 `family_id`；每次改写记录 `parent_id`。

题面难度可分为：

- 直接关系描述：关系清楚但未直接给出公式。
- 多要素整合：需要同时提取变量、参数、多个关系及条件。
- 组合与干扰：包含冗余叙述、单位换算或训练中未同时出现的要素组合。

“把公式逐字翻成中文”可以用于联调，但不能独占正式训练和测试。

### 6.3 建议规模

| 数据部分 | 每任务建议规模 | 三任务总量 | 说明 |
|---|---:|---:|---|
| 验证器审计集 | 30–50 个根例，每例配等价与错误变体 | 90–150 个根例及其变体 | 与正式测试题分离，针对验证器真实失效风险 |
| SFT 主训练 | 约 1,000 个语义实例 | 约 3,000 | 模板自动构造加人工抽审；不是要求手工撰写 3,000 题 |
| RL 题池 | 使用同一训练池或其 500–1,000 题子集 | 约 1,500–3,000 | 可以与 SFT 训练题重合；不接触开发/测试题 |
| 开发集 | 约 100 个根题 | 约 300 | 选模型、超参数与检查点 |
| 主测试集 | 约 200 个根题 | 约 600 | 每任务约 100 个熟悉结构的新实例 + 100 个未见组合/模板 |
| 独立语言/外部测试 | 30–50 个根题，视可获得数据而定 | 约 90–150 | PDE 可由独立人工命题补充，不能冒充公开基准 |

这是规模规划，不是获得某个准确率的必要或充分条件。若审核工作超出时间，先降到每任务 300–500 个高质量训练实例，仍保留三类任务、独立测试与验证器审计。

报告时分别列出：语义实例数、结构模板数、改写文本数。不能把同一道题的 20 个改写当作 20 个独立语义问题。

### 6.4 两种分割必须明确区分

**熟悉结构测试（ID）。**允许训练与测试使用同一种结构模板，但参数实例、语义根题和所有改写族不同。它回答在熟悉结构上的新参数与新措辞问题。

**结构外推测试（OOD）。**先划分结构模板或机制组合，再生成各自的参数和改写；被保留模板的全部实例只进入相应开发/测试分区。它回答未见组合或结构上的泛化问题。

同一根题的改写、变量改名、约束重排和单位改写必须属于同一分区。用于 OOD 的模板指纹应去掉名称与数值，辅以人工近重复检查。不能一方面宣称模板完全隔离，另一方面又把相同模板换数字后的样本放入训练集。

公开题可能已经被基座预训练接触。可以控制本项目训练泄漏，但不能保证公开基准对基座完全未见。

### 6.5 数据入库条件

每条数据必须满足：

1. 题目在声明假设下信息充分，且属于支持范围。
2. 金标准可以通过协议、类型和任务验证器的自检。
3. 题面与金标准经过独立于生成步骤的检查。
4. 语义根题、模板、来源和分区信息齐全。
5. 正例的“错误变体”确实破坏题意；等价变体的成立前提明确。
6. 最终测试清单在正式 RL 前冻结；发生勘误时版本化，并对所有模型统一重评。

不要在主测试中途删去模型做不出的题。预先排除的范围外或歧义题需要公布数量和规则。

---

## 7. 验证系统：共同检查与三个专用验证器

### 7.1 统一的状态语义

| 状态 | 含义 | 训练处理 | 评测处理 |
|---|---|---|---|
| PASS | 在声明范围内得到参考规格一致的证据 | 可获得完整奖励 | 计入验证通过 |
| FAIL | 有明确的协议错误、要素错误或经检查的反例 | 给可审计的低分/零分 | 计为未通过，并记录错误类型 |
| UNKNOWN | 合法候选超出当前等价判定能力，或证据不足 | 第一版整组暂缓更新；记录并复核 | 保留在总分母，单报未知率 |
| ERROR | 验证程序或基础设施失败 | 有界重试；不能赋成数学错误奖励 | 修复后对同一输出重评；未解决则单报 |

额外记录 `evidence_level`，至少区分：

- `EXACT_IN_SCOPE`：白名单规范化或有限代数规则下的精确证据。
- `CERTIFIED_CONTAINMENT`：例如经过独立精确检查的 LP 包含证书。
- `NUMERICAL_SUPPORT`：有限数值探针提供支持，尚不构成精确等价证据。
- `NONE`：没有相应证据。

主指标的 PASS 只接受预先规定的精确/证书证据。数值接近不能静默提升为 PASS。

对于输出协议明确禁止的运算符或超限 AST，返回 `FAIL/OUT_OF_SPEC`；含义是“不满足本实验输出契约”，不能在论文中写成已证明这个数学模型在一般意义上错误。

### 7.2 共同检查顺序

1. 限制文本长度，解析 JSON，拒绝重复关键键及不合法数值。
2. 按版本化 schema 检查字段与任务类型。
3. 构建白名单 AST，检查节点数、深度、符号声明、形状和导数合法性。
4. 根据原题实体含义对齐变量。
5. 检查参数、域、单位及必需要素。
6. 使用带前提的规范化规则，保留改写轨迹。
7. 调用可信 `task_id` 对应的验证器。
8. 必要时调用有成本上限的辅助数值检查。
9. 返回完整报告，不只返回一个浮点分数。

完整 PASS 需要检查候选中的**全部**逻辑子句。对额外方程、约束、假设或初边值条件，必须证明其冗余，或按协议明确处理；不能只检查参考要求是否出现而忽略候选新增的限制。LP 的合法冗余约束可交给包含验证，其余任务首版只接受已登记的冗余形式。

参考模型入库时用同一版本规则预生成 `reference_canonical_ir`，并保留原始 IR 和改写轨迹。比较器接收两侧 CanonicalIR；升级规范化器后必须重建参考缓存。

路由依据是数据清单里的可信任务标签。候选自报的 `task_type` 必须与之相符，不能让模型把 PDE 改报成 LP 以取得较容易的奖励。

### 7.3 LP 验证器

**需要检查：**

- 变量语义、连续性、上下界；
- 参数数值、目标方向及目标函数；
- 全部约束中的系数、右端与关系；
- 已声明允许的重命名、约束重排、正比例缩放、重复/冗余约束；
- 受控松弛变量消元；
- 必要时的双向可行域包含与目标保持。

**第一层：规范化匹配。**将有理数约束移到统一形式；`>=` 可乘 \(-1\) 转为 `<=`，但之后对不等式只能进行正比例缩放。不能为了让首个系数为正而擅自乘负数且保持方向。等式可选择固定符号约定。

变量上下界应显式进入规范表示。不能依赖某个文件格式的默认非负约定来决定语义。自由变量导出时必须保留自由变量含义。

**第二层：受控松弛变量。**若 \(s\) 只出现在一条
\[
a^\top x+s=b,\quad s\ge0
\]
中，且不进入目标、不受其他限制，则可以消去为 \(a^\top x\le b\)。必须检查这些前提。任意辅助变量、自由变量拆分和未知仿射变换不在第一版自动消元承诺内。

**第三层：双向包含。**对非空、已对齐的参考可行域 \(P\) 和候选可行域 \(Q\)，检查：
\[
P\subseteq Q,\qquad Q\subseteq P.
\]
例如，要验证 \(P\subseteq\{x:a^\top x\le b\}\)，可检查
\[
\max_{x\in P}(a^\top x-b)\le0.
\]
需要把等式和变量界一并纳入。若参考或候选为空，要先正确处理空集；不能不加区分地套用非空情形的解释。

浮点 LP 求解器的状态受可行性与最优性容差影响。[R15] 若希望把包含判定记为精确 PASS，可用求解器寻找证书，再用有理数检查器验证。例如对 \(P=\{x:Ax\le b\}\)，候选行 \(c^\top x\le d\) 可由
\[
\lambda\ge0,\quad A^\top\lambda=c,\quad b^\top\lambda\le d
\]
给出有效性证书。找不到可验证证书时，不能将浮点容差内的结果自动称为精确证明。

月底版本可先完成精确规范化与受控松弛消元，把一般冗余约束的证书检查列为扩展。由此产生的 UNKNOWN 必须如实报告。

**目标保持。**两个可行域相同仍不足够。应比较对齐后的目标；最大化可转为带有明确反向映射的最小化表示。任意正比例改变目标或增加常数，虽然可能保持最优决策，却改变目标数值；只有协议明确记录的等价转换才能被接受。

**典型假阳性。**参考模型为 \(\max x,\ 0\le x\le1\)，候选为 \(\max x,\ -1\le x\le1\)。两者最优值都是 1，但可行域不同。仅比较最优值会漏掉这个错误。

### 7.4 ODE 验证器

第一版比较的是原题指定状态坐标下的动力学规格：

\[
\dot y=f(t,y;\theta),\quad y(t_0)=y_0,\quad t\in[t_0,T].
\]

需要分别验证：

- 自变量与状态量的依赖关系；
- 参数值、单位和允许范围；
- 向量场各分量；
- 每个状态的初值及初值时刻；
- 时间区间及题目给出的其他条件。

在多项式右端范围内，可将各分量展开为规范系数映射，用精确有理数比较。对已声明的有限函数基也可使用注册的恒等变换；一般符号化简没有结论时返回 UNKNOWN。

这里评估的是**动力学规律的正确表达**，不只是指定初值下的解轨迹。例如 \(y'=0\) 与 \(y'=y\) 在 \(y(0)=0\) 时都得到零轨迹，但不能因此认为它们表达同一动态机制。

禁止无条件消去可能为零的因子。例如
\[
y(y'-1)=0
\]
不能直接除以 \(y\) 得到 \(y'=1\)。首版显式 ODE 协议可以直接拒绝这样的范围外表示；若未来支持隐式形式，必须专门实现域条件检查。

SciPy `solve_ivp` 可作为显式初值问题的可信数值后端，辅助验证导出器与轨迹行为。[R12] 数值失败还需区分候选模型问题、刚性、求解器设置与资源限制，不能全部等同于建模错误。

### 7.5 PDE 验证器

PDE 的验证单位是：

> 方程/算子 + 场的依赖关系 + 参数 + 空间与时间域 + 初值 + 边界条件。

**算子表示。**在首版线性常系数范围内，将热方程规范为
\[
u_t-\kappa u_{xx}-f(x,t)=0,
\]
将二维 Poisson 规范为
\[
-\kappa u_{xx}-\kappa u_{yy}-f(x,y)=0.
\]
使用导数多重指标区分 \(u_t,u_{xx},u_{yy}\)，并比较系数与源项。等式两边同时乘已验证非零常数可以纳入允许变换。

**条件表示。**热方程比较初值函数、初值时刻、左右边界位置、条件类型与边界值；二维 Poisson 比较四条边的条件及区域尺寸。条件为零与没有条件完全不同。

**边界语义。**“绝热/无通量”不能直接翻译为 \(u=0\)。法向导数与坐标导数需根据几何对应。未来支持非零通量时，要明确采用的通量定义、法向方向和系数含义；热扩散率与物理导热系数不能未经单位和物理关系检查互换。

**变系数扩展的防错例。**
\[
\partial_x(k(x)u_x)=k(x)u_{xx}+k'(x)u_x.
\]
只有在适当条件下才能删去第二项；首版常系数范围不应被模型自报的假设擅自改变。

不能使用一个“二阶 PDE 需要两个边界条件”的通用规则。条件的形式和覆盖要求由已注册的 PDE 家族、几何及解概念决定。通过这些规则也不意味着证明了一般 PDE 良定。

### 7.6 数值检查的作用与限制

数值检查用于发现符号处理、单位换算、边界定位和导出器中的问题，或提供单独的行为一致性指标。主训练不要求每个候选运行昂贵 PDE 仿真。

建议：

- ODE：使用受控的非平凡初值、参数和时间点检查；保留误差与求解器状态。
- PDE：在固定小网格上检查解析解或制造解，必要时做网格加密；后端用于离线审计或弱奖励对照。
- 对参数化探针，只改变题目明确允许变化的参数，候选与参考使用同一实例化。不能改变原题后仍声称在验证原题。
- 非平凡探针可减少零解造成的假阳性，但有限数值测试依然不是一般等价证明。

SymPy 的 `checkodesol`、`checkpdesol` 检查的是某个解是否满足方程，而且可能因化简失败而无法确认成立。不能把它们的布尔返回直接当作“两个模型是否等价”的最终判据。[R16]

### 7.7 验证报告示例

```text
VerificationReport
  problem_id, candidate_id, task_id
  verdict: PASS | FAIL | UNKNOWN | ERROR
  failure_class: PROTOCOL | SPECIFICATION | NONE
  evidence_level
  components:
      declarations
      core_relations
      conditions
      parameter_domain
  failed_requirement_ids[]
  counterexample_or_certificate
  applied_equivalences[]
  unsupported_features[]
  timeout_or_error_detail
  schema_version, verifier_version, compiler_version
  runtime_ms, resource_budget_used
```

---

## 8. 奖励设计与防止奖励投机

### 8.1 各任务的统一分项

令以下分项位于 \([0,1]\)：

| 分项 | LP 对应含义 | ODE 对应含义 | PDE 对应含义 |
|---|---|---|---|
| \(c_{\mathrm{decl}}\) | 变量含义与域 | 状态/自变量声明 | 场、坐标与依赖关系 |
| \(c_{\mathrm{core}}\) | 目标及约束关系 | 向量场 | 微分算子与源项 |
| \(c_{\mathrm{cond}}\) | 变量界及题设限制 | 初值与时间区间 | 空间/时间域与 IC/BC |
| \(c_{\mathrm{param}}\) | 参数、单位、假设 | 参数、单位、假设 | 参数、单位、假设 |

示例分项汇总：
\[
S_{\mathrm{model}}=0.15c_{\mathrm{decl}}
+0.45c_{\mathrm{core}}
+0.25c_{\mathrm{cond}}
+0.15c_{\mathrm{param}}.
\]

这组权重是待试跑校准的设计值。分项必须由已审核的要求清单和验证规则产生；不能让模型自己填写“我满足了多少条件”。

重复写出同一条件只计一次；增加无关表达式不得增加分数。对 LP 的合法冗余约束，应由完整等价验证处理，避免以字符串条数代替数学含义。

### 8.2 建议的首版标量奖励

\[
R(\widehat M)=
\begin{cases}
0, & \text{解析失败、禁止内容或严重协议违规};\\
1, & \text{完整参考规格验证 PASS};\\
0.05I_{\mathrm{schema}}
+0.05I_{\mathrm{typed}}
+0.30S_{\mathrm{model}}, & \text{已确定 FAIL，按下述规则计算分项};\\
\text{unavailable}, & \text{UNKNOWN 或未解决 ERROR}.
\end{cases}
\]

这样，局部正确但完整规格错误的候选最多得到 0.40，和完整通过的 1.00 有明确间隔。不能仅靠堆叠格式与局部奖励获得接近满分的结果。

在整体已被明确判为 FAIL 的前提下，无法可靠评价的分项对奖励的贡献固定计零，不重新分配其他分项权重；检查报告仍将该分项标为未知，不能将其改写成已证错误。若整体真假未决，仍按 UNKNOWN 处理，不因此生成有限的失败奖励。这个约定使每个已确定 FAIL 都有完整定义的有限奖励。主版避免依赖无法解释的 LLM judge 分数。

这是一种奖励整形方案，不是策略不变性定理。即使错误候选的分数低于正确候选，局部分数仍可能诱导捷径，因此必须用独立测试和审计检查效果。可选消融采用完整 PASS=1、明确 FAIL=0 的二元奖励。

### 8.3 UNKNOWN 与 ERROR 的组级处理

对同一个问题的 \(G\) 个候选：

1. 短暂基础设施错误可对**原输出**有界重试一次。
2. 若仍存在 UNKNOWN/ERROR，第一版整组暂不参与本次 RL 更新。
3. 记录组、任务、原因、已花费生成 token 与验证时间。
4. 不无限补采样，不把未知改成 0，也不借助删除个别候选改变组内比较。
5. 当未知/排除率明显上升时，暂停扩大训练，先检查验证能力或协议范围。

整组暂缓会改变有效训练分布；必须报告各任务的排除率，不能宣称训练覆盖了全部数学表达形式。建议将稳定范围内 UNKNOWN 率不高于约 2% 作为工程目标，而非理论标准。

TRL 的多任务 reward 函数可用 `None` 表示“这个 reward 不适用于当前任务”；这个 API 约定不能直接替代上述 UNKNOWN 状态管理。[R6]

### 8.4 必须列入审计的投机方式

| 候选行为 | 应采取的处理 |
|---|---|
| 只给数值答案或一个特解 | 缺少模型要素，不完成任务 |
| 写 \(0=0\) 或空约束 | 与参考规格不一致 |
| 删除难处理的约束、初值或边界 | 明确要素错误 |
| 改小区域、改参数以便求解 | 参数/域忠实性错误 |
| 把 PDE 自报为较容易的任务 | 可信路由拒绝 |
| 复制格式模板但符号含义错误 | 变量绑定与关系检查拒绝 |
| 重复很多正确片段掩盖关键错误 | 去重计分，完整验证门控 |
| 输出超大 AST 迫使验证超时 | 预声明资源限额；协议超限单独处理 |
| 自报 `verified=true` 或置信度 | 不读取为证据，未知字段按协议处理 |
| 把零轨迹、零解或一次最优值当作正确模型 | 数值支持与规格验证分开 |

### 8.5 弱奖励对照怎样定义

优先考虑“格式/可运行 + 单实例数值一致”的弱奖励对照，分别使用 LP 目标值、ODE 轨迹点、PDE 固定探针或固定小网格解。其数值后端、阈值与探针必须预先冻结，且只在能够统一提供该反馈的题目子集上进行**配对训练对照**。

主模型与弱奖励模型在同一子集、相同初始化和预算下比较；不能把全数据强奖励与更小子集弱奖励直接当作纯奖励消融。

如果时间不够实现可靠的数值后端，可先做“二元完整验证奖励 vs 带分项的门控奖励”，或“格式奖励”负对照，并明确它们回答的问题不同。格式奖励在 SFT 后可能几乎没有组内差异，不能把这种结果夸大为复杂算法优势。

## 9. GRPO 与多任务训练的具体定义

### 9.1 一个组必须是同一道题

对同一问题 \(q\)，使用同一个行为策略版本生成 \(G\) 个候选：
\[
\widehat M_1,\ldots,\widehat M_G
\sim\pi_{\mathrm{old}}(\cdot\mid q).
\]

GRPO 的组内比较发生在这 \(G\) 个候选之间。不能把不同 LP、ODE、PDE 题目的回答组成一个组。[R4]

每个组必须同时满足：相同 problem_id、group_id、行为策略 revision、输出协议、奖励版本及验证规则。异步验证返回顺序可能改变，因此不得仅凭“连续 G 行”判断组成员。

### 9.2 原始 GRPO 与主实现

原始形式的组内优势可写为：
\[
A_i=\frac{r_i-\bar r}{s_r+\varepsilon},
\qquad
\bar r=\frac1G\sum_{j=1}^Gr_j.
\]

本项目建议主实现采用：
\[
A_i=r_i-\bar r,
\]
并使用所有任务共用的固定长度归一化常数 \(C\)。这是 Dr. GRPO 风格的选择，旨在避免引入原有逐回答长度归一化及逐问题标准差缩放中的特定偏差；不意味着消除了所有训练偏差。[R5]

为了使方法可以复现，应同时写明：

- `loss_type="dr_grpo"`；
- `scale_rewards="none"` 或固定版本所支持的等价配置；
- `beta=0.02`，作为起步设计；
- `num_iterations=1`；
- completion 掩码和固定归一化常数的具体来源；
- rollout 与训练 log-prob 使用的温度和概率定义。

当前 TRL 文档的默认损失不是原始 GRPO；不能仅写“使用 GRPOTrainer”就认为算法已经定义完整。实施时锁定版本并显式填写相关配置。[R6]

原始 GRPO 可以作为预算匹配的敏感性实验。若只训练较短步数，所有比较方法也应使用同等短预算，不能据此断言完整训练后的算法优劣。

### 9.3 old policy、reference policy 和当前策略

三个对象必须分开：

- \(\pi_\theta\)：正在更新的策略。
- \(\pi_{\mathrm{old}}\)：产生本批候选的行为策略；通常保存其 token log-prob，而不必另存完整模型副本。
- \(\pi_{\mathrm{ref}}\)：冻结 SFT 参考；用于 KL 正则。

对第 \(i\) 个输出的第 \(\ell\) 个 token：
\[
\rho_{i,\ell}(\theta)=
\frac{\pi_\theta(y_{i,\ell}\mid q,y_{i,<\ell})}
{\pi_{\mathrm{old}}(y_{i,\ell}\mid q,y_{i,<\ell})}.
\]

本项目的逻辑目标可写为：
\[
J(\theta)=
\frac1{BGC}
\sum_{q=1}^{B}\sum_{i=1}^{G}\sum_{\ell}
m_{q,i,\ell}
\left[
\min\{\rho_{q,i,\ell}A_{q,i},
\operatorname{clip}(\rho_{q,i,\ell},1-\epsilon,1+\epsilon)A_{q,i}\}
-\beta k_{q,i,\ell}
\right],
\]
其中 \(m\) 只覆盖有效 completion token，屏蔽 prompt 和 padding。

\(k\) 是所固定实现采用的 KL 估计。必须记录其具体形式及是否含行为分布的重要性修正。可检查常见形式 \(k=e^d-d-1\)，其中 \(d=\log\pi_{\mathrm{ref}}-\log\pi_\theta\)，但不能将有限样本上的估计或裁剪代理目标称为精确 KL 约束。

PPO clipping 不保证真实 KL 必然小于某个阈值，也不保证更新后模型不会退化。

### 9.4 奖励归一化只能在一个地方做

RewardAdapter 返回原始、统一范围内的标量奖励。AdvantageComputer 负责组内中心化及配置中明确要求的缩放。不能在三个验证器中各归一化一次，训练器再归一化一次。

若采用原始组标准差缩放，对全组奖励统一乘正数通常会在标准化中抵消，因此“把 LP 奖励乘 0.1”不等于稳定地把 LP 任务权重降为十分之一。主版通过任务采样配额明确表达任务权重。

### 9.5 均衡多任务组织

每个逻辑更新包含两道 LP、两道 ODE、两道 PDE。各自生成 4 个候选，形成 6 个独立组。

这使问题数均衡，但不保证生成 token、验证成本或梯度贡献相等。因此必须按任务记录这些量，不能仅看总 loss。

如果某组因 UNKNOWN/ERROR 被暂缓：

- 可从**同一任务**有界补采一组，并使用同一行为策略；
- 预先限定每个逻辑更新最多补采多少组，例如最多 2 组；
- 若仍无法满足完整配额，暂缓整个逻辑更新并记录原因；
- 或者实现显式的每任务损失均值与 \(1/3\) 权重，但必须修改并验收聚合逻辑，不能假定标准 batch 平均自动实现了这一点。

第一版选择前一种完整配额方案，便于审计。这种缺额补采不同于按奖励方差筛选问题的动态采样。

### 9.6 全同奖励组

若一组奖励完全相同，则奖励优势全为零。该组没有基于奖励差异的策略梯度信号；若仍有 KL 正则，总梯度未必为零。

分别统计：

- 全部正确组；
- 全部错误但分项有差异的组；
- 全部同奖组；
- 存在完整正确与错误候选的组。

在独立二元成功近似下，组内有正确/错误差异的概率为
\[
1-p^G-(1-p)^G.
\]
它说明扩大 G 有采样成本，而不是保证获得学习信号。

主版不无限重采全同奖励组。若后续采用 DAPO 类动态采样，必须单独记录额外候选与成本，并将其作为独立变化因素。[R18]

### 9.7 自适应任务采样：本月选做

只有固定均衡方案稳定后才考虑：
\[
p_\tau=(1-\alpha)\frac13+
\alpha\frac{\exp(z_\tau/T)}
{\sum_{\tau'}\exp(z_{\tau'}/T)}.
\]

\(z_\tau\) 只能来自训练诊断或开发集，如近期学习进展；不能来自最终测试集。均匀部分防止某任务被永久忽略。仅按错误率采样可能把预算投入当前完全学不会的任务，仅按有效组比例采样可能忽略难任务。

改变采样比例会改变实际优化分布。如果仍声称优化固定的等权任务目标，需要明确的重要性权重或任务损失聚合；否则如实将其定义为另一种训练目标。

---

## 10. 模块实现清单与接口契约

### 10.1 模块总表

| 编号 | 模块与建议目录 | 输入 → 输出 | 必须实现的功能 | 关键验收 |
|---|---|---|---|---|
| M00 | `specs/` 任务与协议注册 | 版本号 → schema、允许语法、变换与限额 | 定义三类范围和必需要素 | 未注册版本被拒绝；默认值不改变语义 |
| M01 | `data/` 数据适配与构造 | 来源/模板 → Public/Private 记录 | 保留来源、参考、题面与根题关系 | 题面与参考抽审；金标准自检 |
| M02 | `data/splits/` 分割与审计 | 数据清单 → train/dev/test manifests | 根题隔离、OOD 模板隔离、去重 | 改写族不跨分区；测试清单冻结 |
| M03 | `prompts/` 提示构造 | ProblemPublic → tokens | 固定模板、仅公开字段、长度检查 | 金标准和内部模板 ID 不泄漏 |
| M04 | `models/` 模型与 SFT | 基座、示范 → SFT checkpoint | LoRA、tokenizer、模板、adapter 合并 | 参考冻结；合并前后行为检查 |
| M05 | `rollout/` 候选生成 | prompts、策略 revision → RolloutGroups | 同题多采样、停止原因、log-prob、版本同步 | 分组完整；采样/评分分布匹配 |
| M06 | `ir/parser/` 安全解析与类型 | 文本 → ModelIR 或协议错误 | 白名单 AST、符号、单位、形状与资源限额 | 不执行自由代码；非法输入有界终止 |
| M07 | `ir/normalize/` 变量对齐与规范化 | IR、题意绑定 → CanonicalIR | 仅应用带前提的等价变换 | 幂等性；保留原 IR 与改写轨迹 |
| M08 | `verify/lp/` | 候选/参考 → LP 报告 | 目标、约束、变量界、受控松弛 | 同最优值异模型能区分 |
| M09 | `verify/ode/` | 候选/参考 → ODE 报告 | 向量场、状态、参数、初值与域 | 同轨迹异动力学能区分 |
| M10 | `verify/pde/` | 候选/参考 → PDE 报告 | 算子、区域、参数、IC/BC | 漏边界、错导数、错位置能区分 |
| M11 | `verify/runtime/` 路由与工作进程 | 可信任务、候选 → 完整报告 | 隔离、超时、缓存、重试、状态区分 | ERROR 不变成 FAIL；缓存版本正确 |
| M12 | `reward/` 奖励与分组 | 报告、rollout → RewardRecords/组优势 | 统一门控、范围检查、同题组、未知策略 | 奖励可重放；不重复归一化 |
| M13 | `training/` GRPO 更新 | tokens、old log-prob、优势 → 新 adapter | 明确损失、mask、KL、梯度累积 | 只更新规定参数；批次来源一致 |
| M14 | `evaluation/` 冻结评测 | 输出、测试参考 → 指标与案例 | 三任务分报、宏平均、未知率、预算 | 未知不删分母；解码预算一致 |
| M15 | `artifacts/` 导出与实验登记 | IR、配置、结果 → 模型文件和报告 | 导出数学表示、版本清单、失败追踪 | 可追溯到题目、候选和具体检查 |

### 10.2 模块公共行为约定

**不可静默修复。**解析器可以接受协议规定的空白变化，但不能偷偷补缺失约束、初值、参数或括号后继续判正确。若提供修复模式，应另记原始输出、修复规则和修复后指标。

**不可原地覆盖。**原始题目、模型原输出、金标准和规范化结果分别保存。任何重写都应可追溯。

**不可让模型控制验证器。**任务路由、资源限额、参考路径、验证级别和评分开关都来自可信配置。

**缓存必须版本化。**建议键包含：原输出 hash、题目/参考版本、schema、规范化器、验证器、编译器、数值探针种子及阈值。改变奖励不一定重跑纯语义验证，但必须重新计算奖励版本；不得复用错版本的最终分数。

**资源必须有界。**限制 AST 节点与深度、整数位数、符号个数、CAS 时间和后端内存。限额是公开输出契约的一部分，而不是训练过程中临时改变的隐藏惩罚。

### 10.3 训练器接入时的责任边界

建议仅由一个 RewardAdapter 向训练器返回完整门控后的标量。三个验证器先统一生成报告，避免训练库把若干分项分别标准化后，破坏“完整通过=1、错误候选最高0.4”的含义。

若使用训练库的多任务 reward callbacks，必须验证其忽略规则、聚合顺序和样本顺序；对不适用 reward 的 None 与验证 UNKNOWN 分开管理。

RolloutEngine 保存的 `old_logp` 和参考模型得到的 `ref_logp` 使用不同字段。当前策略未更新时，在同一概率定义下重算应得到 \(\rho\approx1\)；这是发现温度、padding、tokenizer、权重同步错误的重要检查。

---

## 11. 功能保证与验收要求

### 11.1 三层保证

**软件契约保证：**在测试覆盖的输入范围内，模块满足 schema、分组、mask、版本、资源与状态规则。

**受限数学保证：**对实现的白名单变换和证书检查，在明确前提下支持规定的数学结论。不能将浮点近似测试包装成精确证明。

**经验效果证据：**模型在冻结测试集上的结果及置信区间。训练收益、跨任务迁移和泛化需要实验测量，不能由架构直接保证。

### 11.2 必做测试

| 测试类别 | 应检查的真实风险 |
|---|---|
| 正例与等价变换 | 改名、重排、合法缩放、受控松弛改写后，完整验证结果保持 |
| 单错误变异 | 漏约束、错初值、错导数阶数、错边界位置等已确认错误被拒绝 |
| 变异真实性 | 随机改系数不一定改变语义；错误样本必须有明确要求冲突或反例，不能靠“我改过它”认定错误 |
| 规范化 | 幂等；禁止非法约分、平方替换、带零风险的除法 |
| 导出保真 | IR 与后端对象一致；LP 自由变量不变非负；ODE/PDE 条件不丢失 |
| 分组 | 跨 problem_id、跨行为版本或缺候选的组被拒绝 |
| 优势 | 已知奖励组手算核对；全同奖组优势确为零 |
| mask | prompt、padding 不进入 completion RL 损失；截断原因可追踪 |
| reference | 参数冻结；初始及 RL adapter 非零更新后，ref forward 均与保存 SFT checkpoint 一致 |
| 奖励 | 非有限数被拒绝；未知与工具异常不变成错误答案；重复条件不能加分 |
| 数据 | 根题/改写族隔离；OOD 模板隔离；公开字段没有参考泄漏 |
| 状态与缓存 | 改 verifier/参考版本后不命中旧结论；超时有界退出 |
| 独立审计 | 生成器、验证器、编译器不能仅靠同一段变换代码相互“证明正确” |

测试应覆盖以上具体风险，不必为每个简单函数机械编写镜像实现测试。

### 11.3 进入正式 RL 的建议门槛

以下是项目管理门槛，不是普适理论标准：

- 三个验证器在小型审计集中，关键的已确认错误不能出现已知假接受。
- 合法等价正例的接受率应接近完整覆盖；未覆盖形式明确列入 UNKNOWN/范围外。
- SFT 后每任务格式通过率建议达到约 95%，否则先改善输出协议或监督数据。
- 在选定训练子集中，UNKNOWN 组比例以不高于约 2% 为目标；持续偏高则先修验证器。
- 截断率以每任务不高于约 2% 为目标；不要把截断候选普遍当作“数学错误”来解释。
- 每个尚未饱和任务应能观察到一定比例的有效奖励差异组；若长期全错，先补 SFT/调整题目难度。
- 无 NaN/Inf，分组、参考模型和 log-prob 比率检查通过。
- 最长合法样本的完整生成与 backward 不 OOM，并留下合理显存余量。

即使审计集上零假接受，也只能说明该测试集未发现问题，不能声称总体假接受率为零。

---

## 12. 实验矩阵、指标与结果解释

### 12.1 按优先级组织实验

| 实验 | 设置 | 优先级 | 回答的问题 |
|---|---|---|---|
| E0 | 初始主模型，不训练 | 必做 | 初始能力 |
| E1 | 三任务混合 SFT，选开发集最佳 | 必做 | 监督学习后的能力 |
| E2 | 继续 SFT 或确认 SFT 已在开发集趋于饱和 | 建议必做 | 避免把额外训练收益全部归因于 RL |
| E3 | 同一 SFT 起点 + 均衡联合 GRPO + 强验证奖励 | 必做 | RL 增量效果 |
| E4 | 与 E3 相同子集、预算、算法，仅更换为弱奖励 | 优先选做 | 奖励可靠性的作用 |
| E5-L/O/P | 从同一 SFT 起点分别做 LP、ODE、PDE 单任务 RL | 有预算时做 | 正迁移与干扰 |
| E6 | 原始 GRPO 归一化，其他因素保持 | 次级选做 | 算法归一化敏感性 |
| E7 | 自适应采样或二元/分项奖励消融 | 后续 | 调度或整形的额外作用 |

若只能完成 E0/E1/E3，可以报告完整的三任务联合训练及其增量结果；不能报告已经验证了多任务正迁移或某个奖励设计优于其他奖励。

E1 的充分性通过 1–3 个预设 epoch 检查点的开发集结果判断；若仍明显上升，优先完成 E2，再解释 RL 收益。

### 12.2 单任务与联合任务如何匹配

示例：联合训练 600 步，每步三任务各 2 题，则每任务共经历 1,200 次问题采样。

单任务比较可各训练 200 步，每步 6 题，使每个单任务模型也经历 1,200 次本任务采样。三次单任务训练合计的问题采样次数与一次联合训练相同。

这个设计匹配的是**每任务问题曝光与总候选数量**，不保证生成 token 或 GPU 时间严格相同，因为输出长度和验证耗时会变化。报告时同时给出这些实际成本。单个联合 adapter 与三个专用 adapter 的部署/容量差异也应说明。

若做固定 GPU 时间或固定生成 token 的另一种比较，作为单独预算协议报告；不要声称一个设置同时精确匹配所有预算。

### 12.3 主要指标

1. **Verified Model Accuracy（VMA）：**
   \[
   \mathrm{VMA}_\tau=
   \frac{N_{\mathrm{PASS},\tau}}{N_{\mathrm{all},\tau}}.
   \]
   它是支持范围内的参考规格验证通过率，不等于所有开放题目的真实正确率。
2. **宏平均：**
   \[
   \mathrm{MacroVMA}=
   \frac{\mathrm{VMA}_{LP}+\mathrm{VMA}_{ODE}+\mathrm{VMA}_{PDE}}3.
   \]
3. 格式有效率、各语义分项正确率。
4. UNKNOWN、ERROR、协议范围外和截断比例。
5. 每题生成 token、生成时间、验证时间、GPU 小时与有效组比例。
6. ID、组合/模板 OOD、独立语言或外部题分别报告。

UNKNOWN 留在 VMA 分母中，表示“尚未被验证正确”，不能把它解释成已证错误。基础设施 ERROR 应尽量对保存的原输出重评；未解决时保留数量和影响说明。

可以另报已判定样本内的准确率，但不得用它替代覆盖整个测试集的 VMA。

### 12.4 单次、pass@k 与候选选择

主结果采用固定单次解码配置，每题只输出一个 ModelIR。可另报随机采样的 pass@4，但必须标明更多生成预算。

用金标准验证器从四个候选中选出正确答案，是 oracle 能力分析；当真实新题没有金标准时，不存在同样的自动选择保证。不能把 oracle pass@4 当作单次部署精度。

### 12.5 统计与检查点选择

- 主检查点按开发集 MacroVMA 选择，同时完整记录三个任务，不能隐藏某一任务退化。
- 若指标相近，可使用预先确定的成本或长度规则打破平局。
- 尽量对主 RL 重复 2 个种子；若时间不足仅 1 个，明确报告。
- 置信区间应按根题，必要时按模板聚类抽样；不能把同一道题的多个改写当作独立样本。
- 同一测试题上对不同模型做配对比较，结合错误类型解释差异。
- 模型选择完成后再运行冻结测试；不能根据测试分数选择 checkpoint。

### 12.6 结果应怎样解释

| 观察到的结果 | 可以支持的解释 | 不能直接推出 |
|---|---|---|
| 格式率提高、VMA 不变 | 协议遵循改善 | 数学建模能力提升 |
| 数值一致率提高、VMA 不变 | 选定数值行为改善 | 模型规格正确 |
| E3 比 E1/E2 更好 | 在本数据与预算下 RL 有增量效果 | RL 对所有建模任务更优 |
| 联合模型宏平均提高但 PDE 下降 | 存在任务权衡 | 三任务都获得正迁移 |
| 联合优于匹配后的单任务 | 支持相应设置下的迁移收益 | 一般多任务优势 |
| UNKNOWN 增加 | 验证覆盖或输出分布发生变化 | 候选一定更好或一定更差 |
| 奖励升高但独立 VMA 下降 | 可能存在奖励偏差、过拟合或投机 | 训练成功 |

---

## 13. 时间表与计算预算

### 13.1 以 12 月底提交为目标

| 时间 | 工作 | 阶段交付与通过条件 |
|---|---|---|
| 12 月 6–8 日 | 冻结范围、ModelIR、变量绑定与状态语义；选主模型 | 三类示例、协议版本、初始模型小评估 |
| 12 月 9–13 日 | 三验证器、审计集、数据构造与划分 | 正例/错例/等价变体通过检查；测试清单冻结 |
| 12 月 14–16 日 | 混合 SFT、参考检查点、端到端 RL pilot | 三类均能合法输出；分组、mask、显存与 reference 检查通过 |
| 12 月 17–22 日 | E3 主训练；E2 与优先对照 | 完整日志、开发集曲线、候选与验证报告 |
| 12 月 23–26 日 | 复核/第二种子；条件允许则 E4 或单任务比较 | 不以新增复杂算法代替错误分析 |
| 12 月 27–28 日 | 冻结检查点、最终测试、独立审计 | 三任务分数、未知率、预算和案例齐全 |
| 12 月 29–31 日 | 写报告、演示、修改与提交 | 留缓冲，不再随意改变数据与主结果 |

截止日尚未最终确认；若提前，优先保留三任务基本闭环、E0/E1/E3、独立测试和错误分析。减少家族数或训练规模，不降低验证标准。

### 13.2 计算预算按可测量的量估计

总生成量可估计为：
\[
N_{\mathrm{out}}
\approx
S\times B\times G\times\overline L.
\]

例如 \(S=600,B=6,G=4,\overline L=1000\)，约为 **1,440 万个生成 token**。若每条都达到 2048-token 上限，则最多约 2,949 万个生成 token。两者都未计入补采样、prompt prefill、参考前向、backward 和验证开销。

不要直接把这些 token 数转换为固定训练小时。先测量：
\[
t_{\mathrm{step}}=
t_{\mathrm{generation}}+
t_{\mathrm{verification}}+
t_{\mathrm{reference/backward}}+
t_{\mathrm{sync/overhead}}.
\]
再按可用 GPU 时间反推更新步数。

建议为正式主 run 预设可接受的最长时间窗口，例如 24 小时；如果试跑估计会超出，减少步数或规模，并对对照同步调整。这是资源预算，不是预计运行时间。

### 13.3 最可能的瓶颈

数据标注、变量语义对齐、IC/BC 正确性、验证器异常和测试泄漏，可能比 GPU 计算更影响完成时间。PDE 每个候选都进行高精度数值仿真会显著增加复杂度，因此主训练优先使用受限符号验证。

当时间不足时，按以下顺序减负：取消自适应采样 → 取消算法变体搜索 → 减少重复种子/扩展对照 → 减少每任务家族与数据量。保留三类任务的端到端流程和如实评价。

## 14. 实施伪代码

以下描述控制流与模块责任，不是可直接运行的训练代码。

### 14.1 数据与验证器准备

```text
PREPARE_PROJECT():
    freeze task scope, output grammar, allowed equivalences
    register schema_version and verifier_version

    audit_examples = build independent positive / equivalent / wrong cases
    implement common parser and task-specific verifiers
    run verifier audit; investigate every critical false acceptance

    records = import sources + instantiate trusted mathematical templates
    for record in records:
        generate or rewrite natural-language description
        independently check description against the reference
        record source, license, root_id, template_id, family_id
        reject or quarantine ambiguous and unsupported items

    build ID split by semantic roots
    build OOD split by structural templates / combinations
    assign every paraphrase to its parent's split
    freeze manifests and hashes

    compare candidate base models on development data
    select one base model and pin all revisions
```

### 14.2 单个候选的验证

```text
VERIFY(problem_public, problem_private, candidate_text, config):
    assert public and private records refer to the same trusted problem
    task = problem_public.task_id

    parsed = safe_parse_with_limits(candidate_text)
    if parsing or output-contract violation:
        return FAIL with protocol failure code

    if parsed.task_type != task:
        return FAIL with TASK_MISMATCH

    typed = validate_symbols_types_domains_units(parsed)
    if a definite symbol/type/domain violation is found:
        return FAIL with explicit protocol/specification failure code
    aligned = align_quantity_roles(typed, problem_public, problem_private)

    if alignment cannot be established:
        return UNKNOWN with alignment reason

    components = check_known_requirements(aligned, problem_private)
    canonical = normalize_with_checked_preconditions(aligned)

    report = task_verifier[task].compare(
        canonical,
        problem_private.reference_canonical_ir,
        allowed_equivalences=config.allowed_equivalences
    )

    if an explicit requirement is violated:
        return FAIL with checked requirements and available component scores
    if every mandatory requirement is established as satisfied
       and every candidate clause is accounted for
       and the complete task-level comparison verdict is PASS
       and evidence belongs to the allowed exact / certificate classes:
        return PASS with evidence and components
    if report has a validated counterexample:
        return FAIL with counterexample and components

    optionally attach bounded numerical evidence
    return UNKNOWN; never promote numerical closeness to exact PASS
```

工作进程在外层捕获超时、内存上限和内部异常，并返回 ERROR 或明确的 UNKNOWN 原因。不能吞掉异常后默认输出 FAIL。

### 14.3 训练主循环

```text
TRAIN():
    sft = mixed_task_SFT(base_model, train_demonstrations)
    select SFT checkpoint on development data
    sft_base_checkpoint = merge_and_verify_SFT_checkpoint(sft)
    policy = load_SFT_base_and_attach_fresh_RL_adapter(sft_base_checkpoint)
    freeze_every_parameter_except_the_RL_adapter(policy)

    reference_forward(tokens):
        disable only the RL adapter
        run the frozen SFT-base forward without gradient
        restore the policy adapter state

    assert reference_forward agrees with saved SFT checkpoint
    repeat this check after the RL adapter has nonzero updates

    for rollout_step in fixed_budget:
        behavior_revision = snapshot_current_policy_revision()
        quota = {LP: 2, ODE: 2, PDE: 2}
        accepted_groups = []
        quarantine = []

        problems = balanced_sample(train_manifest, quota)
        groups = generate_G_candidates(
            problems, G=4, behavior_revision,
            frozen_sampling_config
        )

        for group in groups:
            assert same_problem_and_behavior_revision(group)
            reports = verify_all_candidates(group)
            retry_transient_errors_on_same_outputs_within_budget()

            if any unresolved UNKNOWN or ERROR:
                quarantine.append(group)
                log_cost_and_reason(group)
            else:
                accepted_groups.append(group, reports)

        optionally refill missing task quotas:
            use new train problems from the same missing task
            use the same behavior_revision
            obey fixed refill budget
            log every generated candidate, including discarded ones

        if complete_task_quotas_not_restored:
            log NO_UPDATE and continue

        for group in accepted_groups:
            rewards = reward_adapter(group.reports)
            assert finite rewards in [0, 1]
            advantages = rewards - mean(rewards within this problem)
            record equal_reward_groups_without_inventing_signal()

        batch = assemble_by_explicit_group_ids(accepted_groups)
        assert prompt/padding/completion masks and revisions are valid
        ref_logp = score_tokens(reference_forward, batch, fixed_probability_definition)
        assert old_logp and ref_logp are separate and correctly defined

        perform one configured optimization pass:
            use fixed-length normalized clipped objective
            apply declared KL term against frozen SFT reference
            accumulate microbatches using the global logical normalization
            update only RL adapter parameters

        synchronize rollout weights and increment policy revision
        log per-task rewards, VMA samples, tokens, truncations, KL and costs

        at predeclared intervals:
            evaluate development set with fixed decoding
            save checkpoints and select by the predeclared criterion

    freeze selected model, configurations and evaluation settings
```

**微批处理验收：**同一个逻辑 batch 在 microbatch=1 与 2 下，得到的累积梯度/更新应在声明的浮点容差内一致。不能因为每个微批都重新取均值而改变全局损失权重。

### 14.4 评测

```text
EVALUATE_FROZEN_MODELS(models, frozen_test_manifest):
    for model in models:
        generate one output per test problem under the same protocol
        preserve raw outputs, token counts, stop reasons and model revision
        verify all outputs with the same versioned evaluation rules
        recheck infrastructure errors on the original outputs
        compute per-task:
            PASS / ALL, FAIL / ALL, UNKNOWN / ALL, ERROR / ALL
            format validity, component errors, truncation and costs
        compute equal-task macro average
        separately summarize ID, OOD and external / independent-language sets

    perform paired comparisons by semantic roots
    independently audit selected successes and failures
    report all planned models, budgets and any incomplete experiments
```

---

## 15. 逐步实施时的工作包

建议按下列顺序交给后续代码实现工作，每个工作包完成验收后再进入下一包。

### 工作包 A：协议与三类最小样例

交付三类任务契约、ModelIR schema 草案、正例与已确认错误样例，以及参数/变量/条件的统一命名规则。先用人工写出的候选打通验证，不接训练器。

**完成标准：**同一份自然语言、参考规格和候选输出可以被完整追踪；LP、ODE、PDE 各有至少 10 个端到端示例。

### 工作包 B：可信验证闭环

实现安全解析、变量对齐、规范化、三个验证器、状态报告、资源限额和关键变异测试。将无法判断的情况暴露出来。

**完成标准：**在已登记的审计集上，所有关键错误都有可解释结果；允许的等价形式不会因表面字符串不同被普遍误判。

### 工作包 C：数据与 SFT

构建公开/私有字段分离的数据集，冻结分割，完成主模型选择、SFT 和参考模型合并验证。

**完成标准：**三类任务都能稳定输出协议；金标准不进入 rollout prompt；参考模型身份可核对。

### 工作包 D：小规模 GRPO 联调

先使用每任务几十题、G=4，完成组装、奖励、优势、mask、KL、梯度累积与检查点恢复。

**完成标准：**同题分组、零优势组、reference 冻结、概率比率和未知处理全部通过检查；能测出真实显存及每步耗时。

### 工作包 E：正式训练与比较

运行主实验和预定对照，保持数据、验证器和损失定义一致，记录全部预算；修复会改变结果的问题时统一重跑或重评，并登记版本。

**完成标准：**有足够证据回答实际完成的研究问题；不把未完成的消融写成结论。

### 工作包 F：报告与演示

生成研究报告、每任务结果表、错误分类、训练曲线、未知率和预算；演示自然语言到 ModelIR、LaTeX 和适用后端的导出。

**完成标准：**读者能区分模型的能力提升、验证器的覆盖范围、数值后端的作用和仍未解决的问题。

---

## 16. 最终产物与复现清单

### 16.1 计划中的项目产物

下列名称表示后续实现应产生的文件类别；本框架文件并未创建这些训练产物。

| 类别 | 应保留内容 |
|---|---|
| 规格 | `task_scope.md`、`model_ir_schema.json`、允许变换与状态定义 |
| 数据 | 训练/开发/测试 manifests；来源与许可；根题与模板关系；参考规格 |
| 验证 | 验证器版本、审计案例、反例/证书、资源限额 |
| 模型 | 基座 revision、SFT adapter、合并 SFT-base、RL adapter |
| 训练 | 完整配置、种子、版本、raw rollouts、分组、奖励报告、成本 |
| 评测 | 原始输出、逐题判定、每任务指标、配对比较与错误分类 |
| 报告 | 研究问题、实际完成的实验、主要结果、边界及演示材料 |

### 16.2 RunManifest 最低字段

```text
run_id, experiment_id
base_model_id, base_model_revision
tokenizer_revision, chat_template_hash, output_mode
sft_checkpoint_hash, reference_checkpoint_hash
adapter_config, trainable_parameter_names, trainable_parameter_count
schema_version, normalizer_version, verifier_version, reward_version
train_manifest_hash, dev_manifest_hash, test_manifest_hash
training_framework_version, model_library_version, inference_backend_version
symbolic_library_version, numerical_backend_version, CUDA / driver information
sampling_config, logical_batch, microbatch, accumulation, G, length_limits
loss_type, reward_scaling, beta, clip, optimizer, learning_rate_schedule
random_seeds, selected_checkpoint_rule
generated_tokens, verifier_calls, refill_cost, wall_time, peak_memory
known_limitations, deviations_from_plan
```

固定种子与版本可以提高可复现性，但不能无条件保证不同硬件和后端下逐位一致。精确符号规则应可确定性重放；GPU 采样与浮点训练应声明允许的差异范围。

### 16.3 框架不能替代的判断

这个框架不保证 RL 必然优于 SFT、多任务必然正迁移、所有合法数学表达都能自动判等，或所有新自然语言问题都能得到正确模型。它提供的是：明确的任务边界、可检查的实现契约、可靠程度可报告的验证证据，以及能支持或否定研究假设的实验设计。

如果月底的主要结果是“格式提高但规格正确率没有提高”，应继续分析奖励、数据或任务范围；如果某任务发生负迁移，应保留该结果。研究框架的作用包括让这些结果能够被正确识别。

---

## 参考资料

以下为制定方案时核查的一手论文、官方模型卡和官方文档。访问日期为 2026 年 12 月 6 日。实施时应进一步锁定模型 revision 和软件 release/commit；文档中的建议配置是本项目设计，不是来源已经验证的本项目结果。

**[R1] Qwen Team. Qwen2.5-7B-Instruct model card.**  
用于核对参数规模、许可证、结构化输出定位与模型加载要求。  
[https://huggingface.co/Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)

**[R2] Qwen Team. Qwen3-8B model card.**  
用于核对模型与 thinking / non-thinking 模式。  
[https://huggingface.co/Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)

**[R3] Hugging Face PEFT. LoRA documentation.**  
用于核对 adapter 配置、合并与冻结相关功能；以实际锁定版本为准。  
[https://huggingface.co/docs/peft/main/package_reference/lora](https://huggingface.co/docs/peft/main/package_reference/lora)

**[R4] Shao, Z., et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. arXiv:2402.03300.**  
用于 GRPO 的同题分组、优势与策略更新定义。  
[https://arxiv.org/abs/2402.03300](https://arxiv.org/abs/2402.03300)

**[R5] Liu, Z., et al. (2025). Understanding R1-Zero-Like Training: A Critical Perspective. arXiv:2503.20783.**  
用于长度/标准差归一化问题和 Dr. GRPO 的设计依据。  
[https://arxiv.org/abs/2503.20783](https://arxiv.org/abs/2503.20783)

**[R6] Hugging Face TRL. GRPO Trainer and vLLM integration documentation.**  
用于核对损失选项、奖励缩放、多任务回调与推理接入。  
[https://huggingface.co/docs/trl/grpo_trainer  ](https://huggingface.co/docs/trl/grpo_trainer  )
[https://huggingface.co/docs/trl/en/vllm_integration](https://huggingface.co/docs/trl/en/vllm_integration)

**[R7] Ramamonjison, R., et al. NL4Opt Competition: Formulating Optimization Problems Based on Their Natural Language Descriptions. Proceedings of the NeurIPS 2022 Competitions Track, PMLR 220, 189–203.**  
[https://proceedings.mlr.press/v220/ramamonjison23a.html](https://proceedings.mlr.press/v220/ramamonjison23a.html)

**[R8] Huang, X., Shen, Q., Hu, Y., Gao, A., and Wang, B. (2025). LLMs for Mathematical Modeling: Towards Bridging the Gap between Natural and Mathematical Languages. Findings of NAACL 2025; arXiv:2405.13144.**  
论文与 Mamo 官方仓库，后者用于核对数据字段与勘误版本。  
[https://arxiv.org/abs/2405.13144  ](https://arxiv.org/abs/2405.13144  )
[https://github.com/FreedomIntelligence/Mamo](https://github.com/FreedomIntelligence/Mamo)

**[R9] Chen, Y., Xia, J., Shao, S., Ge, D., and Ye, Y. (2025). Solver-Informed RL: Grounding Large Language Models for Authentic Optimization Modeling. NeurIPS 2025; arXiv:2505.11792.**  
[https://arxiv.org/abs/2505.11792](https://arxiv.org/abs/2505.11792)

**[R10] He, X., et al. (2025). Lang-PINN: From Language to Physics-Informed Neural Networks via a Multi-Agent Framework. arXiv:2510.05158.**  
用于自然语言 PDE 建模与 Task2PDE 的近邻定位；本文件不将其标为已确认的某主会录用论文。  
[https://arxiv.org/abs/2510.05158](https://arxiv.org/abs/2510.05158)

**[R11] Cai, P., et al. (2026). Reinforcement Learning with Verifiable Physics: Post-training LLMs with Continuous Rewards. arXiv:2607.10474.**  
任务终点为 PDE 求解器代码，与本项目纯数学建模输出有区别。  
[https://arxiv.org/abs/2607.10474](https://arxiv.org/abs/2607.10474)

**[R12] SciPy. scipy.integrate.solve_ivp documentation.**  
[https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html)

**[R13] FEniCS / DOLFINx. Poisson equation demo.**  
用于 PDE 方程、区域与边界条件的后端规格参考。  
[https://docs.fenicsproject.org/dolfinx/main/python/demos/demo_poisson.html](https://docs.fenicsproject.org/dolfinx/main/python/demos/demo_poisson.html)

**[R14] SymPy. Parsing documentation.**  
用于核对自由表达式字符串解析的执行风险。  
[https://docs.sympy.org/latest/modules/parsing.html](https://docs.sympy.org/latest/modules/parsing.html)

**[R15] HiGHS. Feasibility and optimality documentation.**  
用于核对浮点可行性/最优性与容差的区别。  
[https://ergo-code.github.io/HiGHS/dev/guide/kkt/](https://ergo-code.github.io/HiGHS/dev/guide/kkt/)

**[R16] SymPy. ODE and PDE solver documentation.**  
用于核对 checkodesol / checkpdesol 的用途和化简局限。  
[https://docs.sympy.org/latest/modules/solvers/ode.html  ](https://docs.sympy.org/latest/modules/solvers/ode.html  )
[https://docs.sympy.org/latest/modules/solvers/pde.html](https://docs.sympy.org/latest/modules/solvers/pde.html)

**[R17] Takamoto, M., et al. PDEBench: An Extensive Benchmark for Scientific Machine Learning. arXiv:2210.07182.**  
[https://arxiv.org/abs/2210.07182](https://arxiv.org/abs/2210.07182)

**[R18] Yu, Q., et al. (2025). DAPO: An Open-Source LLM Reinforcement Learning System at Scale. arXiv:2503.14476.**  
用于动态组采样与额外采样成本的相关讨论。  
[https://arxiv.org/abs/2503.14476](https://arxiv.org/abs/2503.14476)
