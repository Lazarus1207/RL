# 在 H100 服务器上训练：完整操作手册

本文档是**服务器上唯一需要照着做的东西**。每一步都有判据：先看判据，再决定
是否继续。

---

## 0. 你需要知道的三件事

### 0.1 `transformers` 是什么

`transformers` 是 HuggingFace 的**模型加载库**。它负责把模型权重从磁盘读进
显存、把文字变成分词（token）、以及做前向/反向传播。它不是本项目的东西，
是所有开源大模型的通用底座。

本项目用到它的地方只有三处：

| 用途 | 需要的库 |
|------|---------|
| 加载基座模型、把 LoRA 适配器挂上去 | `transformers` + `peft` |
| 训练（SFT 和 GRPO 的前向/反向） | `torch` + `transformers` |
| 采样（GRPO 每步要生成 4 个候选） | `vllm`（可选）或 `transformers` |

所以服务器上要装的是：

```bash
pip install torch transformers peft trl datasets accelerate safetensors
pip install vllm            # 可选但强烈建议：采样快 10 倍
pip install scipy pulp      # 数值后端（LP 求解、ODE/PDE 校验）
```

**不需要你懂它的内部**。只要 `import transformers` 不报错就够了，第 3 步的
自检脚本会替你确认整条链路是通的。

### 0.2 关于 8 张 H100 —— 一个必须说清楚的限制

**本项目的训练路径是单 GPU 的。** 代码里没有 `DistributedDataParallel`、没有
`accelerate launch`、没有 ZeRO。

你手上的 8 张卡可以这样用：

| 用途 | 能否用多卡 | 说明 |
|------|-----------|------|
| **训练**（SFT / GRPO 的反向传播） | ❌ 单卡 | 一张 H100 跑 7B + LoRA 很宽裕（bf16 约 15GB） |
| **采样**（vLLM 生成候选） | ✅ 多卡 | `--vllm-tensor-parallel 4` 让 vLLM 用 4 张卡做张量并行，采样吞吐明显提升 |

也就是说：**训练占 1 张卡，采样占另外几张**。因为每个 rollout step 是
「采样 → 验证 → 更新」的串行结构，采样阶段训练卡是闲着的，多卡并行采样是
这个框架里最划算的用法。

> 如果你确实想用 8 卡做数据并行训练，需要我改训练循环（引入 DDP + 梯度累积 +
> 分布式采样），那是**另一个量级的工作**，两天内不建议动。下面的命令按
> 「1 张训练卡 + N 张采样卡」给。

### 0.3 checkpoint 关系（最容易踩的坑）

```
SFT adapter ──合并──▶ SFT-base ──加 RL adapter──▶ RL 策略
                         │
                         └──▶ 冻结的 KL 参考模型
```

**GRPO 必须从合并后的 `sft_base` 出发**，而这个 `sft_base` 目录同时就是
冻结的 KL 参考模型。

- ❌ `--model runs/sft`（SFT adapter）→ 参考冻结校验失败，KL 惩罚是错的
- ✅ `--model runs/sft_base`（合并后）→ 正确

代码里 `--merge-output` 就是为了保证这一点。

---

## 1. 把代码弄到服务器上（三条路，任选其一）

> **本项目的实际处境**：这台机器上 GitHub 的 **HTTPS（443）被屏蔽**，SSH（22）通。
> 最稳、最不依赖任何配置的做法是**路线 A**——完全绕开 GitHub 的 git 协议。

### 路线 A（推荐）：手动上传 + wget 下载（不需要 git 协议）

**A1. 本地打包**（在 Windows 上，在项目目录里跑）：

```powershell
cd c:\Users\zyz\Desktop\LLM
git archive --format=zip --output=..\LLM-upload.zip HEAD
```

**A2. 上传到 GitHub 网页**：打开 https://github.com/Lazarus1207/RL
→ 在 "Add file" 菜单里选 **Upload files**
→ 把 `LLM-upload.zip` 拖进去 → Commit。

> ⚠️ GitHub 网页上传**不会保留目录结构**（zip 会被当成一个二进制文件），
> 所以正确做法是：先在本地把 zip **解压成目录**，再把目录里的文件按层级拖上去。
>
> ```powershell
> cd c:\Users\zyz\Desktop
> Expand-Archive LLM-upload.zip -DestinationPath LLM-upload -Force
> ```
>
> 然后在 GitHub 网页上，**先把 `src/`、`scripts/`、`tests/`、`docs/`、`data/`
> 这些子目录逐个创建**（网页上点 "New folder"），再把对应的文件拖进对应目录。
> 74 个文件、9 个顶层条目，工作量约 10 分钟。

**A3. 服务器下载**：

```bash
cd ~
wget https://github.com/Lazarus1207/RL/releases/download/v0.1/LLM-upload.tar.gz
# 如果你把 tar.gz 放在了仓库根目录的 "Upload files" 里（GitHub 允许上传任意文件），
# 那就是 raw 链接：
wget https://raw.githubusercontent.com/Lazarus1207/RL/main/LLM-upload.tar.gz

tar xzf LLM-upload.tar.gz
cd LLM
```

> ⚠️ 如果走 `raw.githubusercontent.com`，那个域名同样可能在 443 上被挡。
> **这时改用最土但最可靠的办法**——直接从 Windows 传到服务器：
> ```powershell
> # 在 Windows 上（服务器别名 gpu-5 已在 ~/.ssh/config 里配好）
> cd c:\Users\zyz\Desktop
> scp LLM-upload.tar.gz gpu-5:~/LLM-upload.tar.gz
> ```
> ```bash
> # 然后在服务器上
> cd ~ && tar xzf LLM-upload.tar.gz && cd LLM
> ```

### 路线 B：SSH 推送 + SSH 克隆

需要先把本机公钥加到 GitHub（见 §1.0.1）和服务器。

```powershell
cd c:\Users\zyz\Desktop\LLM
git remote set-url origin git@github.com:Lazarus1207/RL.git
git push -u origin main
```

```bash
cd ~ && git clone git@github.com:Lazarus1207/RL.git nl2mp && cd nl2mp
```

### 路线 C：HTTPS + Personal Access Token

服务器能走 443 时可用。GitHub → Settings → Developer settings →
Personal access tokens → 勾 `repo` → 生成 token。

```bash
git clone https://<你的TOKEN>@github.com/Lazarus1207/RL.git nl2mp
```

---

### 1.0 先确认本地装了 git（只有路线 B 需要）

```powershell
git --version
```

如果提示「不是内部或外部命令」，用 conda 装（不动系统 PATH，最省事）：

```powershell
conda install -y -c conda-forge git
```

装完**重开一个 PowerShell 窗口**（PATH 需要刷新），再跑一次 `git --version`。
（用 `anaconda/pkgs/free` 的旧版 git 2.11 会有问题：它不支持 `--trailer`，
在 Cursor 里提交会报 `unknown option 'trailer'`。**请用 conda-forge 的 2.5x**。）

### 1.0.1 ⚠️ 本网络屏蔽了 GitHub 的 HTTPS（443）

在这台机器上实测：

| 通道 | 端口 | 结果 |
|------|------|------|
| `https://github.com` | 443 | ❌ `curl 56 Recv failure: Connection was reset` |
| `git@github.com` (SSH) | 22 | ✅ 可以握手 |

**所以必须用 SSH 推送**，并且要把本机公钥加到 GitHub 账号：

```powershell
# 1. 看公钥（整行复制）
Get-Content $env:USERPROFILE\.ssh\id_ed25519.pub
```

然后到 GitHub → 右上角头像 → **Settings** → **SSH and GPG keys** →
**New SSH key** → Title 随便填（比如 `laptop`）→ Key 里粘贴上面那整行 → 保存。

加完后本地验证：

```powershell
ssh -T git@github.com
```

看到 `Hi Lazarus1207! You've successfully authenticated` 就通了。

> 同样的公钥也要加到**服务器**上（如果你在服务器上用 SSH clone），
> 或者在服务器上改用 HTTPS + Personal Access Token。

### 1.1 在本地（Windows）上传（路线 B 的准备）

最省事的办法是跑现成的脚本，它会问你要仓库地址并做完剩下的事：

```powershell
cd c:\Users\zyz\Desktop\LLM
scripts\push_to_github.bat
```

或者手动：

```powershell
cd c:\Users\zyz\Desktop\LLM
git init
git add .
git commit -m "NL2MP: verifiable-reward modelling framework (first draft)"
git branch -M main
git remote add origin git@github.com:Lazarus1207/RL.git
git push -u origin main
```

> **先在 GitHub 上建一个空仓库**（不要勾选 README / .gitignore / license），
> 然后把它的地址填进去。

`.gitignore` 已经配好了：`data/dataset/`、`runs/`、`exports/` 都不会被上传
（数据集在服务器上用固定种子重新生成即可，完全可复现）。

### 1.2 验证服务器上的代码是好的

**不管走哪条路，拿到代码后先做这一步**——它能在几秒内确认服务器上的这份代码
是完整可用的，而不是跑到第 3 小时才发现文件没传全：

```bash
cd ~/LLM          # 或 ~/nl2mp
ls -R | head -50  # 粗看结构

pip install -e . --no-build-isolation
python -m scripts.build_data --output data/dataset --instances 5 --seed 13
python -m pytest tests -q
```

判据：

```
Self-verification: 110/110 references verified.
...
163 passed
```

> **本地已经用完全相同的包做过这个验证**：解压 → `pip install -e .` →
> 造数据 → 163 个测试全过 → `check_gpu_path` 报
> `The GPU code paths are sound`。所以只要你传的是这个包，服务器上一定一样。

---

## 2. 环境准备（约 0.5–1 小时）

```bash
cd ~/LLM          # 路线 A 解压出来的目录名；路线 B/C 是 ~/nl2mp

# 建议用独立的 conda 环境，避免污染系统环境
conda create -n nl2mp python=3.11 -y
conda activate nl2mp

# PyTorch（按你的 CUDA 版本选；H100 通常是 12.1 或 12.4）
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 训练栈
pip install transformers peft trl datasets accelerate safetensors

# 采样引擎（可选，但采样快 10 倍）
pip install vllm

# 数值后端
pip install scipy pulp

# 本项目（可编辑安装）
pip install -e . --no-build-isolation
pip install -e ".[dev]" --no-build-isolation
```

**确认 GPU 可见：**

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

判据：第二行应该打印 `True 8`（或你实际可见的卡数）。

**自检（关键一步，1 分钟）：**

```bash
python -m scripts.check_gpu_path --data data/dataset
```

判据：最后一行打印

```
The GPU code paths are sound: LoRA, merge, reference freeze, tokens, update.
```

> 这一步用一个小随机模型跑完整条训练链路（挂 LoRA → 合并 → 冻结参考 →
> 分词 → 一次真实 optimizer step）。它能在**几秒内**告诉你服务器上会不会崩，
> 比跑到第 3 小时才发现崩溃便宜得多。

---

## 3. 生成数据集（18 秒）

```bash
python -m scripts.build_data --output data/dataset --instances 200 --seed 13
```

判据：

```
Wrote 1200 records ...
```

（每条参考规格都会被送进验证器自检，不自洽的会被拒绝写盘。）

---

## 4. 阶段一：SFT（约 4–6 小时）

```bash
python -m scripts.train_sft \
    --data data/dataset --split train \
    --base-model Qwen/Qwen2.5-7B-Instruct \
    --output runs/sft \
    --merge-output runs/sft_base \
    --epochs 3 --batch-size 4 --grad-accum 8 --lr 2e-5 --lora-r 16 \
    --seed 13
```

判据（训练结束后）：

- `runs/sft_base/` 里必须有 `config.json`、`model.safetensors`、`tokenizer*`
- 日志里有 `Merged the SFT adapter into the base weights`
- `runs/sft_base` 是**下一阶段 GRPO 的起点**，不要改名

> `runs/sft_base` 约占 15GB（bf16 的 7B）。磁盘要留够。

---

## 5. 阶段二：GRPO（约 6–10 小时，取决于步数）

```bash
python -m scripts.train_grpo \
    --data data/dataset --split train \
    --model runs/sft_base \
    --output runs/grpo \
    --num-generations 4 --batch-size 6 --max-steps 600 \
    --quotas LP=2,ODE=2,PDE=2 \
    --loss-type dr_grpo --generator vllm --seed 13 \
    --device cuda:0 --vllm-tensor-parallel 4
```

参数含义：

| 参数 | 含义 |
|------|------|
| `--num-generations 4` | 每题生成 G=4 个候选（规范 §13.2 的 G=4） |
| `--batch-size 6` | 每个逻辑 batch 6 组（LP/ODE/PDE 各 2 组） |
| `--max-steps 600` | 600 个 rollout step |
| `--quotas LP=2,ODE=2,PDE=2` | 均衡多任务配额（规范 §9.5） |
| `--loss-type dr_grpo` | Dr. GRPO 目标（`grpo` 是预算对齐的消融） |
| `--device cuda:0` | 训练卡 |
| `--vllm-tensor-parallel 4` | 采样用 4 张卡 |

**如果 vLLM 装不上**，把 `--generator vllm` 换成 `--generator hf`，并把
`--max-steps` 降到 100（HF 采样慢很多）。

### 判据（每 50 步看一次 `runs/grpo/train_log.json`）

```bash
python -c "
import json
log = json.load(open('runs/grpo/train_log.json'))
rows = log['steps'] if isinstance(log, dict) else log
for r in rows[::50]:
    print(r.get('step'), 'acc=', r.get('accepted_groups'),
          'quar=', r.get('quarantined_groups'),
          'rew=', round(r.get('mean_reward', 0), 3),
          'loss=', r.get('loss'), 't=', r.get('step_seconds'))
"
```

**必须满足**（否则停下来找我）：

| 判据 | 期望 | 不满足说明 |
|------|------|-----------|
| `accepted_groups` | ≈ 6 | 配额或隔离逻辑有问题 |
| `quarantined_groups` | 不爆炸（< 10/步） | 验证器把大量候选判成 UNKNOWN |
| `mean_reward` | 0 < r < 1 | 恒为 1.0 = 题目太简单，无梯度信号 |
| `loss` | 非零 | 恒为 0 = 组内方差为零 |

---

## 6. 阶段三：评测 + 导出（约 20 分钟）

```bash
python -m scripts.evaluate \
    --model runs/grpo \
    --data data/dataset --split test \
    --output runs/eval --run-name grpo-seed13 \
    --num-samples 1 --temperature 0.0 --seed 13

python -m scripts.export --data data/dataset --split dev --output exports
```

判据：`runs/eval/` 里出�� `metrics.json` 和 `run_manifest.json`，里面有
per-task 的 PASS / FAIL / UNKNOWN / ERROR 计数和宏平均。

> **注意**：评测要同时跑 SFT-base 和 GRPO 两个模型，才能说明 RL 有没有用。
> 建议再跑一遍：
> ```bash
> python -m scripts.evaluate --model runs/sft_base --data data/dataset --split test \
>     --output runs/eval --run-name sft-base-seed13 --num-samples 1 --temperature 0.0 --seed 13
> ```

---

## 7. 把结果拿回来

需要拿回来的只有几个小文件（模型权重太大，不必下载）：

```bash
# 打成一个包
tar czf nl2mp_results.tar.gz \
    runs/grpo/train_log.json \
    runs/grpo/run_manifest.json \
    runs/grpo/*.jsonl \
    runs/eval/ \
    artifacts/registry.jsonl \
    exports/ \
    2>/dev/null || true

# 下载（在本地 Windows 执行）
scp <用户>@<服务器>:~/nl2mp/nl2mp_results.tar.gz .
```

### 7.1 拿到之后：交付物 C 和 D 会自动填好

C 和 D 的每一个数字都来自服务器产出的文件，所以**不要手抄**。把结果包解压到
项目根目录，然后运行：

```bash
python scripts/build_deliverable_cd.py \
    --eval-dir runs/eval \
    --sft-run sft-base-seed13 \
    --grpo-run grpo-seed13 \
    --sft-log runs/sft/train_log.json \
    --grpo-log runs/grpo/train_log.json
```

它会写出 `docs/deliverable_C_results.md` 和 `docs/deliverable_D_tables.md`。
如果还跑了消融（`--loss-type grpo`），加 `--ablation-run grpo-ablation-seed13`，
消融表也会填上。

---

## 8. 时间预算与降级方案

**2 天（12/8 中午 → 12/9 中午）的现实时间线：**

| 阶段 | 耗时 | 累计 |
|------|------|------|
| 环境 + 自检 | 1h | 1h |
| 数据 | 18s | 1h |
| SFT | 4–6h | 5–7h |
| GRPO 600 步 | 6–10h | 11–17h |
| 评测 + 导出 | 20min | 12–18h |

**串行跑不完 600 步。** 两个选择：

### 方案 A（推荐）：先跑 pilot，保证后天下午有数字

在 SFT 跑完后，**先**跑一个 1.5 小时的 pilot：

```bash
python -m scripts.train_grpo \
    --data data/dataset --split train \
    --model runs/sft_base --output runs/grpo_pilot \
    --num-generations 4 --batch-size 6 --max-steps 60 \
    --quotas LP=2,ODE=2,PDE=2 --loss-type dr_grpo --generator vllm --seed 13 \
    --device cuda:0 --vllm-tensor-parallel 4
```

**pilot 的价值**：确认服务器配置、vLLM 能跑、奖励非平凡、日志格式正确。
first draft 里先放 pilot 的真实数字，完整跑的数字（如果来得及）替换上去。

### 方案 B：直接开完整 600 步，让它在后台跑

```bash
nohup python -m scripts.train_grpo ... > runs/grpo/nohup.log 2>&1 &
tail -f runs/grpo/nohup.log
```

你去做别的事，训练在后台跑。后天晚上看结果。

### 我的建议

**两个同时开**：

- GPU 0：跑完整 600 步（后台）
- GPU 4–7：跑 pilot（前台，能马上看判据）

vLLM 用 `--vllm-tensor-parallel 4` 时要注意 GPU 0 不能同时被 vLLM 占。
最省事的做法是：**先跑 pilot 确认链路，再决定要不要开完整跑**。

---

## 9. 出问题时先看这里

| 症状 | 原因 | 处理 |
|------|------|------|
| `pip install -e .` 报 `README.md` 缺失 | 旧版本仓库 | 重新 clone 最新 commit |
| `RuntimeError: the old log-probabilities are not available` | 旧版本仓库 | 同上（已修复，见 commit） |
| `AttributeError: 'list' object has no attribute 'sum'` | 旧版本仓库 | 同上（已修复） |
| vLLM 起不来 / OOM | 显存不够或版本冲突 | `--generator hf`，或把 `--vllm-tensor-parallel` 降到 2 |
| `mean_reward` 恒为 1.0 | 题目对模型太简单 | 正常，用 `--loss-type grpo` 试试；或记为"任务偏易" |
| `quarantined_groups` 很高 | 验证器大量判 UNKNOWN | 把 `train_log.json` 发我，我查验证器 |
| CUDA OOM | batch 太大 | `--batch-size 2` 或 `--vllm-gpu-memory 0.8` |
| 训练卡 0 显存 | 以为 `--device cuda` 会用多卡 | 不会。训练就是单卡 |

**任何一步的判据不满足，把对应的日志发给我，不要自己改代码。** 那些判据是
我按规范里的验收标准设的，改了会让 first draft 里的数字失去意义。

---

## 10. 一条命令的版本（跑通后的日常使用）

```bash
SEED=13 INSTANCES=200 MAX_STEPS=600 \
BASE_MODEL=Qwen/Qwen2.5-7B-Instruct \
bash scripts/run_all.sh
```

`DRY=1` 可以在没有 GPU 的机器上跑通整条链路（用确定性生成器）。
