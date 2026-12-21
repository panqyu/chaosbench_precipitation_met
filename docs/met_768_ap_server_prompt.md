# 服务器执行指令｜MeT-768 + Fourier AP 微调

> **给管理员**　请把这份 Markdown 原文件交给服务器 Agent，或复制全文（包括代码块），再发一句「请直接按文档执行，实测达标就启动四卡微调，并把中文结果和作业编号发给我」。无需手动选参数、改代码或启动训练。

## 给服务器 Agent

请在获分配的 Linux H20 服务器实际执行以下任务。**先拉取 GitHub main，加载之前的 MeT-768 最优权重，验证单步 FM + Fourier AP，再依次实测双卡和四卡。四卡供数达标、每张卡的稳态显存占用都超过 80% 且训练稳定，就直接启动四卡正式微调。** 不需要等管理员再次确认。保留旧作业、数据和 checkpoint，不覆盖旧目录，不向 GitHub 推送本机补丁、日志或权重。

| 项目 | 本次设置 |
|---|---|
| 模型 | 完整 MeT-768，18 层，16 头，记忆层 6 和 12，133,974,288 个可训练参数 |
| 训练 | 13 帧历史 → 1 帧目标，最终速度头只前向一次。`train_loss = train_fm_loss + 0.05 * train_ap_loss`。关闭训练 Rollout 和深监督 |
| 初始化 | 经核实的原始 MeT-768 基线 `best.ckpt`。将其中的 EMA 权重同时加载到在线网络和 EMA 副本。所有短测与正式训练从同一份源权重独立起步 |
| 优化 | 全参数，AdamW，学习率 `1e-5`，权重衰减 `1e-4`，梯度裁剪 1.0，BF16 混合精度，EMA 0.999，种子 42，有效批量 408 |
| 训练预算 | **最多 20 轮**，每轮验证，连续 6 轮 `val_loss` 未改善则早停。保留 best、每 2 轮的 last 及第 5、10、15、20 轮里程碑 |
| 验证 | 仍用 EMA 的单步速度 MSE 选择最佳 checkpoint。`eval_args.rollout: 12` 仅用于后续预报评估 |

选择 20 轮作为首次试验上限。每轮 127 次更新，最多 2,540 次更新，学习率取基线的十分之一。此预算用来检验已训练模型能否适应新增损失，尚未证实最优。用相同验证窗口、固定验证随机种子和单步速度 MSE 记录微调前基线验证值，保留源模型作对照。AP 改变了训练总损失，跨实验比较时使用相同验证口径。

## 1. 拉取 main 并锁定版本

优先在新目录克隆，避免影响在跑作业。先确定可写工作目录并进入该目录，再在同一个 Bash 环境依次执行。代码要求至少包含提交 `3e7714914abae7c734f563332e23aeeee0161176`，可以使用包含它的新版 main。若未包含，先排查远端或缓存，不能用旧版开训。

```bash
set -euo pipefail
REPO="met-ap-$(date +%Y%m%d-%H%M%S)"
git clone --branch main --single-branch https://github.com/panqyu/chaosbench_precipitation_met.git "$REPO"
cd "$REPO"
```

在仓库根目录执行下方检查。如果已有专用且干净的独立副本，可以在该副本用 `git pull --ff-only origin main` 更新。禁止重置或清理他人的工作区。

```bash
git status --short --branch
git rev-parse HEAD origin/main
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)"
git merge-base --is-ancestor 3e7714914abae7c734f563332e23aeeee0161176 HEAD
test -f configs/met_sevir_768_ap.yaml
nvidia-smi
nvidia-smi topo -m
nproc
free -h
df -h . /dev/shm
```

查看 `docs/h20_sevir.md`、`docs/met_training.md`、`scripts/h20/run768.sh` 和旧作业配置。复用现有 Python 环境、SEVIR 数据及已分配的 GPU。核对 CPU 亲和性、容器的 CPU/RAM 配额、磁盘余量和 NCCL。记录两个不同的设备列表 `GPU2`、`GPU4`，双卡取四卡的子集，遵守调度器的资源限制。以下路径按旧部署查找并修正，克隆目录里的新 `.sevir` 可能为空。

```bash
# BASE 指向旧部署的 SEVIR 根目录。BASE_CFG 指向原来实际训练所用的 YAML。
export BASE="${SEVIR_BASE:?请先找到并设置原部署的 SEVIR_BASE}"
source "$BASE/env/met-sevir/bin/activate"
export BASE_CFG="$BASE/result/configs/met_sevir_768_h20.yaml"
export SOURCE="$BASE/result/runs/met_sevir_768/checkpoints/best.ckpt"
export RUN="$BASE/result/runs/met_ap_ft_$(date +%Y%m%d_%H%M%S)"
test -r "$BASE_CFG"
test -r "$SOURCE"
mkdir -m 750 "$RUN"
git rev-parse HEAD > "$RUN/commit.txt"
df -h "$RUN"
python -m unittest discover -s tests -v 2>&1 | tee "$RUN/tests.log"
```

确认源文件属于可信的 MeT-768 基线，核对历史配置、epoch、global_step、best_val 和输出目录。优先用最佳验证权重，不要选 Looped-DiT、AE、AP 实验、短测权重或任意时间最新的文件。若无 `best.ckpt`，可根据旧日志定位可验证的同一最佳轮次副本。仍无法确定时报告候选并停在开训前。不要随机初始化。

## 2. 固定源权重并生成独立配置

先把选定的可信 checkpoint 快照到新目录，以免旧作业继续写入。检查复制前后哈希一致。所有路径按实际环境修正。使用仓库 `load_config` 解析相对路径后再另存，确保统计量、数据划分、AE 路径对应原始训练。

```bash
cp --reflink=auto "$SOURCE" "$RUN/source.ckpt"
cmp "$SOURCE" "$RUN/source.ckpt"
sha256sum "$RUN/source.ckpt" > "$RUN/source.sha256"
export MET_CONFIG="$RUN/formal_4gpu.local.yaml"
python - <<'PY'
import os, yaml
from pathlib import Path
from met_lfm.config import load_config

run = Path(os.environ["RUN"]).resolve()
base = load_config(os.environ["BASE_CFG"])
cfg = load_config("configs/met_sevir_768_ap.yaml")
m, t = cfg["model_args"], cfg["train_args"]
for key in ("dim", "depth", "num_heads", "memory_layers", "memory_dim", "patch_size"):
    assert base["model_args"][key] == m[key], key
assert m["fourier_ap_weight"] == 0.05 and m["rollout_weight"] == 0
assert base["data_args"]["in_frames"] == 13 and base["data_args"]["out_frames"] == 1
cfg["data_args"] = base["data_args"]
m.update(learning_rate=1e-5, vae_checkpoint_path=base["model_args"]["vae_checkpoint_path"])
t.update(max_epochs=20, patience=6, milestones=[5, 10, 15, 20],
         warm_start_checkpoint=str(run / "source.ckpt"),
         source_sha256=(run / "source.sha256").read_text().split()[0],
         output_dir=str(run / "formal_4gpu"))
cfg["eval_args"]["output_dir"] = str(run / "eval")
with open(os.environ["MET_CONFIG"], "x", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
PY
```

核对 `vil_latent/{storm,random}/{data.zarr,ids.zarr}`、时间戳、归一化统计及 H20 预检依赖的 FlowCast AE。完整划分应为 51,447 个训练窗口、13,710 个验证窗口。发现不一致先处理路径和缓存问题。不要用合成数据完成验收。

## 3. 只在独立副本适配微调入口

**这一节不能跳过。** 提交 `3e77149` 的 `production_config()` 固定校验 300 轮，`run768.sh` 默认指向基线。直接改 YAML 不会自动加载旧权重。现有断点恢复会一并恢复优化器和早停状态。首次微调只载入权重，AdamW、global_step、epoch、早停计数全部重新开始。保留 H20 原有的样本加权、断点完整性检查和原子保存。

在干净的专用副本执行以下补丁。若 main 后续已提供等价能力，检查后使用原生入口。若上下文变化，按同样逻辑适配并保存本地 diff，不要忽略补丁失败。仅从自己可信的训练目录加载完整 Lightning checkpoint。

```bash
cat > "$RUN/finetune.patch" <<'PATCH'
--- a/scripts/h20/train768.py
+++ b/scripts/h20/train768.py
@@ -332,6 +332,7 @@
 def signature_for(cfg, params, ntrain, nval):
     t = cfg["train_args"]
     return dict(schema=1, params=params, train=ntrain, val=nval,
+                **({"source_sha256": t["source_sha256"]} if t.get("source_sha256") else {}),
                 model=cfg["model_args"], data=cfg["data_args"],
                 **{k:t[k] for k in ("seed", "batch_size", "effective_batch", "precision", "gradient_clip_val",
                                     "max_epochs", "patience", "milestones", "checkpoint_interval")})
@@ -343,6 +344,12 @@
     required = dict(max_epochs=300, patience=32, milestones=[100, 200, 300], batch_size=BATCH,
                     effective_batch=EFFECTIVE, checkpoint_interval=2, precision="bf16-mixed", accelerator="gpu")
     model = cfg["model_args"]
+    if t.get("warm_start_checkpoint"):
+        required.update(max_epochs=20, patience=6, milestones=[5, 10, 15, 20])
+        if (not t.get("source_sha256") or model.get("fourier_ap_weight") != 0.05
+                or model.get("rollout_weight", 0) != 0 or float(model["learning_rate"]) != 1e-5
+                or model.get("backbone", "met") != "met" or cfg["data_args"]["out_frames"] != 1):
+            raise ValueError("Invalid MeT AP fine-tuning configuration")
     if (model["dim"] != 768 or model["depth"] != 18 or not model["use_ema"]
             or not all(t[k] == v for k, v in required.items())):
         raise ValueError("Unexpected production training plan")
@@ -427,6 +434,24 @@
         if completed:
             raise RuntimeError("Previous completed epochs found without a checkpoint")
 
+    if resume is None and not cpu and t.get("warm_start_checkpoint"):
+        path = t["warm_start_checkpoint"]
+        source = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
+        original = source["h20"]["signature"]["model"]
+        for key in ("dim", "depth", "num_heads", "patch_size", "memory_layers", "memory_dim"):
+            if original[key] != cfg["model_args"][key]:
+                raise ValueError(f"Wrong baseline architecture: {key}")
+        if (original.get("backbone", "met") != "met" or original.get("fourier_ap_weight", 0)
+                or original.get("rollout_weight", 0)):
+            raise ValueError("Expected the original MeT baseline")
+        ema = {k[4:]: v for k, v in source["state_dict"].items() if k.startswith("ema.")}
+        if not ema or not all(torch.isfinite(v).all() for v in ema.values()):
+            raise ValueError("Missing or invalid source EMA")
+        model.velocity.load_state_dict(ema, strict=True)
+        model.ema.load_state_dict(ema, strict=True)
+        print("AP_WARM_START", rank, path, t["source_sha256"], source["global_step"], flush=True)
+        del ema, source
+
     def loader(dataset, training):
         sampler = WindowBatches(dataset, rank, world, t["seed"], training)
         return DataLoader(dataset, batch_sampler=sampler, num_workers=t["num_workers"],
PATCH
git apply --check "$RUN/finetune.patch"
git apply "$RUN/finetune.patch"
git diff --check
git diff > "$RUN/server_changes.diff"
sha256sum -c "$RUN/source.sha256"
python -m unittest discover -s tests -v 2>&1 | tee "$RUN/tests_after_patch.log"
bash scripts/h20/run768.sh check 2>&1 | tee "$RUN/check.log"
```

检查输出目录为新目录、`resume=null`、首轮为 1。`check` 只验证配置、模型规模和数据，实际加载源权重要在 GPU 运行时检查。双卡、四卡、正式首次运行都必须打印各 rank 的 `AP_WARM_START`，源哈希与快照一致。额外核验首次更新前在线网络和 EMA 与源 EMA 张量逐项一致，初始 global_step 为 0。只有恢复**同一次 AP 微调**时才从该实验目录的最新有效断点恢复完整状态，此时不得再次覆盖为基线。

## 4. 双卡、四卡短测

先确认 `GPU2` 和 `GPU4` 都已设置。顺序执行，双卡退出并释放资源后再测四卡。先运行下列短测，再做下一节的稳态测速。`probe` 在独立临时目录执行 3 次优化器更新和 408 个验证窗口，不保存正式权重。

```bash
for n in 2 4
do
    if [[ "$n" == 2 ]]
    then
        cards="${GPU2:?请设置已分配的两张卡}"
    else
        cards="${GPU4:?请设置已分配的四张卡}"
    fi
    sha256sum -c "$RUN/source.sha256"
    CUDA_VISIBLE_DEVICES="$cards" bash scripts/h20/run768.sh probe 2>&1 | tee "$RUN/probe_${n}gpu.log"
done
```

逐项核对下列结果。若一次短测没有达标，保存日志、排查、调优、单独复测，再继续下一组。不要因双卡资源上限而漏掉四卡实测。

- 使用完整模型和真实 batch。历史 `[B,13,4,48,48]`，目标 `[B,1,4,48,48]`，速度 `[B,4,48,48]`。每个训练微批只有一次主干前向。检查 AP 用同一次预测恢复的 `noise + v_pred`，确认没有第二帧采样、深监督或额外推理。
- 通过 Lightning CSV 或本地诊断钩子核对 FM、原始 AP、加权 AP、总损失和 EMA 验证 MSE。按相同样本口径验证总损失公式，注意 `PlanMeT.training_step` 返回值带有 DDP 微批缩放。取一个真实 batch 确认 AP 对速度头产生非零有限梯度，反向、梯度裁剪、AdamW 更新和 EMA 都生效，参数确实变化。无 NaN、Inf、OOM 或 NCCL 超时。
- 在独立短测目录做一次断点写入、回读和恢复。可用同一 `PlanMeT`、`Storage` 配合 2 × 408 个训练窗口及 408 个验证窗口，在首轮结束用 `PAUSE` 暂停，重启后核对 global_step、EMA、优化器和早停计数延续。不要把 `probe` 的无保存模式当作保存验收，也不要把短测断点移入正式目录。

## 5. 双卡与四卡分别测速、调优

在 `$RUN` 编写并保留本地测速程序，复用仓库 `WindowBatches`、`PlanMeT`、训练数据与 DDP 逻辑。短测的 3 次更新只能检查链路。最终对照按每组 **预热 5 次完整更新，再计时 20 次完整更新**，接近边界时重复两轮。用相同 25 × 408 个真实窗口、相同打乱顺序与随机种子进行可比测试，记录缓存冷热状态。每次从相同源权重重新开始。

| 测量项 | 实测方式 | 记录 |
|---|---|---|
| 纯数据加载 | 按真实 DDP 分片读取 Zarr、解压、归一化、组 batch，消费 CPU batch，不运行模型 | 全局窗口/秒，获取下一批的等待时间 p50/p95 |
| 训练计算对照 | 每个 rank 预先在 GPU 准备对应大小的真实微批，反复训练，每次重新采样时间和噪声 | 吞吐 `S_cached`，毫秒/更新 |
| 真实端到端训练 | 正常 DataLoader、传输到 GPU、前向、反向、DDP 同步、裁剪、AdamW 和 EMA | 吞吐 `S_real`，毫秒/更新，等待时间 p50/p95，逐卡显存及计算利用率 |

- 双卡与四卡统一有效批量 408。默认按 16 个全局微批切分，单卡每个微批 25 或 26 个窗口，双卡累积 8 次、四卡累积 4 次。计时单位为一次 AdamW 更新。计时边界对齐各 rank，训练时在边界同步 CUDA，区间内避免逐步强制同步。全局吞吐取实际总样本数除以最慢 rank 的耗时，排除初始化、验证和写盘。另报实际验证时间。
- 先测原配置，再在配额内逐步测试每个 rank 的 `num_workers`，例如 2、4、8、12。检查 CPU 亲和性、NUMA、Zarr 解压、线程过量、存储带宽和 I/O 等待。优先保留 `pin_memory` 和有 worker 时的 `persistent_workers`，必要时调 `prefetch_factor`。监控 RAM、页缓存、swap、`/dev/shm` 和容器限制，避免换页。选择真实吞吐更高且有内存余量的配置。
- 每秒按 GPU UUID 和本作业 PID 采集 NVML 或 `nvidia-smi` 数据。每卡显存占用率 = 本作业在该卡的实际显存占用 ÷ 该卡总显存。分别报告稳态中位数、峰值、PyTorch allocated/reserved 峰值和 GPU 计算利用率。**双卡、四卡都以每张卡稳态中位数严格大于 80% 为调优目标**，正式四卡必须逐卡达标。不能拿整机平均、其他进程、一次峰值、空张量或无效缓存充数。
- 原入口将 PyTorch 进程显存分配上限设为 0.84，先保持原设定。`batch_size: 26` 是上限，实际微批由 `WindowBatches` 决定。若确需调整批量，只在专用副本联动分片、累积、梯度缩放和预检，验证完整更新仍为 408、尾批 39 个样本无重漏。保留验证和保存余量，不盲目拉高上限。正式入口必须实际复用通过测速的设置并复测。
- **供数比 = `S_real / S_cached`**，按每种卡数各自计算。四卡 ≥ 90% 且未持续等数据视为供数通过。若不足，先定位读取、解压、传输或 CPU 瓶颈并复测。另报 `S_real(4) / S_real(2)` 和扩展效率（加速比 ÷ 2）。若供数通过但扩展异常，检查 NCCL、GPU 互联、绑核及慢 rank。

## 6. 达标立即启动四卡正式微调

确认四卡全部满足以下条件。符合条件就直接执行，无需再等批准。

- [ ] 确认版本、基线来源、权重加载和训练目标。双卡与四卡均已实测，前向、反向、验证及保存恢复均已验证。
- [ ] 四卡供数比 ≥ 90%，无持续数据等待，四张卡各自的稳态显存占用率均 > 80%。没有 OOM、非有限损失、明显换页或通信异常。
- [ ] 选定的四卡参数已写入 `formal_4gpu.local.yaml` 及必要的本机启动脚本，短测限制已移除，全量数据和验证已恢复。保存最终配置、启动命令和代码差异。正式目录无旧断点、无重复作业，资源和磁盘余量充足。

在调度器持久作业或 `tmux` 内进入相同仓库，恢复虚拟环境、`RUN`、`GPU4` 和实测线程设置，执行以下命令。沿用 `run768.sh` 的 DDP 启动方式，不要再外套一层 `torchrun`。

```bash
set -euo pipefail
export MET_CONFIG="$RUN/formal_4gpu.local.yaml"
sha256sum -c "$RUN/source.sha256"
git diff > "$RUN/server_changes.diff"
bash scripts/h20/run768.sh check
CUDA_VISIBLE_DEVICES="${GPU4:?}" bash scripts/h20/run768.sh start 2>&1 | tee -a "$RUN/formal_4gpu.log"
```

在另一个终端设置同一 `MET_CONFIG`，用 `bash scripts/h20/run768.sh status` 检查进度。跟踪到首轮完整验证与 `best.ckpt` 可回读，核对第 1 轮约定的 127 次更新、每卡显存、实际吞吐和损失项。保持作业运行，提供作业号或会话名、日志和查看命令。需要安全暂停时使用同配置的 `pause`，确认断点落盘后方可退出。重启同一任务使用原配置和目录，恢复 AP 自身断点。

未达标时先调整并复测。仍有阻塞则报告具体证据和可行方案，保留目前最快的双卡配置，暂不自行启动双卡长训。不要将短测完成表述为正式训练已启动。

## 7. 用中文回报实测数据

第一行明确写出「四卡已启动并通过首轮验证」「四卡已启动，等待首轮验证」或「尚未启动，阻塞于……」。未测项写明原因，附以下表格，不填估计值冒充实测。

| 指标 | 双卡 | 四卡 |
|---|---|---|
| GPU 编号、每卡微批、累积、workers、预取 | 待测 | 待测 |
| 纯加载窗口/秒，等待 p50/p95（ms） | 待测 | 待测 |
| GPU 驻留对照窗口/秒，毫秒/更新 | 待测 | 待测 |
| 真实训练窗口/秒，毫秒/更新，等待 p50/p95（ms） | 待测 | 待测 |
| 供数比、实际验证耗时 | 待测 | 待测 |
| 每卡显存中位数和峰值、GPU 计算利用率 | 待测 | 待测 |
| CPU、RAM、共享内存、swap、磁盘读取与 I/O 等待 | 待测 | 待测 |

附提交号、源 checkpoint 路径与 SHA-256、原轮次、初始化核验、FM/AP/总损失、验证 MSE、加速比和开训判定。列出最终 YAML、测速程序、补丁、结果表、日志、checkpoint 目录和恢复命令。训练结束后如仍在执行任务，补报最佳轮次、最佳验证值、停止原因和实际耗时。
