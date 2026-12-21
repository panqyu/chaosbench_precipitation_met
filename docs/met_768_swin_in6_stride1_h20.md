# H20 训练单 02｜Pure Swin-MeT-768 · in6 全分辨率 PatchEmbed

> **请管理员或服务器 Agent 提交一组从零训练。** 保留 AE 输出的完整 48×48 网格。短测通过后直接开训，回传作业号和日志，跟踪至早停或第 300 轮。若四卡正用于 in13 微调，请排队或另用独占资源。两项任务不共享代码副本、日志或权重。

## 本次跑什么

| 项目 | 设定与验收值 |
|---|---|
| 空间步幅 | 这版 `met_lfm/model.py` 用非重叠分块和 Linear 实现 PatchEmbed。分块步幅等于 `model_args.patch_size`，因此设 **`patch_size=1`**。保持 AE 和 `latent_size=48` 不变，无需增加 `patch_stride` 字段 |
| 张量 | 每帧 `[4,48,48] → [2304,768]`，位置嵌入 `[1,1,2304,768]`，输入投影 `4→768`，速度头 `768→4`，输出 `[B,4,48,48]`。每帧 token 数为原来的 4 倍。可训练参数 **135,277,572** |
| 时间对齐 | `in_frames=6`、`window_start_offset=7`、`out_frames=1`。原窗口从 0 计数，用帧 7–12 预测帧 13。`data_args.stride` 仍为 storm 4、random 12。脚本逐一核对训练和验证窗口的目标时刻 |
| 对照变量 | 保持 in6 单步固定窗口基线。18 层、16 头，窗口 8，交替移位 0/4，第 6、12 层接 512 维 GRU。关闭训练 rollout、频域辅助损失。无预训练权重，不加载 in13 或 in6 的旧断点 |
| 优化 | 单步 FM 速度 MSE，`fm_sigma=0.01`。AdamW 学习率 1e-4、权重衰减 0.01、DropPath 0→0.2、裁剪 1.0、EMA 0.999、BF16、种子 42。沿用原 in6 预算，最多 300 轮，连续 32 轮无改善早停 |
| 批次和选点 | 每轮 51,447 个训练窗口，126×408+39，共 127 次更新。四卡训练把 408 拆为 32 份，每卡累积 8 次，微批为 12/13 个窗口，尾批全部保留。验证沿用原 16 份分片，13,710 个窗口。按 EMA 单步 `val_loss` 最小值保存 `best.ckpt` |

**为什么附补丁**　原 H20 代码把输入长度和参数量写死为 13 和 133,974,288，且没有窗口偏移。只改 YAML 会在预检失败或造成目标时刻错位。本单的补丁仅用于新实验副本，同步调整模型检查、采样和梯度累积。后续评估请保留本次代码和 YAML，继续用偏移 7。

## 1. 准备独立目录，只执行一次

将收到的 **Markdown 原文件** 保存在 H20，在文件所在目录打开 Bash。下列命令从文末自动提取作业脚本和补丁，无需另收代码。文件若被改名，请同步修改 `DOC`。默认沿用上次 H20 的目录和虚拟环境。若挂载改变，先导出实际 `SEVIR_BASE`、`REPO`，若环境路径也改变，请同步替换本单中虚拟环境的激活路径。

```bash
set -euo pipefail
DOC="$(realpath met_768_swin_in6_stride1_h20.md)"
export SEVIR_BASE="$(realpath "${SEVIR_BASE:-/data3/h20_docker_train}")"
OLD="$SEVIR_BASE/result/runs/swin_resume.vsYacGnX"
REPO="${REPO:-$OLD/code}"
REV=d0595a7c79ca31513a12c95200e16d143a38dcb7
git -C "$REPO" cat-file -e "$REV^{commit}"
test -f "$SEVIR_BASE/env/met-sevir/bin/activate"
df -h "$SEVIR_BASE/result/runs"
RUN="$(mktemp -d "$SEVIR_BASE/result/runs/swin_in6_stride1.XXXXXXXX")"
export RUN
echo "RUN=$RUN"
printf '%s\n' "$REV" > "$RUN/commit.txt"
mkdir "$RUN/code"
git -C "$REPO" -c core.autocrlf=false archive "$REV" met_lfm configs assets scripts/h20 tests eval.py |
  tar -xf - -C "$RUN/code"
tr -d '\r' < "$DOC" > "$RUN/task.md"
awk '/^```diff$/{p=1;next} /^```$/{p=0} p' "$RUN/task.md" > "$RUN/job.diff"
awk '/^#!\/usr\/bin\/env bash$/{p=1} /^```$/{p=0} p' "$RUN/task.md" > "$RUN/job.sh"
test -s "$RUN/job.sh"
bash -n "$RUN/job.sh"
cd "$RUN/code"
recompute=${RECOMPUTE:-4}
[[ "$recompute" =~ ^([0-9]|1[0-2])$ ]]
sed -i "s/torch.is_grad_enabled() and layer <= 4:/torch.is_grad_enabled() and layer <= $recompute:/" "$RUN/job.diff"
echo "History blocks recomputed: $recompute"
GIT_CEILING_DIRECTORIES="$RUN" git apply --check "$RUN/job.diff"
GIT_CEILING_DIRECTORIES="$RUN" git apply "$RUN/job.diff"
sha256sum met_lfm/*.py scripts/h20/{train768.py,run768.sh} assets/sevir/*.json > "$RUN/code.sha256"
printf 'export RUN=%q SEVIR_BASE=%q\n' "$RUN" "$SEVIR_BASE" > "$RUN/env.sh"
```

这里从上次 H20 记录的 Git 提交导出干净副本，再加入正则化和本任务所需的改动。若原代码目录没有 Git 对象，可将 `REPO` 指向含该提交的本机仓库，或另行克隆 `https://github.com/panqyu/chaosbench_precipitation_met.git`。保留原仓库及其未提交改动。补丁不匹配时先核对提交和 Markdown 原文。

## 2. 提交并确认开训

默认沿用 **单机 4 张 H20**，参考 32 个 CPU 核、192 GiB 内存、32 GiB 共享内存，建议预留 24 GiB 磁盘。按实际配额选择 2、4 或 8 张卡。每节点只启一个脚本，保留已分配的 `CUDA_VISIBLE_DEVICES`，启动器内部拉起 DDP。只选一种提交方式，不使用 H100 的队列、路径或卡号。

**已获配独占 GPU 的持久服务器**可沿用上次后台运行方式。在分配内确认卡号，若环境未设置可见卡，由管理员先导出实际获配的编号。不要用登录节点运行训练。

```bash
echo "GPUs=${CUDA_VISIBLE_DEVICES:?请先确认获配的 GPU}"
nohup bash "$RUN/job.sh" new > "$RUN/scheduler.log" 2>&1 < /dev/null &
echo "$!" | tee "$RUN/pid.txt"
tail -f "$RUN/scheduler.log"
```

**如使用 Slurm**，补齐现场的分区、账户和时限后执行以下命令。其他调度平台请提交等价的单副本作业，传入 `RUN` 和 `SEVIR_BASE`，并挂载对应目录。

```bash
sbatch --parsable --export=ALL --chdir="$RUN/code" --job-name=swin6-p1 \
  --nodes=1 --ntasks=1 --gres=gpu:4 --cpus-per-task=32 --mem=192G \
  --output="$RUN/scheduler-%j.log" "$RUN/job.sh" new | tee "$RUN/job-id.txt"
```

提交后立即回报作业号或 PID、排队或运行状态、`RUN` 绝对路径和调度日志。确认实际出现 `train/events.jsonl` 的 `start` 和 `progress` 才算开训。`probe.*` 是短测目录，里面的记录与正式训练分开。

- **短测**会执行 1,224 个训练窗口和 408 个单步验证窗口。应有 3 次更新，损失有限，逐卡检查 `H20_MEMORY`。保留原启动器的显存检查。双卡或四卡的短测中，每卡占用须超过 80%，分配器上限为 84%。若提示 `Check GPU memory target`，请查看各卡 `pct` 与 `basis`，区分显存占用偏低和 OOM。
- **资源**按每卡的实际峰值、GPU 忙碌率、数据等待和吞吐调优。默认每 rank 4 个 worker，首轮检查 `/dev/shm`、主机内存和 I/O，必要时在首次开训前用 `WORKERS` 对比 2、4、8。空间 token 增加后，训练对前 4 个历史空间块做激活重计算。若训练阶段 OOM，可在重试第 1 节前增大 `RECOMPUTE`，占用偏低时减小，范围 0–12，每次调整 1 层。出现 NCCL 错误、非有限值或数据不符时，保留日志，排查后复测。保持窗口、预测长度和有效批量。
- **首轮**核对 `next_epoch=1`、初始 `global_step=0`、首轮结束 `global_step=127`，回传首轮训练及验证损失、`train_s`、`val_s`、每卡显存峰值和 `best.ckpt` 路径。结束时回传最佳轮次、最低单步验证损失、停止原因与 `last.ckpt`，最后步数应为实际轮数乘 127。每 2 轮及停止时更新 last，到达 100、200、300 轮时另存快照。不上传数据、日志原件或权重，不修改原进度分支。

## 3. 暂停与恢复

新终端先用实际目录执行 `source /实际运行目录/env.sh`，再执行下方命令。需要暂停时，用 `pause` 替换 `status`，等待本轮验证、写盘并退出。

```bash
cd "$RUN/code"
source "$SEVIR_BASE/env/met-sevir/bin/activate"
export MET_CONFIG="$RUN/train.yaml"
bash scripts/h20/run768.sh status
```

恢复前确认原进程已退出，核对 `train/events.jsonl` 与 `train/checkpoints/`。按第 2 节的原方式重提，将参数 `new` 改为 `resume`，后台模式改用新日志名。复用本次 `RUN` 和配置，自动恢复本目录中轮次最高的完整断点，包括优化器和 EMA。若尚无正式断点，保留失败记录，查明原因后从第 1 节另建目录重试。不要重复提交已完成的作业。

## 附录 A · 自动执行的作业脚本

第 1 节生成 `job.sh`。请保留以下代码块的原始格式，勿单独拷贝执行。

```bash
#!/usr/bin/env bash
set -euo pipefail
: "${RUN:?}" "${SEVIR_BASE:?}" "${CUDA_VISIBLE_DEVICES:?}"
cd "$RUN/code"
source "$SEVIR_BASE/env/met-sevir/bin/activate"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" MET_CONFIG="$RUN/train.yaml"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLOSC_NTHREADS=1
export MODE="${1:?new or resume}"
[[ "$MODE" == new || "$MODE" == resume ]]
exec 8>"$RUN/job.lock"
flock -n 8 || exit 1
sha256sum -c "$RUN/code.sha256"
nproc
free -h
df -h "$RUN" /dev/shm
nvidia-smi --query-gpu=uuid,name,memory.total --format=csv
python - <<'PY'
import torch
n = torch.cuda.device_count()
assert n in (2, 4, 8) and all("H20" in torch.cuda.get_device_name(i) for i in range(n))
print("H20 GPUs", n)
PY

if [[ "$MODE" == new ]]; then
  test ! -e "$RUN/train/events.jsonl"
  test ! -d "$RUN/train/checkpoints"
  python -u - <<'PY' 2>&1 | tee "$RUN/prepare.log"
import os
from pathlib import Path
import torch, yaml
from met_lfm.config import load_config
from scripts.h20.train768 import PlanMeT, production_config

run, base, path = [Path(os.environ[k]) for k in ("RUN", "SEVIR_BASE", "MET_CONFIG")]
cfg = load_config("configs/met_sevir_768_swin.yaml")
m, d, t = cfg["model_args"], cfg["data_args"], cfg["train_args"]
m.update(weight_decay=0.01, drop_path_rate=0.2,
         vae_checkpoint_path=str(base / "model/flowcast/ae_early_stopping_model.pt"))
d.update(zarr_root=str(base / "result/sevir-data-zarr"))
t.update(output_dir=str(run / "train"), num_workers=int(os.getenv("WORKERS", "4")))
cfg["eval_args"]["output_dir"] = str(run / "eval")
from met_lfm.data import build_dataset
from scripts.h20.train768 import WindowBatches, accumulation
m.update(patch_size=1)
d.update(in_frames=6, window_start_offset=7, out_frames=1)
t.update(batch_size=13)
for split, count in (("train", 51447), ("val", 13710)):
    old = build_dataset(dict(d, in_frames=13, window_start_offset=0), split, latents=True)
    ds = build_dataset(d, split, latents=True)
    assert len(old) == len(ds) == count
    assert all(a[:3] == b[:3] and a[3] + 7 == b[3] for a, b in zip(old.windows, ds.windows))
    world = torch.cuda.device_count()
    ranks = [WindowBatches(ds, i, world, 42, split == "train") for i in range(world)]
    groups = list(zip(*ranks, strict=True))
    assert len(groups) == len(ranks[0])
    assert sorted(i for row in groups for batch in row for i in batch) == list(range(count))
    if split == "train":
        n = accumulation(world)
        sizes = [sum(len(b) for row in groups[j:j+n] for b in row) for j in range(0, len(groups), n)]
        assert sizes == [408] * 126 + [39]
    print(split, count, "windows aligned and covered")
path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
cfg = production_config(path)
with torch.device("meta"):
    net = PlanMeT(cfg["model_args"], cfg["data_args"]).velocity
assert sum(p.numel() for p in net.parameters()) == 135277572
assert net.patch_grid == 48 and net.spatial_embed.shape[2] == 2304
assert (net.patch_embed.in_features, net.velocity_head[-1].out_features) == (4, 4)
assert [b.shift_size for b in net.blocks] == [0, 4] * 9 and net.blocks[-1].drop_path == 0.2
print(path, "grid", net.patch_grid, "tokens", net.spatial_embed.shape, "layers", len(net.blocks))
PY
  sha256sum "$MET_CONFIG" > "$RUN/config.sha256"
fi

sha256sum -c "$RUN/config.sha256"
bash scripts/h20/run768.sh check 2>&1 | tee -a "$RUN/check.log"
python - <<'PY'
import json, os
from pathlib import Path
run = Path(os.environ["RUN"])
rows = (run / "check.log").read_text().splitlines()
p = json.loads(next(s for s in reversed(rows) if s.startswith('{"params":')))
assert (p["params"], p["train"], p["val"], p["steps_per_epoch"], p["tail"]) == (135277572, 51447, 13710, 127, 39)
assert Path(p["output"]) == run / "train"
if os.environ["MODE"] == "new":
    assert p["resume"] is None and p["next_epoch"] == 1
else:
    assert p["resume"] and Path(p["resume"]).parent == run / "train/checkpoints"
    assert 1 < p["next_epoch"] <= 300
PY

if [[ "$MODE" == new ]]; then
  bash scripts/h20/run768.sh probe 2>&1 | tee -a "$RUN/probe.log"
  python - <<'PY'
import json, math, os
from pathlib import Path
run = Path(os.environ["RUN"])
log = max((run / "train").glob("probe.*/events.jsonl"), key=lambda p: p.stat().st_mtime_ns)
row = json.loads(log.read_text().splitlines()[-1])
assert row["event"] == "epoch" and row["global_step"] == 3 and not row["saved"]
assert all(math.isfinite(row[k]) for k in ("train_loss", "val_loss"))
print("probe OK", log)
PY
fi
bash scripts/h20/run768.sh start 2>&1 | tee -a "$RUN/train.log"
tail -n 1 "$RUN/train/events.jsonl"
```

## 附录 B · 独立副本补丁

```diff
--- a/met_lfm/model.py
+++ b/met_lfm/model.py
@@ -27,6 +27,8 @@
     """Pre-normalized ViT block with attention confined to one frame."""

-    def __init__(self, dim: int, num_heads: int, grid: int = 0, window_size: int = 0, shift_size: int = 0):
+    def __init__(self, dim: int, num_heads: int, grid: int = 0, window_size: int = 0,
+                 shift_size: int = 0, drop_path: float = 0.0):
         super().__init__()
+        self.drop_path = drop_path
         self.num_heads = num_heads
         self.head_dim = dim // num_heads
@@ -65,5 +67,13 @@
         return spatial.transpose(1, 2).reshape_as(tokens)

-    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
+    def _drop_path(self, branch: torch.Tensor, frames: int) -> torch.Tensor:
+        if not self.training or not self.drop_path:
+            return branch
+        # Flattened [B*T, N, C]. Share one draw across a sample's frames and patches.
+        keep = 1.0 - self.drop_path
+        mask = branch.new_empty((branch.shape[0] // frames, 1, 1, 1)).bernoulli_(keep)
+        return (branch.unflatten(0, (-1, frames)) * mask.div_(keep)).flatten(0, 1)
+
+    def forward(self, tokens: torch.Tensor, frames: int = 1) -> torch.Tensor:
         norm = self.attention_norm(tokens)
         if self.window_size:
@@ -76,6 +86,6 @@
         else:
             spatial = self._attend(norm, tokens.shape[1])
-        tokens = tokens + self.attention_out(spatial)
-        return tokens + self.mlp(tokens)
+        tokens = tokens + self._drop_path(self.attention_out(spatial), frames)
+        return tokens + self._drop_path(self.mlp(tokens), frames)


@@ -118,6 +128,9 @@
         window_size: int = 0,
         shift_size: int = 0,
+        drop_path_rate: float = 0.0,
     ):
         super().__init__()
+        if not 0 <= drop_path_rate < 1:
+            raise ValueError("drop_path_rate must be in [0, 1).")
         if min(in_frames, latent_size, patch_size, dim, depth, num_heads, memory_dim) < 1:
             raise ValueError("Frame count and MeT dimensions must be positive.")
@@ -154,5 +167,6 @@
         self.flow_embed = nn.Sequential(nn.Linear(2 * half, dim), nn.SiLU(), nn.Linear(dim, dim))
         self.blocks = nn.ModuleList(
-            SpatialBlock(dim, num_heads, self.patch_grid, window_size, shift_size if i % 2 else 0)
+            SpatialBlock(dim, num_heads, self.patch_grid, window_size, shift_size if i % 2 else 0,
+                         drop_path=drop_path_rate * (i / max(1, depth - 1)))
             for i in range(depth)
         )
@@ -175,5 +189,9 @@
         states = []
         for layer, spatial in enumerate(self.blocks, start=1):
-            tokens = spatial(tokens.flatten(0, 1)).reshape_as(tokens)
+            if prefix is None and torch.is_grad_enabled() and layer <= 4:
+                tokens = checkpoint(spatial, tokens.flatten(0, 1), frames=tokens.shape[1],
+                                    use_reentrant=False).reshape_as(tokens)
+            else:
+                tokens = spatial(tokens.flatten(0, 1), frames=tokens.shape[1]).reshape_as(tokens)
             key = str(layer)
             if key in self.memory:
@@ -257,4 +275,5 @@
                 window_size=model_args.get("window_size", 0),
                 shift_size=model_args.get("shift_size", 0),
+                drop_path_rate=float(model_args.get("drop_path_rate", 0.0)),
             )
         elif backbone == "looped_dit":
--- a/met_lfm/data.py
+++ b/met_lfm/data.py
@@ -43,4 +43,7 @@
             raise ValueError("A SEVIR window needs positive context and forecast lengths totaling at most 49")

+        start_offset = data_args.get("window_start_offset", 0)
+        if type(start_offset) is not int or not 0 <= start_offset <= 49 - self.window_size:
+            raise ValueError("Invalid start offset")
         train_before = date.fromisoformat(str(data_args.get("date_train_before", "2019-01-01")))
         val_before = date.fromisoformat(str(data_args.get("date_val_before", "2019-06-01")))
@@ -112,5 +115,5 @@
             self.windows.extend(
                 (event_type, event_id, index, start)
-                for start in range(0, 50 - self.window_size, stride)
+                for start in range(start_offset, 50 - self.window_size, stride)
             )
         self.num_events = len(events)
--- a/scripts/h20/train768.py
+++ b/scripts/h20/train768.py
@@ -21,12 +21,12 @@
 from met_lfm.model import MeTLFM

-WORLDS = (2, 4, 6, 8)
-N_TRAIN, N_VAL, PARAMS = 51447, 13710, 133974288
+WORLDS = (2, 4, 8)
+N_TRAIN, N_VAL, PARAMS = 51447, 13710, 135277572
 N_TRAIN_12 = 46411
-BATCH, EFFECTIVE = 26, 408
+BATCH, EFFECTIVE = 13, 408


 def shard_count(world):
-    return 18 if world == 6 else 16
+    return 32


@@ -60,7 +60,7 @@
         # Lightning calls sampler.set_epoch on the wrapped sampler.
         order = DistributedSampler(dataset, num_replicas=1, rank=0, seed=seed, shuffle=shuffle)
-        super().__init__(order, BATCH, False)
+        super().__init__(order, BATCH if shuffle else 26, False)
         self.rank, self.world = rank, world
-        self.shards = shard_count(world)
+        self.shards = shard_count(world) if shuffle else 16
         self.count = len(dataset)
         self.groups = math.ceil(self.count / EFFECTIVE)
@@ -69,5 +69,5 @@

     def __len__(self):
-        return self.groups * accumulation(self.world)
+        return self.groups * (self.shards // self.world)

     def __iter__(self):
@@ -342,4 +342,10 @@
     cfg = load_config(path)
     t = cfg["train_args"]
+    data, m = cfg["data_args"], cfg["model_args"]
+    if ((data["in_frames"], data.get("window_start_offset"), data["out_frames"]) != (6, 7, 1)
+            or (m["latent_size"], m["patch_size"], m["window_size"], m["shift_size"]) != (48, 1, 8, 4)
+            or any(t.get(k) for k in ("resume_from_checkpoint", "swin_resume_checkpoint", "warm_start_checkpoint"))
+            or rollout_schedule(m)[0] or m.get("rollout_weight") or m.get("fourier_ap_weight")):
+        raise ValueError("Expected single-step in6 patch_size=1 from scratch")
     required = dict(max_epochs=300, patience=32, milestones=[100, 200, 300], batch_size=BATCH,
                     effective_batch=EFFECTIVE, checkpoint_interval=2, precision="bf16-mixed", accelerator="gpu")
@@ -378,5 +384,5 @@
         for i in (0, len(ds)//2, len(ds)-1):
             x, y = (torch.from_numpy(a) for a in ds[i])
-            assert x.shape == (13,4,48,48) and y.shape == (frames,4,48,48)
+            assert x.shape == (model.in_frames,4,48,48) and y.shape == (frames,4,48,48)
             assert torch.isfinite(x).all() and torch.isfinite(y).all()
     out = Path(cfg["train_args"]["output_dir"])
@@ -427,5 +433,5 @@
     params = sum(p.numel() for p in model.parameters() if p.requires_grad)
     if not cpu and params != PARAMS:
-        raise ValueError("Expected 134M architecture")
+        raise ValueError("Expected 135277572 parameters")
     sig = signature_for(cfg, params, len(train), len(val))
     (out / "checkpoints").mkdir(parents=True, exist_ok=True)
```
