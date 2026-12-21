# H20 训练单 01｜Pure Swin-MeT-768 · in13 随机 rollout 微调 100 轮

> **请管理员或服务器 Agent 实际提交这一个作业。** 先核验原单步模型，用最佳 EMA 新开 100 轮微调。短测通过后直接开训，先回传作业号和日志，再跟踪至第 100 轮。若和另一项实验共用一组卡，本项优先。不要暂停其他作业或覆盖原训练目录。

## 本次跑什么

| 项目 | 设定与验收值 |
|---|---|
| 起点 | 原 H20 正则化续训的 `best.ckpt`。只用 EMA 同时初始化在线网络和 EMA，AdamW、早停计数与步数从零开始。首次日志应有 `MeT warm start from baseline EMA`、`next_epoch=1`、`global_step=0` |
| 模型 | SEVIR VIL，13 帧历史，偏移 0。AE latent 为 4×48×48，`patch_size=2`，24×24 token。18 层、16 头，窗口 8，交替移位 0/4，第 6、12 层接 512 维 GRU。共 133,974,288 个可训练参数 |
| 训练 | 微批内各卡共享 K，取 1、2、3、4、6、9、12，概率依次为 40%、20%、15%、10%、5%、5%、5%。在线网络无梯度生成前 K−1 帧，每帧 10 步 Euler。仅在第 K 帧反传速度 MSE。历史只回填预测，`out_frames=1`，训练窗口需提供未来 12 帧 |
| 优化 | 沿用 Swin rollout 的 AdamW 学习率 5e-5、权重衰减 0.01、DropPath 0→0.2、裁剪 1.0、EMA 0.999、BF16、种子 42。关闭额外损失。四卡每次完整更新分 16 个 25/26 窗口的微批，每卡累积 4 次 |
| 进度 | 46,411 个训练窗口，每轮 113×408+307，合计 114 次更新。`max_epochs=patience=100`，最终 `global_step=11400`。每 2 轮更新 last，每 5 轮独立保存 |
| 选点 | 每轮用 EMA 计算 13,710 个单步窗口的 `val_loss`，另在 12,620 个完整窗口逐时效计算速度 MSE。12 项等权平均得到 `val_rollout_mse`，按最小值保存 `best.ckpt`。本单不启动像素评估 |

**源权重依据**　2026-12-18 的 H20 Test200 记录显示，原实验在 E226 暂停，当时最佳为 **E212**，26,924 步，`val_loss=0.2609347105026245`。准备命令优先复制同一实验的最佳文件。若它已更新，需由同目录的训练日志证实是更优的后续轮次。原件缺失时只接受下方已知哈希的 Test200 固定副本。不要加载旧 `last.ckpt`、E85、in6、其他模型或已微调的权重。H100 的 `from77` 清单用于恢复另一项实验，不能直接提交到这里。

## 1. 准备独立目录，只执行一次

将收到的 **Markdown 原文件** 保存在 H20，在文件所在目录打开 Bash。下列命令从文末自动提取作业脚本和补丁，无需另收代码。文件若被改名，请同步修改 `DOC`。默认沿用上次 H20 的目录和虚拟环境。若挂载改变，先导出实际 `SEVIR_BASE`、`REPO`，若环境路径也改变，请同步替换本单中虚拟环境的激活路径。

```bash
set -euo pipefail
DOC="$(realpath met_768_swin_in13_rollout100_h20.md)"
export SEVIR_BASE="$(realpath "${SEVIR_BASE:-/data3/h20_docker_train}")"
OLD="$SEVIR_BASE/result/runs/swin_resume.vsYacGnX"
REPO="${REPO:-$OLD/code}"
REV=d0595a7c79ca31513a12c95200e16d143a38dcb7
git -C "$REPO" cat-file -e "$REV^{commit}"
test -f "$SEVIR_BASE/env/met-sevir/bin/activate"
df -h "$SEVIR_BASE/result/runs"
RUN="$(mktemp -d "$SEVIR_BASE/result/runs/swin_in13_rollout100.XXXXXXXX")"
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
recompute=${RECOMPUTE:-1}
[[ "$recompute" =~ ^([0-9]|1[0-2])$ ]]
sed -i "s/torch.is_grad_enabled() and layer <= 1:/torch.is_grad_enabled() and layer <= $recompute:/" "$RUN/job.diff"
echo "History blocks recomputed: $recompute"
GIT_CEILING_DIRECTORIES="$RUN" git apply --check "$RUN/job.diff"
GIT_CEILING_DIRECTORIES="$RUN" git apply "$RUN/job.diff"
SRC="$OLD/train/checkpoints/best.ckpt"
if [[ ! -s "$SRC" ]]; then
  SRC="$SEVIR_BASE/result/outputs/met_sevir_768_swin/test200.swdScb6e/best.ckpt"
fi
test -s "$SRC"
mkdir "$RUN/source"
realpath "$SRC" > "$RUN/source/path.txt"
cp --reflink=auto "$SRC" "$RUN/source/best.ckpt"
sha256sum "$RUN/source/best.ckpt" > "$RUN/source.sha256"
sha256sum met_lfm/*.py scripts/h20/{train768.py,run768.sh} assets/sevir/*.json > "$RUN/code.sha256"
printf 'export RUN=%q SEVIR_BASE=%q\n' "$RUN" "$SEVIR_BASE" > "$RUN/env.sh"
```

这里从上次 H20 记录的 Git 提交导出干净副本，再加入正则化和本任务所需的改动。若原代码目录没有 Git 对象，可将 `REPO` 指向含该提交的本机仓库，或另行克隆 `https://github.com/panqyu/chaosbench_precipitation_met.git`。保留原仓库及其未提交改动。补丁不匹配时先核对提交和 Markdown 原文。

## 2. 提交并确认开训

默认沿用 **单机 4 张 H20**，参考 32 个 CPU 核、192 GiB 内存、32 GiB 共享内存，建议预留 60 GiB 磁盘。按实际配额选择 2、4 或 8 张卡。每节点只启一个脚本，保留已分配的 `CUDA_VISIBLE_DEVICES`，启动器内部拉起 DDP。只选一种提交方式，不使用 H100 的队列、路径或卡号。

**已获配独占 GPU 的持久服务器**可沿用上次后台运行方式。在分配内确认卡号，若环境未设置可见卡，由管理员先导出实际获配的编号。不要用登录节点运行训练。

```bash
echo "GPUs=${CUDA_VISIBLE_DEVICES:?请先确认获配的 GPU}"
nohup bash "$RUN/job.sh" new > "$RUN/scheduler.log" 2>&1 < /dev/null &
echo "$!" | tee "$RUN/pid.txt"
tail -f "$RUN/scheduler.log"
```

**如使用 Slurm**，补齐现场的分区、账户和时限后执行以下命令。其他调度平台请提交等价的单副本作业，传入 `RUN` 和 `SEVIR_BASE`，并挂载对应目录。

```bash
sbatch --parsable --export=ALL --chdir="$RUN/code" --job-name=swin13-ro100 \
  --nodes=1 --ntasks=1 --gres=gpu:4 --cpus-per-task=32 --mem=192G \
  --output="$RUN/scheduler-%j.log" "$RUN/job.sh" new | tee "$RUN/job-id.txt"
```

提交后立即回报作业号或 PID、排队或运行状态、`RUN` 绝对路径和调度日志。确认实际出现 `train/events.jsonl` 的 `start` 和 `progress` 才算开训。`probe.*` 是短测目录，里面的记录与正式训练分开。

- **短测**会执行 1,224 个训练窗口和 408 个单步验证窗口，另做 42 个窗口的 12 步验证。应有 3 次更新，损失有限，逐卡检查 `H20_MEMORY`。保留原启动器的显存检查。双卡或四卡的短测中，每卡占用须超过 80%，分配器上限为 84%。若提示 `Check GPU memory target`，请查看各卡 `pct` 与 `basis`，区分显存占用偏低和 OOM。
- **资源**按每卡的实际峰值、GPU 忙碌率、数据等待和吞吐调优。默认每 rank 4 个 worker，首轮检查 `/dev/shm`、主机内存和 I/O，必要时在首次开训前用 `WORKERS` 对比 2、4、8。训练对首个历史空间块做激活重计算。若训练阶段 OOM，可在重试第 1 节前增大 `RECOMPUTE`，占用偏低时减小，范围 0–12，每次调整 1 层。出现 NCCL 错误、非有限值或数据不符时，保留日志，排查后复测。保持窗口、预测长度和有效批量。
- **首轮**核对 `global_step=114`、`val_rollout_mse` 和 `val_vpred_by_step` 的 12 项均值一致，回传首轮训练及验证损失、`train_s`、`val_s`、每卡显存峰值和 `best.ckpt` 路径。另报 `prepare.log` 中的源权重路径、哈希、轮次。结束时核验 E100、11,400 步、`epoch_100.ckpt`、`last.ckpt`，回传最佳轮次、12 步均值和逐时效损失。不上传数据、日志原件或权重，不修改原进度分支。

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
  sha256sum -c "$RUN/source.sha256"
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
import json
from scripts.h20.train768 import check_state
src = run / "source/best.ckpt"
ck = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
h = ck["h20"]
sig = h["signature"]
sm, sd = sig["model"], sig["data"]
assert sig["params"] == 133974288 and (sig["train"], sig["val"]) == (51447, 13710)
assert not any(sm.get(k) for k in ("rollout_mode", "rollout_weight", "fourier_ap_weight"))
assert sm.get("backbone", "met") == "met" and sd.get("window_start_offset", 0) == 0
for k in m.keys() - {"vae_checkpoint_path"}:
    assert sm[k] == m[k], k
for k in ("in_frames", "out_frames", "stride", "latent_store", "date_train_before", "date_val_before"):
    assert sd[k] == d[k], k
e = h["epoch"]
assert h["wait_count"] == 0 and ck["global_step"] == e * 127 and ck["epoch"] + 1 == e
digest = (run / "source.sha256").read_text().split()[0]
original = Path((run / "source/path.txt").read_text().strip())
if digest == "753fc1b93ad8eba6f510eea973f6424b33eb4fcce91065eab874518a798dde1c":
    assert e == 212 and ck["global_step"] == 26924
else:
    log = base / "result/runs/swin_resume.vsYacGnX/train/events.jsonl"
    assert original == (log.parent / "checkpoints/best.ckpt").resolve()
    assert e > 212 and h["best_val"] < 0.2609347105026245
    rows = [json.loads(s) for s in log.read_text().splitlines() if s.strip()]
    assert any(r["event"] == "epoch" and r["epoch"] == e and "best.ckpt" in r["saved"]
               and r["best_val"] == h["best_val"] and r["global_step"] == e * 127 for r in rows)
check_state(src, sig, epoch=e, scan=True)
print("SOURCE", original, digest, "epoch", e, "step", ck["global_step"], "val_loss", h["best_val"])
m.update(learning_rate=5e-5, rollout_mode="stochastic", rollout_steps=[1, 2, 3, 4, 6, 9, 12],
         rollout_probs=[0.40, 0.20, 0.15, 0.10, 0.05, 0.05, 0.05],
         rollout_supervision="final_only", rollout_stop_gradient=True)
d.update(window_start_offset=0)
t.update(warm_start_checkpoint=str(src), max_epochs=100, patience=100,
         milestones=list(range(5, 101, 5)), monitor_metric="val_rollout_mse")
path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
cfg = production_config(path)
with torch.device("meta"):
    net = PlanMeT(cfg["model_args"], cfg["data_args"]).velocity
assert sum(p.numel() for p in net.parameters()) == 133974288
assert net.patch_grid == 24 and net.spatial_embed.shape[2] == 576
assert (net.patch_embed.in_features, net.velocity_head[-1].out_features) == (16, 16)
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
assert (p["params"], p["train"], p["val"], p["steps_per_epoch"], p["tail"]) == (133974288, 46411, 13710, 114, 307)
assert Path(p["output"]) == run / "train"
if os.environ["MODE"] == "new":
    assert p["resume"] is None and p["next_epoch"] == 1
else:
    assert p["resume"] and Path(p["resume"]).parent == run / "train/checkpoints"
    assert 1 < p["next_epoch"] <= 100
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
leads = row["val_vpred_by_step"]
assert row["monitor"] == "val_rollout_mse" and len(leads) == 12
assert math.isclose(sum(leads) / 12, row["val_rollout_mse"], rel_tol=1e-6)
assert "MeT warm start from baseline EMA:" in (run / "probe.log").read_text()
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
+            if prefix is None and torch.is_grad_enabled() and layer <= 1:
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
--- a/scripts/h20/train768.py
+++ b/scripts/h20/train768.py
@@ -24,4 +24,5 @@
 N_TRAIN, N_VAL, PARAMS = 51447, 13710, 133974288
 N_TRAIN_12 = 46411
+N_VAL_12 = 12620
 BATCH, EFFECTIVE = 26, 408

@@ -82,4 +83,6 @@

 class PlanMeT(MeTLFM):
+    n_val_rollout = 0
+
     def _batch_seed(self, batch_idx, validation):
         # Seed by logical shard, not by host. Six GPUs use a different shard layout.
@@ -96,4 +99,6 @@
     def on_validation_epoch_start(self):
         self.va_stats = torch.zeros(2, dtype=torch.float64, device=self.device)
+        if self.n_val_rollout:
+            self.roll_stats = torch.zeros(13, dtype=torch.float64, device=self.device)

     def _log_stats(self, name, stats, expected):
@@ -115,4 +120,15 @@
     def on_validation_epoch_end(self):
         self._log_stats("val_loss", self.va_stats, self.n_val)
+        if self.n_val_rollout:
+            totals = self.trainer.strategy.reduce(self.roll_stats, reduce_op="sum")
+            if int(totals[-1]) != self.n_val_rollout:
+                raise RuntimeError("Incomplete 12-step validation")
+            leads = totals[:-1] / totals[-1]
+            if not torch.isfinite(leads).all():
+                raise ValueError("Non-finite validation velocity loss")
+            self.rollout_scores = leads.tolist()
+            scores = {f"val_vpred_step_{k:02d}": v.float() for k, v in enumerate(leads, 1)}
+            scores["val_rollout_mse"] = leads.mean().float()
+            self.log_dict(scores, on_step=False, on_epoch=True, batch_size=1, sync_dist=True)

     def training_step(self, batch, batch_idx):
@@ -128,6 +144,31 @@
         return loss * (n * shard_count(self.trainer.world_size) / actual)

-    def validation_step(self, batch, batch_idx):
+    @torch.no_grad()
+    def rollout_vpred(self, history, future):
+        """Score each true target, rolling history forward only with independent EMA samples."""
+        losses = []
+        for k in range(12):
+            # Reuse the history encoding for the FM score and all Euler evaluations.
+            prefix = self.ema.encode_history(history)
+            def velocity(_, x, t):
+                return self.ema.predict_velocity(x, t, prefix)
+            loss, _, _ = self._flow_step(history, future[:, k], velocity)
+            losses.append(loss)
+            if k < 11:
+                generated = torch.randn_like(history[:, -1])
+                dt = 1.0 / self.sample_steps
+                for step in range(self.sample_steps):
+                    time = torch.full((len(history),), step * dt, device=history.device, dtype=torch.float32)
+                    generated = generated + dt * self.ema.predict_velocity(generated, time, prefix)
+                history = torch.cat((history[:, 1:], generated[:, None]), dim=1)
+        return torch.stack(losses)
+
+    def validation_step(self, batch, batch_idx, dataloader_idx=0):
         self._batch_seed(batch_idx, True)
+        if dataloader_idx == 1:
+            losses = self.rollout_vpred(*batch)
+            self.roll_stats[:-1].add_(losses.double(), alpha=len(batch[0]))
+            self.roll_stats[-1].add_(len(batch[0]))
+            return
         loss = self._flow_loss(batch, self.ema)
         self.va_stats[0].add_(loss.detach().double(), alpha=len(batch[0]))
@@ -270,5 +311,6 @@
     def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
         if trainer.is_global_zero and (batch_idx+1) % 25 == 0:
-            record(self.out,dict(event="validating",batch=batch_idx+1,elapsed=round(time.monotonic()-self.val_start,2)))
+            record(self.out,dict(event="validating_rollout" if dataloader_idx else "validating",
+                                 batch=batch_idx+1,elapsed=round(time.monotonic()-self.val_start,2)))

     def on_train_epoch_end(self, trainer, pl_module):
@@ -322,4 +364,6 @@
             record(self.out, dict(event="epoch", epoch=epoch, global_step=trainer.global_step,
                    train_loss=train, val_loss=val, best_val=self.meta["best_val"],
+                   **(dict(monitor="val_rollout_mse", val_rollout_mse=float(metrics["val_rollout_mse"]),
+                           val_vpred_by_step=pl_module.rollout_scores) if pl_module.n_val_rollout else {}),
                    wait_count=self.early.wait_count, world=trainer.world_size,
                    train_s=round(self.val_start-self.t0, 3), val_s=round(end-self.val_start, 3),
@@ -334,4 +378,6 @@
     return dict(schema=1, params=params, train=ntrain, val=nval,
                 model=cfg["model_args"], data=cfg["data_args"],
+                **({"monitor_metric": "val_rollout_mse", "val_rollout": N_VAL_12}
+                   if t.get("monitor_metric") == "val_rollout_mse" else {}),
                 **({"warm_start_checkpoint": t["warm_start_checkpoint"]} if t.get("warm_start_checkpoint") else {}),
                 **{k:t[k] for k in ("seed", "batch_size", "effective_batch", "precision", "gradient_clip_val",
@@ -350,4 +396,11 @@
         if steps[-1] != 12 or not t.get("warm_start_checkpoint") or cfg["data_args"]["out_frames"] != 1:
             raise ValueError("Expected a 12-lead MeT fine-tuning plan with a baseline checkpoint.")
+    if t.get("monitor_metric") == "val_rollout_mse":
+        data = cfg["data_args"]
+        if (not steps or (data["in_frames"], data.get("window_start_offset", 0)) != (13, 0)
+                or (model["patch_size"], model["window_size"], model["shift_size"]) != (2, 8, 4)
+                or t.get("resume_from_checkpoint") or t.get("swin_resume_checkpoint")):
+            raise ValueError("Expected a 13-frame Swin rollout warm start")
+        required.update(max_epochs=100, patience=100, milestones=list(range(5, 101, 5)))
     if (model["dim"] != 768 or model["depth"] != 18 or not model["use_ema"]
             or not all(t[k] == v for k, v in required.items())):
@@ -363,4 +416,11 @@
         raise ValueError("SEVIR split sizes changed")
     return train, val
+
+
+def rollout_dataset(cfg):
+    ds = build_dataset(cfg["data_args"], "val", latents=True, forecast_frames=12)
+    if len(ds) != N_VAL_12:
+        raise ValueError("SEVIR 12-step validation split changed")
+    return ds


@@ -375,5 +435,9 @@
         raise FileNotFoundError("Missing FlowCast AE")
     train_frames = model.rollout_steps[-1] if model.rollout_steps else (2 if model.rollout_weight else 1)
-    for ds, frames in ((train, train_frames), (val, 1)):
+    checks = [(train, train_frames), (val, 1)]
+    if cfg["train_args"].get("monitor_metric") == "val_rollout_mse":
+        checks.append((rollout_dataset(cfg), 12))
+        print("val_rollout=12620 monitor=val_rollout_mse")
+    for ds, frames in checks:
         for i in (0, len(ds)//2, len(ds)-1):
             x, y = (torch.from_numpy(a) for a in ds[i])
@@ -448,5 +512,13 @@
                           pin_memory=not cpu, persistent_workers=t["num_workers"] > 0)

-    early = EarlyStopping(monitor="val_loss", mode="min", min_delta=0, patience=t["patience"],
+    monitor = t.get("monitor_metric", "val_loss")
+    val_loaders = loader(val, False)
+    if monitor == "val_rollout_mse":
+        roll = rollout_dataset(cfg)
+        if mode != "train":
+            roll = Subset(roll, range(42))
+        model.n_val_rollout = len(roll)
+        val_loaders = [val_loaders, loader(roll, False)]
+    early = EarlyStopping(monitor=monitor, mode="min", min_delta=0, patience=t["patience"],
                           check_on_train_epoch_end=True, check_finite=True)
     storage = Storage(out, t, sig, early, pause_epoch, probe=mode == "probe")
@@ -460,5 +532,5 @@
                          enable_model_summary=False, check_val_every_n_epoch=1, log_every_n_steps=1,
                          use_distributed_sampler=False, callbacks=[early, storage], logger=logger)
-    trainer.fit(model, loader(train, True), loader(val, False), ckpt_path=str(resume) if resume else None,
+    trainer.fit(model, loader(train, True), val_loaders, ckpt_path=str(resume) if resume else None,
                 weights_only=False)

```
