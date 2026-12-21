# Pure Swin-MeT-768｜H20 单卡 Test200 评估执行单

> 给持有权重的 H20 服务器上的 Agent。请现在执行。在本机找到原训练仓库，生成 13 帧 Pure Swin-MeT 的评估 YAML，提交一份持久运行的单卡作业，在作业内实测并调优显存、主机内存和 CPU，随即完成正式评估。无需等待再次确认，也不要停在生成配置或短测这一步。提交后先回报作业号和日志，跟踪到结束并核验结果。

## 1. 确认权重与评估环境

- 在 H20 的 `chaosbench_precipitation_met` 仓库根目录执行，沿用该实验的 Python 环境和评估代码。记录代码版本。只做评估，不重启或暂停训练，不改训练配置、原始断点及进度分支。权重和数据留在 H20。
- 用户指定的权重是 **`.sevir/result/runs/met_sevir_768_swin/checkpoints/best.ckpt`**。若训练时把 `.sevir` 映射到其他目录，按原作业记录解析 `SEVIR_BASE`。如果该路径缺失或仍指向续训前的 E85，按 `docs/met_768_swin_resume.md` 从原作业的 `swin_resume.yaml` 中读取 `train_args.output_dir`，核对该目录的 `events.jsonl` 与 `checkpoints/best.ckpt`。确认是同一次续训后，将下方 `SRC` 改为核实后的绝对路径。只接受能确认属于同一份 13 帧固定窗口续训的最佳权重，无法唯一确认时列出候选并报告。不要自动选最近修改的文件，不读 `last.ckpt`、6 帧、渐进窗口或 rollout 微调权重。
- [进度记录](https://github.com/panqyu/chaosbench_precipitation_met/tree/met-swin-progress)曾在 E212 达到 26,924 步、EMA 单步验证损失 0.260935。以提交时实际的 `best.ckpt` 为准。先在独立目录复制一次以固定评估对象，所有短测和正式作业共用这一副本。记录来源、SHA-256、`h20.epoch`、`global_step` 和 `h20.best_val`，与训练记录核对。Lightning 的 `epoch` 从 0 开始。

从仓库根目录准备运行目录。下文均用 Bash，跨作业传递 `ROOT`、`SEVIR_BASE` 和 `OUT` 的实际绝对路径，计算节点上重新激活环境。保留调度器分配的 GPU 可见性。

```bash
set -euo pipefail
export ROOT="$PWD"
export SEVIR_BASE="$(realpath "${SEVIR_BASE:-$ROOT/.sevir}")"
source "$SEVIR_BASE/env/met-sevir/bin/activate"
test -f eval.py
SRC="$SEVIR_BASE/result/runs/met_sevir_768_swin/checkpoints/best.ckpt"
test -s "$SRC"
mkdir -p "$SEVIR_BASE/result/outputs/met_sevir_768_swin"
OUT="$(mktemp -d "$SEVIR_BASE/result/outputs/met_sevir_768_swin/test200.XXXXXXXX")"
export OUT
echo "OUT=$OUT"
realpath "$SRC" > "$OUT/source.txt"
cp --reflink=auto "$SRC" "$OUT/best.ckpt"
sha256sum "$OUT/best.ckpt" > "$OUT/checkpoint.sha256"
git rev-parse HEAD > "$OUT/commit.txt"
```

## 2. 在服务器生成评估 YAML

参考 `configs/eval_met_sevir_768_swin_in6_h100_1gpu.yaml` 的评估协议。H20 没有该文件时，直接使用下方完整模板。将 YAML 块原样写入 `$OUT/eval_met_sevir_768_swin_h20_1gpu.yaml`，再执行路径解析和数据检查。模型参数应与 13 帧 `configs/met_sevir_768_swin.yaml` 一致。若原训练代码较早，先确认 `eval.py` 支持 `eval_args.limit_events`，并保留与训练模型匹配的 Swin 实现。使用原始 VIL 和冻结的 FlowCast AE。输入完整 13 帧，偏移为 0，逐帧滚动 12 次，6 帧版将窗口起点向后偏移 7 帧，两版预测的目标时刻相同。

```yaml
model_args:
  latent_size: 48
  patch_size: 2
  window_size: 8
  shift_size: 4
  dim: 768
  depth: 18
  num_heads: 16
  memory_layers: [6, 12]
  memory_dim: 512
  fm_sigma: 0.01
  sample_steps: 10
  learning_rate: 0.0001
  weight_decay: 0.01
  drop_path_rate: 0.2
  use_ema: true
  ema_decay: 0.999
  vae_checkpoint_path: model/flowcast/ae_early_stopping_model.pt

data_args:
  zarr_root: result/sevir-data-zarr
  latent_store: vil_latent
  event_timestamps_path: assets/sevir/event_timestamps.json
  vil_missing_path: assets/sevir/event_vil_missing.json
  latent_stats_path: assets/sevir/flowcast_latent_stats.json
  vil_missing_threshold: 0.01
  event_type: [storm, random]
  date_train_before: '2019-01-01'
  date_val_before: '2019-06-01'
  in_frames: 13
  window_start_offset: 0
  out_frames: 1
  stride:
    storm: 4
    random: 12

eval_args:
  output_dir: final
  device: cuda:0
  split: test
  limit_events: 200
  use_ema: true
  rollout: 12
  members: 4
  steps: 10
  batch_size: 32
  num_workers: 4
  ae_chunk_size: 2
  seed: 42
```

将数据和 AE 路径相对于 `SEVIR_BASE`、资产路径相对于仓库、结果路径相对于 `OUT` 转为绝对路径。只对本次可信的训练断点执行下面的检查。若集群限制登录节点资源，在正式作业内先执行此段。

```bash
cd "$ROOT"
export CFG="$OUT/eval_met_sevir_768_swin_h20_1gpu.yaml"
python -u - <<'PY' 2>&1 | tee "$OUT/preflight.log"
import hashlib, os
from collections import Counter
from pathlib import Path
import torch, yaml
from met_lfm.config import load_config
from met_lfm.data import build_dataset

base, root, out, path = [Path(os.environ[k]) for k in ("SEVIR_BASE", "ROOT", "OUT", "CFG")]
cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
m, d = cfg["model_args"], cfg["data_args"]
m["vae_checkpoint_path"] = str((base / m["vae_checkpoint_path"]).resolve(strict=True))
d["zarr_root"] = str((base / d["zarr_root"]).resolve(strict=True))
for k in ("event_timestamps_path", "vil_missing_path", "latent_stats_path"):
    d[k] = str((root / d[k]).resolve(strict=True))
cfg["eval_args"]["output_dir"] = str(out / "final")
path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

ck = torch.load(out / "best.ckpt", map_location="cpu", weights_only=False, mmap=True)
meta = ck["h20"]
sig = meta["signature"]
assert ck["epoch"] + 1 == meta["epoch"] and ck["global_step"] == meta["epoch"] * 127
assert meta["wait_count"] == 0 and sig["params"] == 133974288
for k in m.keys() - {"vae_checkpoint_path"}:
    assert sig["model"][k] == m[k], k
assert sig["data"]["in_frames"] == 13 and sig["data"]["out_frames"] == 1
assert sig["data"].get("window_start_offset", 0) == 0
assert not sig["model"].get("rollout_mode") and not sig["model"].get("rollout_weight")
assert any(k.startswith("ema.") for k in ck["state_dict"])
print("epoch", meta["epoch"], "global_step", ck["global_step"], "best_val", meta["best_val"])
ds = build_dataset(load_config(path)["data_args"], "test", latents=False, forecast_frames=12)
events, rows = set(), []
for kind, uid, _, start in ds.windows:
    if (kind, uid) not in events and len(events) == 200:
        break
    events.add((kind, uid))
    rows.append(f"{kind}\t{uid}\t{start}\n")
raw = "".join(rows).encode()
(out / "windows.tsv").write_bytes(raw)
digest = hashlib.sha256(raw).hexdigest()
print(len(ds), Counter(k for k, _ in events), len(rows), digest)
assert (len(ds), len(events), len(rows)) == (14763, 200, 804)
assert digest == "402f0442bc1aa78ceed09435216799b1cdc616a24c677176994e69c61eb1b80a"
PY
```

应命中 51 个 storm、149 个 random。若不一致，核对原始 VIL、划分、缺失率、排序和窗口偏移，修正后重试。不要用 `--limit-samples 804` 代替按事件筛选。若模型签名不符，先排查是否指向旧权重，不要跳过核验。


## 3. 写作业脚本，短测后自动跑正式评估

在 H20 上按现场调度方式将下方脚本保存为 `$OUT/run_eval.sh`。如需在计算节点做第 2 节检查，将该段放在激活环境后。脚本默认按下述参考资源编写，提交前根据实际配额调整候选列表。使用一个进程和一张分配到的 H20。`eval.py` 不会按 GPU 自动分片，多进程会重复评估。

- 参考申请 **1 张 H20、16 个 CPU 核、128 GiB 内存**。按队列实际可用的规格调整。核对 CPU 亲和性、作业 CPU / RAM 限额、`/dev/shm` 可用空间和可见显卡。容器中优先给共享内存留出 16–32 GiB，计入内存预算。用调度器统计或 `pidstat`、cgroup 跟踪主进程及 workers 的 CPU、内存峰值和 I/O 等待。
- 用 `batch_size / num_workers / ae_chunk_size` 调优。下方默认对比 `32/4/2` 和 `32/8/16`，每组短测 64 个真实窗口，包含读盘、AE 编解码、4 成员、12 帧、10 步与指标计算。只有短测允许 `--limit-samples`。按资源调整候选，显存宽裕且 GPU 利用率偏低时可试 `64/8/16` 或更大 AE 分块。短测只有两个批次，不能据此判断 8 个 worker 的持续收益。若发现数据等待，在相同 CPU 配额下用原始 VIL 的 DataLoader 单独遍历 804 个窗口，比较 4、8 和 12 个 worker 的读入速度，选能持续供给 GPU 的配置。
- CUDA 下评估器已开启 pinned memory。每个 32 窗口批次仅原始输入和目标就约 450 MiB，8 个 worker 默认预取约 7 GiB，另需给解压、锁页副本和文件缓存留空间。共享内存不足先减 worker，再减批量。不要让作业发生交换或挤占训练资源。
- 以稳定的端到端窗口数/秒选配置，保留约 10%–20% 显存余量。相近时优先保留参考批量 32，改变批量会改变同一种子下各窗口分配到的噪声。显存峰值、GPU 忙碌比例和吞吐一起判断，不为占满资源而做无用计算。只允许调以上三个性能参数，保持精度、种子、采样预算、评估数据和指标实现不变。

```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$ROOT"
source "$SEVIR_BASE/env/met-sevir/bin/activate"
export CFG="$OUT/eval_met_sevir_768_swin_h20_1gpu.yaml"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLOSC_NTHREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
sha256sum -c "$OUT/checkpoint.sha256"
test ! -e "$OUT/final/metrics.json"
nproc
free -h
df -h /dev/shm "$OUT"
nvidia-smi --query-gpu=timestamp,uuid,name,utilization.gpu,memory.used,memory.total \
  --format=csv -l 1 > "$OUT/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT

python -u - <<'PY' 2>&1 | tee "$OUT/tuning.log"
import json, os, subprocess, sys, time
from pathlib import Path
import torch, yaml

out, path = Path(os.environ["OUT"]), Path(os.environ["CFG"])
gpu = torch.cuda.get_device_name(0)
print("GPU", gpu, "CPU affinity", len(os.sched_getaffinity(0)))
assert "H20" in gpu, gpu
cfg = yaml.safe_load(path.read_text())
e = cfg["eval_args"]
scores = []
for batch, workers, chunk in [(32, 4, 2), (32, 8, 16)]:
    run = out / f"probe_b{batch}_w{workers}_c{chunk}"
    run.mkdir()
    e.update(batch_size=batch, num_workers=workers, ae_chunk_size=chunk)
    probe = run / "eval.yaml"
    probe.write_text(yaml.safe_dump(cfg, sort_keys=False))
    cmd = [sys.executable, "-u", "eval.py", "--config", str(probe),
           "--checkpoint", str(out / "best.ckpt"), "--device", "cuda:0",
           "--split", "test", "--output-dir", str(run), "--limit-samples", "64"]
    print(time.strftime("%F %T"), run)
    start = time.monotonic()
    with (run / "eval.log").open("w") as log:
        p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    seconds = time.monotonic() - start
    if p.returncode:
        error = (run / "eval.log").read_text()
        print(error[-1800:])
        if "out of memory" in error.lower() or "bus error" in error.lower():
            continue
        raise SystemExit(p.returncode)
    r = json.loads((run / "metrics.json").read_text())
    assert r["num_samples"] == 64 and r["members"] == 4 and r["rollout"] == 12
    rate = r["num_samples"] / seconds
    print("windows/s", rate, "prediction s/window", r["avg_time_per_ensemble_prediction_sec"])
    scores.append((rate, batch, workers, chunk))
if not scores:
    raise SystemExit("No successful probe. Check memory and reduce chunk, workers or batch.")
best = max(x[0] for x in scores)
rate, b, w, c = max((x for x in scores if x[0] >= 0.97 * best), key=lambda x: (x[1] == 32, x[0]))
e.update(batch_size=b, num_workers=w, ae_chunk_size=c)
path.write_text(yaml.safe_dump(cfg, sort_keys=False))
print("Selected", path, e)
PY

sha256sum -c "$OUT/checkpoint.sha256"
time python -u eval.py --config "$CFG" --checkpoint "$OUT/best.ckpt" \
  --device cuda:0 --split test --output-dir "$OUT/final" 2>&1 | tee "$OUT/eval.log"
```

## 4. 立即提交并跟踪

核对脚本和导出的三个路径在计算节点可见，按原训练平台直接提交一份作业。若是 Slurm，补齐现场 H20 分区、账户、时限和 GPU 类型后执行下方命令。若是 Kubernetes，按 H20 上已有作业的镜像、挂载、资源配额和 GPU 标签编写并提交单副本 Job，挂载共享内存并传入三个路径。若已经获配独立 H20，可在分配内用持久会话运行 `bash "$OUT/run_eval.sh"`。只选一种方式，勿复用 H100 的集群或挂载。

```bash
bash -n "$OUT/run_eval.sh"
sbatch --parsable --export=ALL --chdir="$ROOT" --job-name=swin13-test200 \
  --gres=gpu:1 --cpus-per-task=16 --mem=128G --output="$OUT/scheduler-%j.log" \
  "$OUT/run_eval.sh" | tee "$OUT/job-id.txt"
```

提交后回报作业号、队列状态、输出目录和日志路径，确认开始运行并观察 `gpu.csv`、`tuning.log` 和各次 `eval.log`。正式日志应出现 `Evaluating 804/14763 SEVIR test windows`。评估器每 100 批才打印一次进度，批量 32 时全程仅 26 批。用资源监控和作业状态判断是否在运行，避免重复提交。

脚本按成功短测的吞吐自动选择，相差 3% 内优先批量 32。若 GPU OOM，AE 编解码阶段先把分块从 16 降到 8、4 或 2，主干或指标阶段把批量从 32 降到 16 或 8。若共享内存不足，降低 worker 数。确认旧进程已退出，保留失败日志，在新的尝试目录中复用同一权重副本，更新 `OUT`、YAML 输出路径与校验文件，再修正参数重跑。不要改变测试口径来规避失败。

## 5. 验收并回传结果

作业退出码为 0 后核验正式产物。若旧版评估器缺字段，从对应代码、配置和日志核对并注明差异。

```bash
python - <<'PY'
import json, math, os
from pathlib import Path
out = Path(os.environ["OUT"])
r = json.loads((out / "final/metrics.json").read_text())
expected = dict(split="test", num_available=14763, limit_events=200, num_samples=804,
                in_frames=13, rollout=12, steps=10, members=4, seed=42, use_ema=True,
                lead_minutes=list(range(5, 61, 5)), checkpoint=str((out / "best.ckpt").resolve()))
for k, v in expected.items():
    assert r[k] == v, (k, r[k], v)
for k in ("csi_from_mean_m", "csi_pool_from_mean_m", "fss_m_from_mean",
          "crps_mean", "mse_from_mean_mean", "avg_time_per_ensemble_prediction_sec"):
    assert math.isfinite(r[k]), k
    print(k, r[k])
for t in ("181", "219"):
    print("CSI", t, r["csi_from_mean_mean"][t])
for i in (0, 5, 11):
    print(r["lead_minutes"][i], "min CSI-M", r["csi_m_from_mean_lead_time"][i])
PY
```

用中文回传权重来源及 SHA-256、实际最佳轮次与验证损失、代码版本、作业号和状态、最终 YAML、日志及 `final/metrics.json` 的绝对路径。附短测与正式运行的批量、worker、AE 分块、峰值显存、GPU 利用率、CPU 与内存用量、总耗时和吞吐，再列出上方指标。将模型预测耗时与包含数据加载和指标的总耗时分开。只报实测值，短测结果不能当作正式成绩。若仍有阻塞，回报具体错误、已做的修复及剩余问题。
