# MeT-768 Stochastic Rollout Fine-tuning｜服务器执行单

> **给管理员**　把本文件全文交给服务器 Agent，包括最后的测速脚本。可直接附上这句话「请按执行单实际完成短测和双卡、四卡对比。四卡满足条件就开始微调 50 轮，先回传实测表、作业号和日志位置，完成 50 轮后再统一评估 12 步预报。未达标请说明原因并保留现场。」管理员无需手动修改模型或挑选权重。

## 给服务器 Agent 的任务

请读完全文后在已获分配的 Linux H20 服务器执行。先从 GitHub 获取最新 `main`，再找回原始 MeT-768 的最佳权重，依次完成真实训练短测、双卡与四卡测速、调优和保存恢复检查。**四卡通过第 5 节的条件即可开始正式微调。** 有问题先在本次独立目录排查并复测。不能确认基线、资源不足或仍未达标时，保留日志并报告，勿自行改成双卡长训。

### 实验定义与预算

本次提到的「MeT + aux loss」具体采用 **随机 Rollout 末步监督**。只运行这一组实验。仓库已原生支持该方案，请勿套用旧 Fourier AP 微调补丁。

| 项目 | 本次要求 |
|---|---|
| 模型 | MeT-768，18 层，16 头，记忆层 6、12，133,974,288 个可训练参数。使用真实 SEVIR VIL latent |
| 抽样 | 每个微批各卡共享 K，噪声独立。K = 1、2、3、4、6、9、12，概率依次为 40%、20%、15%、10%、5%、5%、5%。期望 3 步，最长 60 分钟 |
| 前向 | 13 帧历史，在线网络无梯度生成前 K−1 帧，每帧从新噪声做 10 次 Euler 积分，滑动保留最近 13 帧。严禁回填未来真值 |
| 损失 | 只在第 K 帧重新采样流时间与噪声，计算一次 V-Pred MSE 并反传。K=1 退化为单步 FM。关闭 Fourier AP、固定两步加权损失和深监督 |
| 优化 | 原基线 EMA 同时初始化在线网络和 EMA。全参数 AdamW，学习率 `1e-5`，权重衰减 `1e-4`，梯度裁剪 1.0，BF16 混合精度，EMA 0.999，种子 42，有效批量 408 |
| 预算 | **固定微调 50 个 epoch**，每轮保留 EMA 单步验证并按 `val_loss` 选取 `best.ckpt`。每 2 轮更新 `last.ckpt`，每 5 轮保存一份独立快照，共 10 份 |

H20 每轮更新 114 次，合计 **5,700 次更新**。学习率为基线的十分之一。`patience: 50` 保留验证记录，正常训练不会因验证损失停滞而提前结束。每个样本平均无梯度生成 2 帧，另做一次末步监督。**训练期间只做常规单步验证和断点保存，不运行独立的 12 步预报评估。**

## 1. 获取 GitHub main，确认部署和资源

以下代码块供 Agent 在同一 Bash 环境分阶段执行。先记下原部署的 `SEVIR_BASE` 绝对路径，再进入可写工作目录。旧环境中的 `SEVIR_BASE` 若是相对路径，切换目录前请先转成绝对路径。优先新建独立副本，已有专用干净副本也可用 `git pull --ff-only origin main`。保留其他作业、原仓库、缓存和权重。不要清空目录、停止他人进程或把服务器文件推送到 GitHub。

```bash
set -euo pipefail
checkout="met-rollout-$(date +%Y%m%d-%H%M%S)"
git clone --branch main --single-branch https://github.com/panqyu/chaosbench_precipitation_met.git "$checkout"
cd "$checkout"
```

后续命令均从仓库根目录执行。确认 main 包含随机 Rollout 提交 `9e36c0f`，并且第 2 节的 50 轮计划检查通过。仅含该提交的初始版本仍为 20 轮，若计划不符请先更新代码。

```bash
export REPO="$PWD"
git status --short --branch
git rev-parse HEAD origin/main
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)"
git merge-base --is-ancestor 9e36c0f59638114e3875e60b2be74c6ab520472a HEAD
test -f configs/met_sevir_768_stochastic_rollout.yaml
nvidia-smi
nvidia-smi topo -m
nproc
free -h
df -h . /dev/shm
```

阅读 `docs/met_training.md`、`scripts/h20/run768.sh`、`scripts/h20/train768.py` 和旧作业配置。以下按标准路径举例，若路径不同，请由 Agent 在原部署中定位并替换。新 clone 的 `.sevir` 可能为空。直接复用原可用环境和完整数据。

```bash
BASE=$(realpath "${SEVIR_BASE:?先设置旧部署的 SEVIR_BASE}")
export BASE
source "$BASE/env/met-sevir/bin/activate"
export BASE_CFG="$BASE/result/configs/met_sevir_768_h20.yaml"
export SOURCE="$BASE/result/runs/met_sevir_768/checkpoints/best.ckpt"
test -r "$BASE_CFG"
test -r "$SOURCE"
RUN=$(mktemp -d "$BASE/result/runs/met_768_rollout_XXXXXXXX")
export RUN
export MET_CONFIG="$RUN/formal_4gpu.local.yaml"
git rev-parse HEAD > "$RUN/commit.txt"
df -h "$RUN"
python -m unittest discover -s tests -v 2>&1 | tee "$RUN/tests.log"
```

- 记录节点、GPU 型号与 UUID、版本、互联、CPU 亲和性、容器 CPU/RAM 配额、磁盘和共享内存余量。建议预留至少 45 GiB 用于源快照、正式与短测断点、临时写入及日志。
- 从调度器授权的设备中设置并导出 `GPU4` 和 `GPU2`，用逗号分隔。双卡取四卡子集，依次独占同一节点测试。不要凭空假定卡号。若只获两卡，先完成双卡部分，记录四卡待测。
- 核对旧训练日志、模型、epoch、global_step、验证最优记录和 checkpoint 来源。只使用可信的原始单步 MeT-768 最佳权重。若无法确定，报告候选并停止依赖此权重的步骤。不能用随机初始化、AP、Looped-DiT、AE 或任意最新文件代替。

## 2. 固定源权重，生成独立配置

复制时若源文件正被更新，重新获取稳定快照。`source.ckpt` 保留作微调前对照。所有短测与正式首次训练都独立从这份 EMA 开始，不继承基线优化器、轮次或早停状态。

```bash
cp --reflink=auto "$SOURCE" "$RUN/source.ckpt"
cmp "$SOURCE" "$RUN/source.ckpt"
sha256sum "$RUN/source.ckpt" > "$RUN/source.sha256"
printf '%s\n' "$REPO" "$BASE_CFG" "$SOURCE" "$MET_CONFIG" > "$RUN/paths.txt"
python - <<'PY'
import os, yaml
from pathlib import Path
from met_lfm.config import load_config
from scripts.h20.train768 import production_config
run = Path(os.environ["RUN"])
base = load_config(os.environ["BASE_CFG"])
cfg = production_config("configs/met_sevir_768_stochastic_rollout.yaml")
m, t, old = cfg["model_args"], cfg["train_args"], base["model_args"]
for key in ("dim", "depth", "num_heads", "memory_layers", "memory_dim", "patch_size", "latent_size"):
    assert old[key] == m[key], key
assert old.get("backbone", "met") == "met" and not old.get("rollout_mode")
assert not old.get("rollout_weight") and not old.get("fourier_ap_weight")
assert m["rollout_steps"] == [1, 2, 3, 4, 6, 9, 12]
assert m["rollout_probs"] == [.40, .20, .15, .10, .05, .05, .05]
assert m["sample_steps"] == 10 and m["learning_rate"] == 1e-5
assert t["max_epochs"] == t["patience"] == 50
assert t["milestones"] == list(range(5, 51, 5))
assert base["data_args"]["in_frames"] == 13 and base["data_args"]["out_frames"] == 1
cfg["data_args"] = base["data_args"]
m["vae_checkpoint_path"] = old["vae_checkpoint_path"]
t.update(warm_start_checkpoint=str(run/"source.ckpt"), output_dir=str(run/"formal_4gpu"))
cfg["eval_args"]["output_dir"] = str(run/"eval")
with open(os.environ["MET_CONFIG"], "x", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
PY
sha256sum -c "$RUN/source.sha256"
bash scripts/h20/run768.sh check 2>&1 | tee "$RUN/check.log"
```

确认原始数据时间划分、`vil_latent/{storm,random}`、时间戳、归一化统计和 FlowCast AE 均正确。`out_frames: 1` 保持不变，训练单独读取 12 个未来标签。检查日志应为训练 **46,411** 窗口、验证 **13,710** 窗口、每轮 **114** 次更新、尾批 **307**、首次 `next_epoch=1`、`resume=null`。有偏差先排查。`check` 只验证源路径存在，实际权重加载仍需下节验证。

## 3. 先验收真实训练，再分别跑双卡和四卡

先在分配的一张卡上验证 K=1、3、12。原生 `probe` 只有 3 次优化器更新，默认种子下不足以覆盖 K=12。以下检查使用真实首个窗口和完整模型，结果只保留日志。

```bash
export GPU1="${GPU2%%,*}"
CUDA_VISIBLE_DEVICES="$GPU1" python -u - <<'PY' 2>&1 | tee "$RUN/forward.log"
import os, torch
from unittest.mock import patch
from scripts.h20.train768 import PlanMeT, production_config, build_train_dataset
cfg = production_config(os.environ["MET_CONFIG"])
t = cfg["train_args"]
m = PlanMeT(cfg["model_args"], cfg["data_args"])
m.base_seed = t["seed"]
m.load_baseline_ema(t["warm_start_checkpoint"], t["output_dir"])
ck = torch.load(t["warm_start_checkpoint"], map_location="cpu", mmap=True, weights_only=True)
print("baseline", ck.get("epoch"), ck.get("global_step"), ck.get("h20", {}).get("best_val"))
for key, w in m.velocity.state_dict().items():
    assert torch.equal(w, ck["state_dict"]["ema."+key]) and torch.equal(w, m.ema.state_dict()[key])
del ck
m.cuda().train()
x, y = [torch.from_numpy(a)[None].cuda() for a in build_train_dataset(cfg)[0]]
assert x.shape == (1,13,4,48,48) and y.shape == (1,12,4,48,48)
opt = m.configure_optimizers()
for k in (1,3,12):
    i = next(i for i in range(1000) if m._sample_rollout(i) == k)
    opt.zero_grad(set_to_none=True)
    with patch.object(m, "_log_train_terms"), patch.object(m, "_flow_step", wraps=m._flow_step) as f:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = m._flow_loss((x,y), m.velocity, train_aux=True, batch_idx=i)
        assert f.call_count == 1 and torch.equal(f.call_args.args[1], y[:,k-1])
        assert not f.call_args.args[0].requires_grad and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in m.velocity.parameters())
    norm = torch.nn.utils.clip_grad_norm_(m.velocity.parameters(), 1., error_if_nonfinite=True)
    w = m.velocity.velocity_head[1].weight
    avg = m.ema.velocity_head[1].weight
    prev, before = w.detach().clone(), avg.clone()
    m.optimizer_step(0, i, opt)
    assert norm > 0 and not torch.equal(w, prev) and not torch.equal(avg, before)
    print("PASS K", k, "loss", loss.item(), "grad_norm", norm.item())
PY
```

然后先双卡、后四卡。上一次任务退出且资源释放后再启动下一次。逐组执行，任何一次失败都保留日志。若仅双卡显存未达标，先排查并继续独立完成四卡测试，记录差异。不要跳过共性的正确性错误。

```bash
probe_cards() {
    sha256sum -c "$RUN/source.sha256"
    CUDA_VISIBLE_DEVICES="$2" bash scripts/h20/run768.sh probe 2>&1 |
        tee "$RUN/probe_${1}gpu_$(date +%s).log"
}
probe_cards 2 "${GPU2:?请设置授权双卡列表}"
probe_cards 4 "${GPU4:?请设置授权四卡列表}"
```

检查每个 rank 打印 `MeT warm start from baseline EMA`，且路径为同一快照。确认 `global_step` 从 0 到 3，验证 408 个窗口。各卡同一微批应得到相同 K。检查 `probe.*/logs/*/metrics.csv` 的 `train_rollout_k`、`train_fm_loss`、`train_loss` 和 `val_loss`。按样本加权后两项训练损失应在浮点误差内一致，不能直接拿 DDP 缩放后的单个返回值比较。短测平均 K 允许偏离 3。排查 NaN、Inf、缺失梯度、OOM、NCCL 超时或卡顿。

## 4. 公平测速、调优和断点验收

**先执行文末附录，生成 `$RUN/bench.py`。** 附录只在独立的测速进程中生效，正式微调始终使用原版 `run768.sh`。原生 `probe` 不保存断点，也不能作为吞吐结论。

- 双卡和四卡使用同一批真实窗口、权重、BF16、Euler 步数和全局批量。每次更新按 16 个分片处理 408 个窗口，微批 25 或 26，双卡累积 8 次，四卡累积 4 次。
- 两种卡数每轮的微批数不同，同一个 seed 不保证每次更新的计算量一致。脚本给相同分片分配相同 K，预热 5 次完整更新，计时 10 次，计时区间恰有 4,080 个窗口，样本加权平均 K=3。靠近阈值或波动较大时，交换测试先后顺序重复，并报告中位数。
- `load` 测 CPU 读取 Zarr、解压、归一化和组批的速度。`cached` 预先将两种实际大小的微批留在各卡，测去掉供数开销后的微调速度。`real` 使用正常 DataLoader 和主机到 GPU 传输。后两组均含真实前向、反传、梯度累积、DDP、裁剪、AdamW 和 EMA。三组均独立启动。
- 在各进程的 `BENCH` 行取最慢 rank 的 `seconds`。全局吞吐为 `4080 / max(seconds)` 窗口/秒，每次更新耗时为 `1000 × max(seconds) / 10` 毫秒。`wait_ms` 为调用下一批的主机等待 p50/p95，异步重叠时不能直接当作 GPU 空闲时间。排除初始化、验证和写盘。另报验证耗时和缓存冷热状态。

```bash
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLOSC_NTHREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True TORCH_NCCL_ASYNC_ERROR_HANDLING=1
bench_case() {
    local n="$1" cards="$2" kind="$3" dest="$4"
    sha256sum -c "$RUN/source.sha256"
    CUDA_VISIBLE_DEVICES="$cards" H20_SEGMENT="$kind-$(date +%s)" \
        python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$n" \
        "$RUN/bench.py" "$kind" "$dest" 2>&1 | tee "$dest/$kind.log"
}
measure_cards() {
    local n="$1" cards="$2" d kind
    d=$(mktemp -d "$RUN/measure_${n}gpu_XXXXXXXX")
    cp "$MET_CONFIG" "$d/measured.yaml"
    for kind in load cached real
    do
        bench_case "$n" "$cards" "$kind" "$d"
    done
}
# 先在另一终端启动下述资源采集，再运行两组测速。
measure_cards 2 "$GPU2"
measure_cards 4 "$GPU4"
```

**资源监测与调优**

1. 每秒采集本作业 GPU 进程的 UUID、PID、显存 MiB、设备总显存和 GPU 计算利用率。可用 NVML，或在独立终端循环执行 `nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits` 和 `nvidia-smi --query-gpu=uuid,memory.total,utilization.gpu --format=csv,noheader,nounits`，附 Unix 时间戳并写入 `$RUN`。容器 PID 与宿主机不一致时先映射。只停止本次采集器。
2. 用 `real` 的 `start/end` 时间段及各 rank PID 对齐记录。逐卡计算本作业显存占用除以总显存，报告稳态中位数、峰值及计算利用率，另报 PyTorch allocated/reserved 峰值。**目标为双卡和四卡的每张卡稳态中位数均严格超过 80%。** `H20_MEMORY` 只在验证结束时采样，可能回退到 reserved 峰值。不能用单次峰值、全机平均、他人显存、空张量或额外缓存充数。
3. 先测默认每 rank 8 个 worker，结合配额试 2、4、8、12 中的合适值。用 `pidstat`、`vmstat`、`iostat` 或等效工具观察 CPU、I/O wait、RSS、可用内存、页缓存、swap、`/dev/shm`、NUMA 和慢 rank。训练与验证可能各自保留 worker 池。按 CPU 配额控制总线程，优先保留 pinned memory 和 persistent workers，避免换页、共享内存不足与过度并发。优先选择吞吐最高且内存有余量的实测设置。
4. 修改 `$MET_CONFIG` 的 `train_args.num_workers` 后重测并记录每组配置。`batch_size: 26` 是上限，真实微批由 `WindowBatches` 切分。PyTorch 分配上限是 0.84，不能靠改大上限来证明显存利用率。先优化实际供数和有效计算，保持 408、K 分布、精度和显存门槛不变。若必须更改分片，先报告实测占用和建议方案，暂缓正式开训。
5. 计算每组供数比 `S_real / S_cached`，其中 S 为全局吞吐。四卡建议 **≥ 90%** 且无持续等待。比较 `S_real(4) / S_real(2)` 和并行效率（加速比除以 2）。供数不足先排查读取、解压、CPU、网络存储和传输，供数达标但扩展差则检查互联、NCCL 和负载不均。调优后用最终参数重跑四卡 `probe` 和测速。

**四卡保存与恢复**　在独立目录调用附录的 `save` 和 `resume`，同一目录连续执行。使用原生随机 K，每轮 816 个训练窗口和 408 个验证窗口。第一轮主动暂停，第二次应从第 2 轮、`global_step=2` 恢复至 4，不能再次从源 EMA 初始化。核对 `last.ckpt`、EMA、AdamW 步数、早停状态及完整回读。

```bash
recovery=$(mktemp -d "$RUN/recovery_XXXXXXXX")
bench_case 4 "$GPU4" save "$recovery"
bench_case 4 "$GPU4" resume "$recovery"
```

## 5. 决定是否启动四卡正式微调

逐项记录证据。下列条件全部满足后可直接开训，无需管理员再做技术判断。90% 是本次建议的供数判据。

- [ ] 原始基线、版本、训练目标、数据量和源权重哈希均已核实。双卡与四卡均已实测，四卡通过真实训练、验证、完整断点回读及续训。
- [ ] 四卡 `S_real / S_cached ≥ 0.90`，无持续数据等待，四卡真实总吞吐高于双卡。四张卡在真实训练时各自的稳态显存中位数都 **> 80%**。
- [ ] 没有 OOM、非有限损失、缺失梯度、明显换页、共享内存耗尽或 NCCL 异常。已将通过复测的四卡 worker 设置写入正式 YAML。
- [ ] 已离开测速进程。正式作业恢复全量数据、随机 K、每帧 10 步和固定 50 轮计划。`$RUN/formal_4gpu/checkpoints` 无旧断点，首次 `check` 仍为 `resume=null`。调度时长与存储余量足够。

在调度器作业或持久 tmux 会话中运行。显式传入已记录的 `REPO`、`RUN`、`GPU4` 绝对路径或设备列表并激活原环境。`MET_CONFIG` 缺失会误用基线配置。不要在一次性 SSH 前台会话里留下无人管理的任务。

```bash
set -euo pipefail
cd "${REPO:?请恢复仓库绝对路径}"
export MET_CONFIG="${RUN:?请恢复本次 RUN 绝对路径}/formal_4gpu.local.yaml"
export CUDA_VISIBLE_DEVICES="${GPU4:?请确认调度器分配的四张卡}"
test -r "$MET_CONFIG"
test "$(git rev-parse HEAD)" = "$(cat "$RUN/commit.txt")"
git diff --exit-code HEAD -- scripts/h20 met_lfm
sha256sum -c "$RUN/source.sha256"
bash scripts/h20/run768.sh check
```

确认上述预检符合本次开训或续训目标后，在同一持久会话执行。

```bash
bash scripts/h20/run768.sh start 2>&1 | tee -a "$RUN/formal.log"
```

在另一终端用相同仓库、环境和绝对 `MET_CONFIG` 执行 `bash scripts/h20/run768.sh status`。首次跟踪至第 1 轮完整验证结束，核实 `global_step=114`、`best.ckpt` 能回读、进程仍健康且各卡稳态显存达标。汇报作业号、首轮日志、耗时、预计剩余时间与 GPU 小时。正式训练按轮监控 `formal_4gpu/events.jsonl` 和 `logs/*/metrics.csv`。基线的进度导出脚本固定按 127 次更新校验，不用于本实验。

若需正常暂停，使用相同配置运行 `bash scripts/h20/run768.sh pause`，等待本轮验证、保存和进程退出。原目录、原配置再次 `start` 会从最近有效断点恢复完整状态。不要把 `source.ckpt` 放进正式 checkpoints 目录。若已有作业在跑、签名不符、断点损坏或已达到停止条件，禁止重复启动、删档重跑或绕开检查。

### 完成 50 轮后统一评估 12 步预报

**等待正式微调作业正常结束并释放训练资源，再启动以下评估。** 第 5、10、15、20、25、30、35、40、45、50 轮只多存一份快照，不额外运行 `eval.py`。暂停、抢占和故障中断时优先恢复训练。若有快照缺失，核实并在报告中列出，保留其余已完成的结果。

在同一仓库、同一 `RUN` 下恢复原环境，使用获分配的单卡 `EVAL_GPU`。先核对正式日志最后一条记录，再串行评估源基线、每 5 轮的快照以及单步验证损失最低的 `best.ckpt`。以相同的前 200 个验证事件做快速对比，并明确标注子集。完整验证集的正式对比另行执行。

```bash
set -euo pipefail
cd "${REPO:?请恢复仓库绝对路径}"
export MET_CONFIG="${RUN:?请恢复本次 RUN 绝对路径}/formal_4gpu.local.yaml"
export EVAL_CFG="$RUN/eval_val_200.local.yaml"
sha256sum -c "$RUN/source.sha256"
python - <<'PY'
import json, os, yaml
from pathlib import Path
from scripts.h20.train768 import production_config
cfg = production_config(os.environ["MET_CONFIG"])
out = Path(os.environ["RUN"]) / "formal_4gpu"
if Path(cfg["train_args"]["output_dir"]).resolve() != out.resolve():
    raise SystemExit("正式输出目录与 RUN 不一致，请核对配置。")
with (out / "events.jsonl").open(encoding="utf-8") as f:
    last = json.loads(f.read().strip().splitlines()[-1])
if (last.get("event"), last.get("epoch"), last.get("global_step"), last.get("reason")) != (
        "epoch", 50, 5700, "max_epochs"):
    raise SystemExit("未确认正式微调完成 50 轮，暂不启动多步评估。")
cfg["eval_args"].update(limit_events=200, use_ema=True)
with open(os.environ["EVAL_CFG"], "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
PY
eval_one() {
    CUDA_VISIBLE_DEVICES="${EVAL_GPU:?请选择获分配的空闲卡}" python eval.py \
        --config "$EVAL_CFG" --checkpoint "$2" --split val --rollout 12 \
        --steps 10 --members 4 --batch-size 1 --seed 42 --output-dir "$RUN/eval/$1"
}
ckpts="$RUN/formal_4gpu/checkpoints"
test -s "$ckpts/best.ckpt"
eval_one baseline "$RUN/source.ckpt"
best_match=""
for n in {5..50..5}
do
    name=$(printf 'epoch_%03d' "$n")
    file="$ckpts/$name.ckpt"
    if [[ ! -s "$file" ]]
    then
        echo "缺少快照，跳过并记录 $file" >&2
        continue
    fi
    eval_one "$name" "$file"
    if cmp -s "$file" "$ckpts/best.ckpt"
    then
        best_match="$name"
    fi
done
if [[ -n "$best_match" ]]
then
    echo "best.ckpt 与 $best_match 完全相同，复用该轮结果" | tee "$RUN/eval/best_match.txt"
else
    eval_one best "$ckpts/best.ckpt"
fi
```

各组使用同一单模型命令，`--compare-config` 仅支持 MeT 与 Looped-DiT 组合。核对窗口数、事件范围和集合种子一致，汇总 CSI-M、16×16 池化 CSI-M、FSS、CRPS，重点列出 +5、+30、+60 分钟和全时效均值及相对基线的差值。单步 `val_loss` 最低的轮次与一小时预报表现最好的轮次分别报告。

## 6. 回传给管理员的中文结果

先写一句明确结论「四卡已启动，作业号……」或「未启动，原因……」。请填实测结果，缺项注明原因。先回传开训决定和首轮验收。微调完成后再报告第 50 轮的进度、断点清单与统一预报对比结果。

| 项目 | 双卡 | 四卡 |
|---|---:|---:|
| GPU 列表、每 rank worker、累积次数 | | |
| 纯加载窗口/秒，取批等待 p50 / p95 毫秒 | | |
| GPU 驻留训练窗口/秒，毫秒/更新 | | |
| 真实微调窗口/秒，毫秒/更新，取批等待 p50 / p95 | | |
| 供数比、每张卡稳态显存中位数 / 峰值、计算利用率 | | |
| CPU、主存和共享内存峰值、I/O 等待、swap | | |
| K=1/3/12、梯度、验证、异常及调优前后差异 | | |

附上 Git SHA、源 checkpoint 路径与哈希、训练配置、测速日志、加速比与效率、断点恢复证据、正式输出目录、查看状态和安全暂停命令。预估训练时间用实测完整一轮的墙钟时间，分开报告训练、验证和保存开销。不要把短测速度当作正式训练结果。

---

## 附录｜第 4 节使用的本地测速脚本

完成第 2 节并设置 `RUN` 后，在仓库根目录执行下面的代码块一次。它只在本次目录创建脚本，不改仓库。然后回到第 4 节执行测速。若新 main 改变了训练接口，请在 `$RUN` 内适配并记录差异，保留原实验与计时口径。

每行四列 K 分别对应每组连续四个全局分片。双卡把每列连续使用两次，四卡一次。计时的两个五更新周期按相反列序配对，抵消 25 和 26 样本微批的权重差异。`real` 和 `cached` 仅替换本进程的计时、采样和数据入口，仍执行仓库的训练逻辑及显存检查。`save/resume` 保持随机 K 和完整的保存机制。

```bash
cat > "$RUN/bench.py" <<'PY'
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Subset, default_collate
import scripts.h20.train768 as h

kind, root = sys.argv[1:]
rank = int(os.environ["LOCAL_RANK"])
world = int(os.environ["WORLD_SIZE"])
assert world in (2, 4) and int(os.environ["LOCAL_WORLD_SIZE"]) == world
assert kind in ("load", "cached", "real", "save", "resume")
torch.cuda.set_device(rank)
cfg = h.production_config(os.environ["MET_CONFIG"])
t = cfg["train_args"]
recover = kind in ("save", "resume")
out = Path(root).resolve() / ("restart" if recover else kind)
assert out.parent.parent == Path(os.environ["RUN"]).resolve()
assert out != Path(t["output_dir"]).resolve()
if kind == "resume":
    assert (out/"checkpoints/last.ckpt").is_file()
else:
    assert not out.exists(), out
t.update(output_dir=str(out), max_epochs=2 if recover else 1, milestones=[])
acc = h.accumulation(world)
warm, total = 5 * acc, 15 * acc
waits = []
full = h.datasets

def subset(c):
    tr, va = full(c)
    order = torch.randperm(len(tr), generator=torch.Generator().manual_seed(t["seed"]))
    ids = order[:(2 if recover else 15)*h.EFFECTIVE].tolist()
    return Subset(tr, ids), Subset(va, range(h.EFFECTIVE))

def boundary(i):
    global start, tick
    if i == warm:
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.synchronize()
        start, tick = time.time(), time.perf_counter()
    if i == total:
        torch.cuda.synchronize()
        seconds = time.perf_counter() - tick
        print("BENCH " + json.dumps(dict(kind=kind, rank=rank, pid=os.getpid(),
              start=start, end=time.time(), seconds=seconds, workers=t["num_workers"],
              wait_ms=np.percentile(waits, [50,95]).tolist() if waits else None)), flush=True)

if kind == "load":
    dist.init_process_group("nccl")
    tr, _ = subset(cfg)
    batches = h.WindowBatches(tr, rank, world, t["seed"], True)
    loader = h.DataLoader(tr, batch_sampler=batches, num_workers=t["num_workers"],
                          pin_memory=True, persistent_workers=t["num_workers"] > 0)
    it = iter(loader)
    for i in range(total):
        tic = time.perf_counter()
        batch = next(it)
        if i >= warm:
            waits.append((time.perf_counter()-tic)*1000)
        boundary(i+1)
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(0)

rows = [(1,12,2,1), (4,1,1,9), (2,3,6,1), (1,2,3,4), (3,1,1,2)]

class BenchModel(h.PlanMeT):
    def _sample_rollout(self, batch_idx):
        u, j = divmod(batch_idx, acc)
        row = rows[u % 5]
        if (u // 5) % 2:
            row = row[::-1]
        return row[j // (4 // world)]

class BenchLoader(h.DataLoader):
    def __iter__(self):
        if not self.batch_sampler.sampler.shuffle:
            yield from super().__iter__()
        elif kind == "cached":
            cache = {}
            for ids in self.batch_sampler:
                n = len(ids)
                if n not in cache:
                    b = default_collate([self.dataset[i] for i in ids])
                    cache[n] = [a.cuda(rank) for a in b]
                yield cache[n]
        else:
            it = super().__iter__()
            for i in range(len(self)):
                tic = time.perf_counter()
                b = next(it)
                if i >= warm:
                    waits.append((time.perf_counter()-tic)*1000)
                yield b

class BenchStorage(h.Storage):
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        boundary(batch_idx+1)

    def on_train_epoch_end(self, trainer, pl_module):
        self.probe = True
        super().on_train_epoch_end(trainer, pl_module)

h.datasets = subset
if not recover:
    h.PlanMeT, h.DataLoader, h.Storage = BenchModel, BenchLoader, BenchStorage
h.run(cfg, world, rank, "train", out, pause_epoch=1 if recover else None)
PY
```
