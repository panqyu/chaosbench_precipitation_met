# MeT-768 Fourier AP 单步微调｜服务器执行单（50 轮）

> **给管理员**　请把这份文件完整转发给服务器 Agent，附上「请执行这组独立的 Fourier AP 微调，AP 权重为 0.15。先核对基线并做双卡和四卡实测，达标后启动四卡训练，回传作业号和测速表。已有 Rollout 作业照常运行，资源冲突就排队。50 轮全部结束后再统一评估。」如果有上一组的作业号或目录，请一并附上，方便 Agent 找到相同的起始权重。

## 给服务器 Agent 的任务

先通读全文，随后在获分配的 Linux H20 服务器实际执行。**只新增一组单步 FM + Fourier AP 微调**。本单取代早期 20 轮 AP 方案。请使用独立目录、作业名和 GPU 配额，不暂停、改写或复用正在运行的 Rollout 作业及其训练断点。若两组共用节点，错开测速，避免磁盘、CPU 或 GPU 争用影响判断。

| 项目 | 执行要求 |
|---|---|
| 模型 | 完整 MeT-768，18 层，16 头，记忆层 6、12，可训练参数 133,974,288 个 |
| 训练目标 | 真实 SEVIR VIL latent，13 帧输入，预测未来 1 帧。一次速度前向，`train_loss = train_fm_loss + 0.15 × train_ap_loss`。AP 输入为 `noise + v_pred` 和单帧真值 |
| 关闭项 | `rollout_weight: 0.0`，不启用随机 Rollout、固定两步损失或深监督。`eval_args.rollout: 12` 只在训练结束后的预报评估中使用 |
| 初始权重 | 与随机 Rollout 组共用原始单步基线 EMA 快照，分别初始化在线网络与 EMA。全新 AdamW、轮次、优化器步数和早停计数 |
| 优化 | 全参数，学习率 `1e-5`，权重衰减 `1e-4`，梯度裁剪 1.0，BF16 混合精度，EMA 0.999，种子 42，有效批量 408 |
| 保存 | **50 轮**，`patience: 50`。每轮用 EMA 单步速度 MSE 做验证，按 `val_loss` 保存 `best.ckpt`，每 2 轮更新 `last.ckpt`，每 5 轮独立保存一次，共 10 份快照 |

AP 每轮 127 次更新，50 轮共 **6,350 次更新**。随机 Rollout 每轮需保留 12 帧未来标签，可用窗口较少，50 轮共 5,700 次更新。两组对齐训练轮数，报告时分列更新次数和 GPU 小时。**训练期间不跑额外的 12 步评估。**

## 1. 获取 GitHub main，确认资源与原始基线

由 Agent 定位原部署的 `SEVIR_BASE` 并先导出绝对路径。以下 Bash 命令在同一环境分阶段执行。进入可写工作目录后新建副本，保留所有旧工作区。

```bash
set -euo pipefail
checkout="met-ap-$(date +%Y%m%d-%H%M%S)"
git clone --branch main --single-branch https://github.com/panqyu/chaosbench_precipitation_met.git "$checkout"
cd "$checkout"
export REPO="$PWD"
git status --short --branch
git rev-parse HEAD origin/main
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)"
git merge-base --is-ancestor fb56cca8ab2205086b0032100295a8dad674d46b HEAD
test -f configs/met_sevir_768_ap.yaml
nvidia-smi
nvidia-smi topo -m
nproc
free -h
df -h . /dev/shm
```

核对 `docs/h20_sevir.md`、`docs/met_training.md`、旧训练配置和作业记录。新版 main 须包含 `fb56cca` 且接口兼容。不要执行旧 AP 文档里的补丁。新 clone 的 `.sevir` 可能为空，按原部署修正下列路径。

1. 请在单独的新 shell 中操作。找到配对的随机 Rollout 任务后，将其 `met_768_rollout_…` 目录的绝对路径导出为 `ROLLOUT_RUN`。只读使用根目录的 `source.ckpt` 和 `source.sha256`，这是开始微调前保存的原始基线。不要使用其 `formal_4gpu/checkpoints/` 下的权重。若有多个候选，用作业记录或 SHA 确认，不按修改时间猜测。
2. 如果尚未启动配对任务，使用已核实的原始 MeT-768 基线 `best.ckpt`。记录其 SHA-256 供另一组核对。若已有配对实验但无法确认同源，先排查并报告，避免静默切换到已更新的基线。
3. 只使用来源可信的单步 MeT-768 checkpoint，核对旧日志、轮次、步数及最优验证记录。禁用随机初始化。保留旧数据、环境和权重。不要向 GitHub 推送服务器配置、补丁或模型。

```bash
BASE=$(realpath "${SEVIR_BASE:?请先定位原部署并导出 SEVIR_BASE}")
export BASE
source "$BASE/env/met-sevir/bin/activate"
export BASE_CFG="$BASE/result/configs/met_sevir_768_h20.yaml"
test -r "$BASE_CFG"
if [[ -n "${ROLLOUT_RUN:-}" ]]
then
    test -r "$ROLLOUT_RUN/source.sha256"
    SOURCE="$ROLLOUT_RUN/source.ckpt"
    expected=$(awk 'NR==1 {print $1}' "$ROLLOUT_RUN/source.sha256")
else
    SOURCE="$BASE/result/runs/met_sevir_768/checkpoints/best.ckpt"
    expected=$(sha256sum "$SOURCE" | cut -d' ' -f1)
fi
test -r "$SOURCE"
RUN=$(mktemp -d "$BASE/result/runs/met_768_ap50_XXXXXXXX")
export RUN SOURCE
export MET_CONFIG="$RUN/formal_ap_4gpu.local.yaml"
git rev-parse HEAD > "$RUN/commit.txt"
df -h "$RUN"
cp --reflink=auto "$SOURCE" "$RUN/source.ckpt"
cmp "$SOURCE" "$RUN/source.ckpt"
sha256sum "$RUN/source.ckpt" | tee "$RUN/source.sha256"
test "$(cut -d' ' -f1 "$RUN/source.sha256")" = "$expected"
printf '%s\n' "$REPO" "$BASE_CFG" "$SOURCE" "$MET_CONFIG" > "$RUN/paths.txt"
python -m unittest discover -s tests -v 2>&1 | tee "$RUN/tests.log"
```

- 记录节点、GPU 型号与 UUID、版本、互联、CPU 亲和性、容器 CPU/RAM 配额、磁盘和共享内存余量。建议预留至少 45 GiB 用于源快照、正式与短测断点、临时写入及日志。
- 从调度器授权的设备中设置并导出 `GPU4` 和 `GPU2`，用逗号分隔。双卡取四卡子集，先双卡、后四卡，实测时避免其他作业争用。不要凭空假定卡号。若只获两卡，先完成双卡部分，记录四卡待测。

## 2. 生成本次 AP 专用入口及配置

**不要直接用 `configs/met_sevir_768_ap.yaml` 或通用 `train.py` 开训。** 在 `fb56cca`，AP 模板默认 300 轮、学习率 `1e-4`，H20 入口只为随机 Rollout 执行基线初始化。下方从已核验的提交导出独立运行副本，仅在 `$RUN/code` 中适配计划、预检和首次加载条件。沿用仓库已有的 `load_baseline_ema`、损失、分片与断点逻辑。若接口发生变化，先核对差异并在隔离副本中适配、复测。不要跳过权重加载或改动其他作业。

```bash
mkdir "$RUN/code"
git archive HEAD scripts/h20 met_lfm configs/met_sevir_768_ap.yaml eval.py | tar -x -C "$RUN/code"
cd "$RUN/code"
export PYTHONPATH="$RUN/code${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
from pathlib import Path
p = Path("scripts/h20/train768.py")
src = p.read_text(encoding="utf-8")
def replace_once(old, new):
    global src
    if src.count(old) != 1:
        raise RuntimeError("H20 source changed, review before training: " + old[:80])
    src = src.replace(old, new)

replace_once('''    if steps:
        required.update(max_epochs=50, patience=50, milestones=list(range(5, 51, 5)))
        if steps[-1] != 12 or not t.get("warm_start_checkpoint") or cfg["data_args"]["out_frames"] != 1:
            raise ValueError("Expected a 12-lead MeT fine-tuning plan with a baseline checkpoint.")''',
'''    if (steps or not t.get("warm_start_checkpoint") or model.get("backbone", "met") != "met"
            or model.get("fourier_ap_weight") != 0.15 or model.get("rollout_weight", 0) != 0
            or model.get("deep_supervision", False) or model["learning_rate"] != 1e-5
            or cfg["data_args"]["in_frames"] != 13 or cfg["data_args"]["out_frames"] != 1):
        raise ValueError("Expected single-step MeT Fourier AP fine-tuning with a baseline EMA.")
    required.update(max_epochs=50, patience=50, milestones=list(range(5, 51, 5)))''')
replace_once('if resume is None and model.rollout_steps and not Path(',
             'if resume is None and not Path(')
replace_once('if model.rollout_steps and resume is None and not cpu:',
             'if resume is None and not cpu:')
compile(src, str(p), "exec")
p.write_text(src, encoding="utf-8")
PY
diff -u "$REPO/scripts/h20/train768.py" scripts/h20/train768.py > "$RUN/ap_runner.diff" || test "$?" -eq 1
test -s "$RUN/ap_runner.diff"
sha256sum scripts/h20/train768.py scripts/h20/run768.sh met_lfm/*.py eval.py > "$RUN/code.sha256"
```

检查 `ap_runner.diff` 仅包含上述适配。**此后所有命令在 `$RUN/code` 下执行**。正式作业、短测和断点恢复必须使用同一版入口。切换终端后恢复原 Python 环境和绝对路径变量。下方复用基线 YAML 解析后的真实数据路径，新配置和评估输出均在本次 `RUN` 内。

```bash
python - <<'PY'
import os, yaml
from pathlib import Path
from met_lfm.config import load_config
from scripts.h20 import train768 as h
run = Path(os.environ["RUN"]).resolve()
assert Path(h.__file__).resolve() == run/"code/scripts/h20/train768.py"
base = load_config(os.environ["BASE_CFG"])
cfg = load_config("configs/met_sevir_768_ap.yaml")
m, t, old = cfg["model_args"], cfg["train_args"], base["model_args"]
for k in ("dim", "depth", "num_heads", "memory_layers", "memory_dim", "patch_size", "latent_size"):
    assert old[k] == m[k], k
assert old.get("backbone", "met") == "met" and not old.get("rollout_mode")
assert not old.get("rollout_weight") and not old.get("fourier_ap_weight")
m["fourier_ap_weight"] = 0.15
assert m["rollout_weight"] == 0 and m["sample_steps"] == 10
assert t["seed"] == 42 and m["fm_sigma"] == .01 and m["ema_decay"] == .999
cfg["data_args"] = base["data_args"]
m.update(learning_rate=1e-5, vae_checkpoint_path=old["vae_checkpoint_path"])
t.update(warm_start_checkpoint=str(run / "source.ckpt"), output_dir=str(run / "formal_ap_4gpu"),
         max_epochs=50, patience=50, milestones=list(range(5,51,5)))
cfg["eval_args"]["output_dir"] = str(run / "eval_ap")
with open(os.environ["MET_CONFIG"], "x", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
h.production_config(os.environ["MET_CONFIG"])
PY
sha256sum -c "$RUN/source.sha256"
sha256sum -c "$RUN/code.sha256"
bash scripts/h20/run768.sh check 2>&1 | tee "$RUN/check.log"
```

核对 `vil_latent/{storm,random}`、时间戳、训练和验证时间划分、归一化统计量及 FlowCast AE。首次应为 `resume=null`、`next_epoch=1`，训练 **51,447** 个窗口、验证 **13,710** 个窗口、每轮 **127** 次更新、尾批 **39** 个窗口。若看到 46,411 个训练窗口或每轮 114 次更新，立即检查是否误用了随机 Rollout 配置。`check` 只检查源文件存在，下一节核验实际加载结果。

## 3. 验收前向、AP 梯度与真实训练

在授权卡上运行以下单卡检查，使用完整 MeT-768 和真实单个窗口。验证两套网络与原始 EMA 逐张量一致、单次前向同时计算 FM 和 AP、加权 AP 对速度头的梯度有限且非零、AdamW 与 EMA 确实更新，并检查验证阶段只计算 FM。测试结束后释放模型，不保存短测权重。

```bash
: "${GPU2:?请先导出获分配的两张卡}"
export GPU1="${GPU2%%,*}"
CUDA_VISIBLE_DEVICES="$GPU1" python -u - <<'PY' 2>&1 | tee "$RUN/forward.log"
import os, torch
from unittest.mock import patch
import met_lfm.model as core
from scripts.h20.train768 import PlanMeT, production_config, build_train_dataset
cfg = production_config(os.environ["MET_CONFIG"])
t = cfg["train_args"]
m = PlanMeT(cfg["model_args"], cfg["data_args"])
m.load_baseline_ema(t["warm_start_checkpoint"], t["output_dir"])
ck = torch.load(t["warm_start_checkpoint"], map_location="cpu", mmap=True, weights_only=True)
print("baseline epoch,step", ck.get("epoch"), ck.get("global_step"))
for key, w in m.velocity.state_dict().items():
    assert torch.equal(w, ck["state_dict"]["ema."+key]) and torch.equal(w, m.ema.state_dict()[key])
del ck
assert m.fourier_ap_weight == 0.15 and not (m.rollout_steps or m.rollout_weight or m.deep_supervision)
torch.manual_seed(42)
m.cuda().train()
x, y = [torch.from_numpy(a)[None].cuda() for a in build_train_dataset(cfg)[0]]
assert x.shape == (1,13,4,48,48) and y.shape == (1,1,4,48,48)
opt = m.configure_optimizers()
w, avg = m.velocity.velocity_head[1].weight, m.ema.velocity_head[1].weight
original_ap = core.fourier_ap_loss
def trace_ap(*args):
    global ap
    ap = original_ap(*args)
    return ap

with (patch.object(m, "_log_train_terms") as log, patch.object(m, "forecast_latents") as gen,
      patch.object(m, "_flow_step", wraps=m._flow_step) as fm,
      patch.object(core, "fourier_ap_loss", side_effect=trace_ap) as spec):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = m._flow_loss((x,y), m.velocity, train_aux=True)
    assert fm.call_count == spec.call_count == 1 and gen.call_count == 0
    terms = log.call_args.args[0]
    assert set(terms) == {"train_fm_loss", "train_ap_loss"}
    torch.testing.assert_close(loss.detach(), terms["train_fm_loss"] + 0.15 * terms["train_ap_loss"])
    g = torch.autograd.grad(0.15 * ap, w, retain_graph=True)[0]
    assert torch.isfinite(g).all() and g.norm() > 0 and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in m.velocity.parameters())
    norm = torch.nn.utils.clip_grad_norm_(m.velocity.parameters(), 1., error_if_nonfinite=True)
    prev, before = w.detach().clone(), avg.clone()
    m.optimizer_step(0, 0, opt)
    assert norm > 0 and not torch.equal(w, prev) and not torch.equal(avg, before)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        val = m._flow_loss((x,y), m.ema)
    assert torch.isfinite(val) and spec.call_count == 1 and gen.call_count == 0
    print("PASS", {k:v.item() for k,v in terms.items()}, "total", loss.item(),
          "weighted_AP_head_grad", g.norm().item(), "EMA_FM", val.item())
PY
```

依次执行两组原生 `probe`。每次独立从同一份源权重开始，执行 3 次完整更新和 408 个验证窗口，不保存正式权重。先定义函数，再逐组执行，确认上一组进程退出并释放资源。`set -e` 可能在报错后结束当前 shell，请保留日志，恢复环境后从失败的阶段重试。若双卡仅显存占用不足，单独完成四卡实测并回报差异。权重、数值或训练逻辑错误必须先修复。

```bash
probe_cards() {
    sha256sum -c "$RUN/source.sha256"
    CUDA_VISIBLE_DEVICES="$2" bash scripts/h20/run768.sh probe 2>&1 |
        tee "$RUN/probe_${1}gpu_$(date +%s).log"
}
probe_cards 2 "${GPU2:?请设置授权双卡列表}"
probe_cards 4 "${GPU4:?请设置授权四卡列表}"
```

核对每个 rank 的 `MeT warm start from baseline EMA` 都指向本次 `source.ckpt`，首次 `global_step=0`，三次更新后为 3。检查 `formal_ap_4gpu/probe.*/logs/*/metrics.csv`。

- `train_fm_loss`、`train_ap_loss`、`train_loss`、`val_loss` 都应有限，AP 项正常参与训练，无 `train_rollout_k` 或 `train_rollout_loss`。
- 用各自按样本加权的 epoch 值复核 `train_loss ≈ train_fm_loss + 0.15 × train_ap_loss`。CSV 中 AP 是未加权的原值。不要用 DDP 已缩放的单个返回值代替全局均值。
- 检查 NaN、Inf、缺失梯度、OOM、NCCL 超时或卡顿。原生 `probe` 验证流程，正式吞吐由下节独立测量。

## 4. 双卡和四卡测速、调优及断点验收

**先执行文末附录生成 `$RUN/bench.py`，再回到这里。** 测速覆盖同一批真实样本及相同打乱顺序。双卡每次更新累积 8 个微批，四卡累积 4 个，单卡每批 25 或 26 个窗口。两种卡数每次都处理 408 个窗口，训练始终使用单步 FM + AP。

- 每组预热 5 次完整更新，再计时 20 次，即 8,160 个窗口。先记录默认参数，调优后重新测量。临界结果或受缓存影响较大时，交换运行顺序并重复，报告中位数。
- `load` 测 CPU 读取 Zarr、解压、归一化和组批的速度。`cached` 预先将两种实际大小的微批留在各卡，测去掉供数开销后的微调速度。`real` 使用正常 DataLoader 和主机到 GPU 传输。后两组均含真实前向、反传、梯度累积、DDP、裁剪、AdamW 和 EMA。三组均独立启动。
- 在各进程的 `BENCH` 行取最慢 rank 的 `seconds`。全局吞吐为 `8160 / max(seconds)` 窗口/秒，每次更新耗时为 `1000 × max(seconds) / 20` 毫秒。`wait_ms` 为调用下一批的主机等待 p50/p95，异步重叠时不能直接当作 GPU 空闲时间。排除初始化、验证和写盘。另报验证耗时和缓存冷热状态。

```bash
export PYTHONPATH="$RUN/code${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLOSC_NTHREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True TORCH_NCCL_ASYNC_ERROR_HANDLING=1
bench_case() {
    local n="$1" cards="$2" kind="$3" dest="$4"
    sha256sum -c "$RUN/source.sha256"
    sha256sum -c "$RUN/code.sha256"
    if [[ "$kind" == "save" ]]; then test ! -e "$dest/restart"; fi
    if [[ "$kind" == "real" || "$kind" == "cached" ]]; then test ! -e "$dest/$kind"; fi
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
4. 修改 `$MET_CONFIG` 的 `train_args.num_workers` 后重测并记录每组配置。`batch_size: 26` 是上限，真实微批由 `WindowBatches` 切分。PyTorch 分配上限是 0.84，不能靠改大上限来证明显存利用率。先优化实际供数和有效计算，保持 408、AP 权重、精度和显存门槛不变。若必须更改分片，先报告实测占用和建议方案，暂缓正式开训。
5. 计算每组供数比 `S_real / S_cached`，其中 S 为全局吞吐。四卡建议 **≥ 90%** 且无持续等待。比较 `S_real(4) / S_real(2)` 和并行效率（加速比除以 2）。供数不足先排查读取、解压、CPU、网络存储和传输，供数达标但扩展差则检查互联、NCCL 和负载不均。调优后用最终参数重跑四卡 `probe` 和测速。

**四卡保存与恢复**　在独立目录调用附录的 `save` 和 `resume`，同一目录连续执行。使用完整单步 FM + AP 训练路径，每轮 816 个训练窗口和 408 个验证窗口。第一轮主动暂停，第二次应从第 2 轮、`global_step=2` 恢复至 4，不能再次从源 EMA 初始化。核对 `last.ckpt`、EMA、AdamW 步数、早停状态及完整回读。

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
- [ ] 已离开测速进程。正式作业恢复全量数据、单步 FM + 0.15 × AP 和固定 50 轮计划。`$RUN/formal_ap_4gpu/checkpoints` 无旧断点，首次 `check` 仍为 `resume=null`。调度时长与存储余量足够。

在调度器作业或持久 tmux 会话中运行。显式传入已记录的 `RUN`、`GPU4` 绝对路径或设备列表并激活原环境。请用 AP 专用入口和绝对 `MET_CONFIG`。不要在一次性 SSH 前台会话里留下无人管理的任务。

```bash
set -euo pipefail
cd "${RUN:?请恢复 AP 实验的 RUN 绝对路径}/code"
export PYTHONPATH="$RUN/code${PYTHONPATH:+:$PYTHONPATH}"
export MET_CONFIG="${RUN:?请恢复本次 RUN 绝对路径}/formal_ap_4gpu.local.yaml"
export CUDA_VISIBLE_DEVICES="${GPU4:?请确认调度器分配的四张卡}"
test -r "$MET_CONFIG"
sha256sum -c "$RUN/code.sha256"
sha256sum -c "$RUN/source.sha256"
bash scripts/h20/run768.sh check
```

确认上述预检符合本次开训或续训目标后，在同一持久会话执行。

```bash
bash scripts/h20/run768.sh start 2>&1 | tee -a "$RUN/formal.log"
```

在另一终端进入 `$RUN/code`，使用相同环境和绝对 `MET_CONFIG` 执行 `bash scripts/h20/run768.sh status`。首次跟踪至第 1 轮完整验证结束，核实 `global_step=127`、`best.ckpt` 能回读、进程仍健康且各卡稳态显存达标。汇报作业号、首轮日志、耗时、预计剩余时间与 GPU 小时。正式训练按轮监控 `$RUN/formal_ap_4gpu/events.jsonl` 和 `$RUN/formal_ap_4gpu/logs/*/metrics.csv`。每轮记录训练总损失、FM、原始与加权 AP、EMA 单步验证损失。若发现 AP 权重不对或权重初始化错误，暂停排查。

若需正常暂停，使用相同配置运行 `bash scripts/h20/run768.sh pause`，等待本轮验证、保存和进程退出。恢复时复用本次 `RUN`、`code` 和正式 YAML，不重新创建目录或复制基线。原目录、原配置再次 `start` 会从最近有效断点恢复完整状态。不要把 `source.ckpt` 放进正式 checkpoints 目录。若已有作业在跑、签名不符、断点损坏或已达到停止条件，禁止重复启动、删档重跑或绕开检查。

### 完成 50 轮后统一评估 12 步预报

**等待正式微调作业正常结束并释放训练资源，再启动以下评估。** 第 5、10、15、20、25、30、35、40、45、50 轮只多存一份快照，不额外运行 `eval.py`。暂停、抢占和故障中断时优先恢复训练。若有快照缺失，核实并在报告中列出，保留其余已完成的结果。

在 AP 的 `$RUN/code` 下恢复原环境，使用获分配的单卡 `EVAL_GPU`。先核对正式日志最后一条记录，再串行评估源基线、每 5 轮的快照以及单步验证损失最低的 `best.ckpt`。以相同的前 200 个验证事件做快速对比，并明确标注子集。完整验证集的正式对比另行执行。

```bash
set -euo pipefail
cd "${RUN:?请恢复 AP 实验的 RUN 绝对路径}/code"
export PYTHONPATH="$RUN/code${PYTHONPATH:+:$PYTHONPATH}"
export RUN
export MET_CONFIG="$RUN/formal_ap_4gpu.local.yaml"
export EVAL_CFG="$RUN/eval_val_200.local.yaml"
sha256sum -c "$RUN/code.sha256"
sha256sum -c "$RUN/source.sha256"
python - <<'PY'
import json, os, yaml
from pathlib import Path
from scripts.h20.train768 import production_config
cfg = production_config(os.environ["MET_CONFIG"])
out = Path(os.environ["RUN"]) / "formal_ap_4gpu"
if Path(cfg["train_args"]["output_dir"]).resolve() != out.resolve():
    raise SystemExit("正式输出目录与 RUN 不一致，请核对配置。")
with (out / "events.jsonl").open(encoding="utf-8") as f:
    last = json.loads(f.read().strip().splitlines()[-1])
if (last.get("event"), last.get("epoch"), last.get("global_step"), last.get("reason")) != (
        "epoch", 50, 6350, "max_epochs"):
    raise SystemExit("未确认正式微调完成 50 轮，暂不启动多步评估。")
cfg["eval_args"].update(limit_events=200, use_ema=True)
with open(os.environ["EVAL_CFG"], "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
PY
eval_one() {
    CUDA_VISIBLE_DEVICES="${EVAL_GPU:?请选择获分配的空闲卡}" python eval.py \
        --config "$EVAL_CFG" --checkpoint "$2" --split val --rollout 12 \
        --steps 10 --members 4 --batch-size 1 --seed 42 --output-dir "$RUN/eval_ap/$1"
}
ckpts="$RUN/formal_ap_4gpu/checkpoints"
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
    echo "best.ckpt 与 $best_match 完全相同，复用该轮结果" | tee "$RUN/eval_ap/best_match.txt"
else
    eval_one best "$ckpts/best.ckpt"
fi
```

各组使用同一单模型命令，`--compare-config` 仅支持 MeT 与 Looped-DiT 组合。核对窗口数、事件范围和集合种子一致，汇总 CSI-M、16×16 池化 CSI-M、FSS、CRPS，重点列出 +5、+30、+60 分钟和全时效均值及相对基线的差值。单步 `val_loss` 最低的轮次与一小时预报表现最好的轮次分别报告。若随机 Rollout 组已有同源、同协议的评估结果，复用其指标列出基线、AP 和随机 Rollout 三组差异。明确 AP 与 Rollout 两组的实际更新数及计算量不同，避免根据两个训练总损失直接比较模型。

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
| FM、原始 AP、加权 AP、总损失、梯度和验证结果 | | |

附上 Git SHA、`ap_runner.diff`、源 checkpoint 路径与哈希、训练配置、测速日志、加速比与效率、断点恢复证据、正式输出目录、查看状态和安全暂停命令。预估训练时间用实测完整一轮的墙钟时间，分开报告训练、验证和保存开销。不要把短测速度当作正式训练结果。

---

## 附录｜第 4 节使用的本地测速脚本

完成第 2 节并设置 `RUN` 后，在 `$RUN/code` 执行下面的代码块一次。它只在本次目录创建脚本，不改仓库。然后回到第 4 节执行测速。若新 main 改变了训练接口，请在 `$RUN` 内适配并记录差异，保留原实验与计时口径。

`real` 和 `cached` 沿用 AP 专用入口的 `PlanMeT`，仅在本次进程替换计时与数据加载部分，保留原始训练和显存检查。`save/resume` 使用原先的保存机制。附录不改变正式作业的代码。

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
t.update(output_dir=str(out), max_epochs=2 if recover else 1, milestones=[])
acc = h.accumulation(world)
warm, total = 5 * acc, 25 * acc
waits = []
full = h.datasets

def subset(c):
    tr, va = full(c)
    order = torch.randperm(len(tr), generator=torch.Generator().manual_seed(t["seed"]))
    ids = order[:(2 if recover else 25)*h.EFFECTIVE].tolist()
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
    h.DataLoader, h.Storage = BenchLoader, BenchStorage
h.run(cfg, world, rank, "train", out, pause_epoch=1 if recover else None)
PY
```
