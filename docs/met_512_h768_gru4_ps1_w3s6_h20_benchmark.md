# H20 八卡补测单｜Persistent Swin-MeT · D512-H768 · 四处 GRU · PS1 · W3S6

**八卡训练测试已完成。本次仅调整 `val_loss` 的计算方式，补测一次新版验证耗时即可。** 沿用原有训练速度、显存、BS 和梯度累积结果。请服务器 Agent 跳过 BS 扫描、激活重计算对比、训练复测及 12 步 rollout。若已有同口径的八卡 W3S6 全量验证记录，直接用它更新报告。否则按下文运行一次验证。提交报告后停止，正式训练方案由负责人决定。

## 1. 沿用的八卡实测结果

下表来自上次 H20 八卡测试报告。单卡 BS 为实际微批大小，吞吐量为八卡合计。每次完整更新固定 408 个窗口，每轮训练 48,929 个窗口。三组使用相同的模型结构和训练损失函数。

| 已测方案 | 每卡 BS | 梯度累积 | 单卡显存 | 吞吐量（窗口/秒） | 训练（分钟/轮） |
|---|---:|---:|---:|---:|---:|
| **关闭重计算（off）** | **5/6** | **9** | **63.12 GiB（66.4%）** | **52.0** | **15.69** |
| 历史分支前 4 块重计算（h4） | 7/8 | 7 | 74.50 GiB（78.4%） | 51.0 | 15.99 |
| 历史分支前 8 块重计算（h8） | 8/9 | 6 | 75.57 GiB（79.5%） | 49.7 | 16.40 |

**按训练速度排序，关闭重计算（off）排第一。** 它在三组中训练最快，显存占用也最低。这里的 5/6 表示每个微批实际分到 5 或 6 个窗口。三组在验证时都关闭梯度和重计算，且使用相同的验证 BS，因此共用一次验证计时。

旧版 off 每轮共 32.56 分钟，其中训练 15.69 分钟，单步验证 0.67 分钟，12 步滚动验证 16.20 分钟。滚动验证占整轮的 49.7%。旧验证合计 16.87 分钟，旧版 300 轮预计 162.8 小时。**上述验证和总时长只用于历史对照。** 新版用一次 W3S6 验证替换两个旧验证环节，旧单步的 0.67 分钟也不能直接套用。

## 2. 本次唯一变化是验证方式

| 项目 | 训练（保持不变） | 新版验证 |
|---|---|---|
| 样本 | 训练集 48,929 个窗口 | 验证集 13,165 个窗口 |
| 输入与监督 | 3 步预热 + 6 步真值监督 | 与训练相同 |
| 损失 | 6 次相邻帧的 FM 速度 MSE 等权平均 | 同一公式，按实际窗口数汇总 |
| 权重与梯度 | 当前权重，监督段反向传播 | 正式训练用 EMA 权重，关闭梯度和 DropPath |

每个窗口取 10 帧真实 SEVIR VIL latent。四处 GRU 从零状态开始，先用 z1–z3 预热，再用 z4–z9 分别监督 z5–z10。两种划分的首窗口都从事件下标 9 开始，首个目标在下标 13。每个监督转移独立采样流时间和噪声，六个目标并行评分。预训练每轮只按 `val_loss` 最小值选最佳权重和早停，rollout 留给后续微调。

模型固定为 48×48×4 latent、patch=1、D=512、18 个 Swin 块、16 头、窗口 8、交替移位 0/4。第 3、6、9、12 块各接一个 H=768 的 GRU，共 71,854,596 个可训练参数。沿用 BF16 混合精度、FM σ=0.01、每卡 4 个加载进程和 95% PyTorch 显存分配上限。

## 3. 只补测验证耗时

在同一台八卡 H20 上，按每卡验证 BS=6 运行一次。预热 2 批后，计时覆盖完整验证集，包含数据读取、传输、前向和损失汇总，排除模型初始化和预热。全局每批 48 个窗口，274 个完整批加 13 个尾批窗口，共 275 批。每个样本只计一次。

补测无需训练权重。随附脚本用固定种子初始化模型，按正式 EMA 验证的前向流程计时。输出的损失仅用于数值检查，不能据此评估预报精度。脚本只读验证集，不加载训练集，不更新参数，不生成预测帧，不保存断点。

令实测验证时长为 **V 分钟**。报告中保留原始训练耗时，三组分别加上同一个 V。以 off 为例，预计每轮为 `15.69 + V` 分钟，300 轮为 `5 × (15.69 + V)` 小时，八卡合计 `40 × (15.69 + V)` 卡时。每轮相对旧版节省 `16.87 − V` 分钟。补测前 V 标为待测，不填假设值。估算未含排队、断点写盘及早停。

## 4. 准备独立目录

使用本 Markdown 原文件和上次 H20 的 `met-sevir` 环境。保留原八卡报告和日志，验证补测使用新目录。文件改名时更新 `DOC`。需要 Python 3.10+、CUDA 版 PyTorch、PyYAML、NumPy、Zarr 2、NCCL、`flock` 和 `nvidia-smi`。已内嵌验证程序，不依赖服务器上旧版训练脚本或 AE 权重。

默认沿用上次 H20 目录。路径变化时预先导出 `SEVIR_BASE`、`VENV`、`ZARR_ROOT`、`ASSETS`。`ASSETS` 指向 MeT 仓库的 `assets/sevir` 目录，只读取时间戳与归一化统计。脚本核对文件摘要。请保留输出的 `RUN` 绝对路径。

~~~bash
set -euo pipefail
DOC="$(realpath met_512_h768_gru4_ps1_w3s6_h20_benchmark.md)"
BASE="$(realpath "${SEVIR_BASE:-/data3/h20_docker_train}")"
VENV="$(realpath "${VENV:-$BASE/env/met-sevir}")"
ZARR_ROOT="$(realpath "${ZARR_ROOT:-$BASE/result/sevir-data-zarr}")"
ASSETS="$(realpath "${ASSETS:-$BASE/result/runs/swin_resume.vsYacGnX/code/assets/sevir}")"
N=8
test -x "$VENV/bin/python"
for split in storm random; do
  for name in ids data; do test -d "$ZARR_ROOT/vil_latent/$split/$name.zarr"; done
done
RUN="$(mktemp -d "$BASE/result/runs/met512_w3s6_val.XXXXXXXX")"
export RUN
echo "RUN=$RUN"
cp "$DOC" "$RUN/task.md"
cd "$RUN"
printf 'export VENV=%q ZARR_ROOT=%q N=%q\n' "$VENV" "$ZARR_ROOT" "$N" > paths.sh
"$VENV/bin/python" - "$ASSETS" <<'PY'
import hashlib, re, sys
from pathlib import Path
doc = Path("task.md").read_text(encoding="utf-8-sig")
blocks = re.findall(r"^### FILE ([\w.]+)\n\n~~~\w+\n(.*?)^~~~$", doc, re.M|re.S)
expected = {
    "spec.yaml": "bd63564e64bb4ae5c60281be0a1649728b1c4a2c6c58a7dac930163b4c33be2a",
    "job.sh": "1b1d3d6dc1071a23cb26985269db67da4192f0c838b58cf4429f15ca2fc50885",
    "worker.py": "f28b479253acb778692bf0f316d5c2fab3475d78f85bfea0fcafd22f15448c2c",
    "network.py": "35e8909becbc3ede0c1895980562a76baaf505c45e07c7fed7398279a07fe194",
    "sevir.py": "4836dd5e00ff1c050c1d54f04c8581f343e42de03ac79acdb582fb4f822b3e4f"
}
assert len(blocks) == len(expected) and {k for k, _ in blocks} == set(expected)
for name, body in blocks:
    assert hashlib.sha256(body.encode()).hexdigest() == expected[name], name
    Path(name).write_bytes(body.encode())
for name, digest in {
    "event_timestamps.json": "d7d1690a44c785b4b675297cbc33ace2be3d64f22b7ae7abc63e22761251fb45",
    "flowcast_latent_stats.json": "06977f9fcab04c12a568dc121b8fb1b0ef197ac1da25db675a11a114f1d8a30a"
}.items():
    body = (Path(sys.argv[1])/name).read_text(encoding="utf-8-sig").encode()
    assert hashlib.sha256(body).hexdigest() == digest, name
    Path(name).write_bytes(body)
PY
bash -n job.sh
sha256sum *.py spec.yaml job.sh paths.sh event_timestamps.json flowcast_latent_stats.json > files.sha256
~~~

## 5. 选择一种提交方式

单机只运行一个 `job.sh`，内部自动拉起多卡进程。使用现场的 H20 资源名、账户和时限，保留调度器分配的 `CUDA_VISIBLE_DEVICES`。不要把两种方式都执行。

**Slurm 集群**使用以下模板。按站点约定补充分区、账户和时限，将 `gpu:h20` 替换为实际 H20 GRES 名称。

~~~bash
source "$RUN/paths.sh"
sbatch --nodes=1 --ntasks=1 --gres="gpu:h20:$N" --cpus-per-task=32 --mem=192G \
  --job-name=met512-w3s6-val --export=ALL,RUN="$RUN" \
  --output="$RUN/scheduler-%j.log" "$RUN/job.sh"
~~~

**已获配独占卡的持久服务器**可在分配范围内后台启动。先确认可见卡恰好是获配的 8 张 H20。

~~~bash
echo "Assigned GPUs: ${CUDA_VISIBLE_DEVICES:?请使用已获配的卡}"
nohup bash "$RUN/job.sh" >> "$RUN/scheduler.log" 2>&1 < /dev/null &
echo "$!" | tee "$RUN/pid.txt"
~~~

提交后跟踪 `scheduler*.log` 和 `gpu.csv`。核对 `validation.json` 中八卡样本总数为 13,165、验证损失有限、计时大于零。若中断或失败，保留日志，标明待测项，避免使用旧验证耗时填补。

## 6. 回传报告后停止

请回传 `report.md`、`results.csv`、`validation.json`、作业号及运行目录。区分历史训练测量、本次验证测量和整轮时间推算。沿用旧报告中的原始训练数据和显存数据，附上新验证耗时及新旧耗时差。无需重新测量训练，无需提交正式训练。

<details>
<summary>附录 · 八卡验证与报告程序，第 4 节自动提取</summary>

仅保留本次验证需要的配置、模型、数据读取与计时程序。模型和数据实现来自 `met_lfm/model.py`、`met_lfm/data.py`。先前的[完整扫描任务单](https://github.com/panqyu/chaosbench_precipitation_met/blob/7d5d8ac095e445f5511d242fbf2a856979e11bc4/docs/met_512_h768_gru4_ps1_w3s6_h20_benchmark.md)仅供查阅，本次请勿执行。

### FILE spec.yaml

~~~yaml
model_args:
  in_frames: 6
  latent_size: 48
  patch_size: 1
  dim: 512
  depth: 18
  num_heads: 16
  window_size: 8
  shift_size: 4
  memory_layers: [3, 6, 9, 12]
  memory_dim: 768
  persistent_memory: true
  drop_path_rate: 0.2
data_args:
  latent_store: vil_latent
  event_type: [storm, random]
  date_train_before: '2019-01-01'
  date_val_before: '2019-06-01'
  stride: {storm: 4, random: 12}
  in_frames: 6
  window_start_offset: 7
  memory_warmup_steps: 3
  supervised_steps: 6
  out_frames: 1
~~~

### FILE job.sh

~~~bash
#!/usr/bin/env bash
set -euo pipefail
cd "${RUN:?set RUN to the extracted directory}"
exec 9>run.lock
flock -n 9 || { echo "Another validation job owns this RUN"; exit 1; }
source ./paths.sh
source "$VENV/bin/activate"
: "${CUDA_VISIBLE_DEVICES:?use assigned H20 GPUs only}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLOSC_NTHREADS=1
export PYTHONUNBUFFERED=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1 PYTORCH_ALLOC_CONF=expandable_segments:True
sha256sum -c files.sha256
python -m py_compile sevir.py network.py worker.py
python - <<'PY'
import json, os, socket, sys
from pathlib import Path
import torch, zarr
from worker import validation_data
n = int(os.environ["N"])
assert n == 8 and torch.cuda.device_count() == n
gpus = [torch.cuda.get_device_properties(i) for i in range(n)]
assert all("H20" in p.name and p.total_memory == gpus[0].total_memory and p.name == gpus[0].name for p in gpus)
uuids = ["GPU-" + str(p.uuid).removeprefix("GPU-") for p in gpus]
assert len(set(uuids)) == n
_, val = validation_data()
x, y = val[0]
assert x.shape == (4,4,48,48) and y.shape == (6,4,48,48)
print(len(val), x.shape, y.shape)
info = dict(gpu=gpus[0].name, gib=gpus[0].total_memory/2**30, uuids=uuids, world=n,
            node=socket.gethostname(), torch=str(torch.__version__), cuda=torch.version.cuda,
            zarr=zarr.__version__, python=sys.version, zarr_root=os.environ["ZARR_ROOT"])
path = Path("environment.json")
if path.exists():
    old = json.loads(path.read_text())
    assert all(info[k] == old[k] for k in info), "Changed conditions. Start in a new RUN"
info["job"] = os.getenv("SLURM_JOB_ID", "local-" + str(os.getppid()))
path.write_text(json.dumps(info, indent=2))
Path("gpu.ids").write_text(",".join(uuids))
print(info)
PY
ids="$(cat gpu.ids)"
nvidia-smi -i "$ids" --query-gpu=uuid,name,driver_version,memory.total,memory.used --format=csv >> hardware.csv
nvidia-smi -i "$ids" --query-gpu=timestamp,uuid,memory.used,utilization.gpu,power.draw,temperature.gpu --format=csv -l 2 >> gpu.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$N" --max-restarts=0 worker.py
test -s results.csv && test -s validation.json && test -s report.md
~~~

### FILE worker.py

~~~python
"""Only the W3S6 validation pass is timed. Training measurements come from the prior report."""
import csv
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader
from network import MeTVelocityNet
from sevir import SEVIRDataset


def validation_data():
    cfg = yaml.safe_load(Path("spec.yaml").read_text(encoding="utf8"))
    args = cfg["model_args"]
    args["memory_layers"] = tuple(args["memory_layers"])
    data = cfg["data_args"]
    data.update(zarr_root=os.environ["ZARR_ROOT"],
                event_timestamps_path="event_timestamps.json",
                latent_stats_path="flowcast_latent_stats.json")
    assert (data["memory_warmup_steps"], data["supervised_steps"]) == (3, 6)
    history = data["memory_warmup_steps"] + 1
    offset = data["window_start_offset"] + data["in_frames"] - history
    window = dict(data, in_frames=history, window_start_offset=offset)
    va = SEVIRDataset(window, "val", latents=True, forecast_frames=data["supervised_steps"])
    assert len(va) == 13165 and va.windows[0][-1] == 9
    return args, va


def fm(predict, target):
    noise = torch.randn_like(target)
    t = torch.rand(len(target), device=target.device)
    x = torch.lerp(noise, target, t[:, None, None, None])
    x = x + 0.01 * torch.randn_like(x)
    return torch.nn.functional.mse_loss(predict(x, t).float(), (target - noise).float())


class Objective(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, h, future):
        seq = torch.cat((h, future), 1)
        return fm(lambda x, t: self.net.predict_transitions(seq[:, :-1], x, t, warmup_steps=3),
                  seq[:, 4:].flatten(0, 1))


def stream(dataset, plan):
    return iter(DataLoader(dataset, batch_sampler=plan, pin_memory=True,
                           num_workers=4, multiprocessing_context="spawn"))


def validation_batches(count, rank, world):
    # Split the last global batch across all ranks without padding or duplicating events.
    batches = []
    for start in range(0, count, 6 * world):
        n, extra = divmod(min(6 * world, count - start), world)
        left = start + rank * n + min(rank, extra)
        batches.append(list(range(left, left + n + (rank < extra))))
    return batches


def write_report(records):
    count = sum(r["windows"] for r in records)
    seconds = max(r["seconds"] for r in records)
    loss = sum(r["loss_sum"] for r in records) / count
    assert count == 13165 and math.isfinite(loss) and math.isfinite(seconds) and seconds > 0
    v = seconds / 60
    info = json.loads(Path("environment.json").read_text())
    result = dict(environment=info, val_windows=count, val_seconds=seconds, val_loss=loss,
                  weights="initialization_seed_42", ranks=records)
    Path("validation.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    # Historical measurements supplied by the H20 operator. No training runs in this job.
    history = [("off", "5/6", 9, 63.12, 52.0, 15.69),
               ("h4", "7/8", 7, 74.50, 51.0, 15.99),
               ("h8", "8/9", 6, 75.57, 49.7, 16.40)]
    lines = ["# H20 八卡 W3S6 验证补测报告", "",
             f"作业 {info['job']}，节点 {info['node']}。本次只测验证，未启动训练。",
             f"全量 {count:,} 窗口，每卡 BS=6，最慢卡用时 **{v:.3f} 分钟**。",
             f"初始权重的 val_loss 为 {loss:.6f}，仅用于数值检查。", "",
             "|方案|每卡 BS|累积|原显存 GiB|原窗口/秒|原训练分钟|新验证分钟|预计分钟/轮|预计 300 轮小时|八卡总卡时|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    with open("results.csv", "w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "train_bs", "accumulation", "prior_gib", "prior_windows_s",
                         "prior_train_min", "measured_val_min", "estimated_epoch_min",
                         "estimated_300h", "estimated_gpu_hours", "saved_min_per_epoch"])
        for name, bs, acc, mem, speed, train in history:
            epoch = train + v
            writer.writerow([name, bs, acc, mem, speed, train, v, epoch, 5*epoch, 40*epoch, 16.87-v])
            lines.append(f"|{name}|{bs}|{acc}|{mem:.2f}|{speed:.1f}|{train:.2f}|{v:.3f}|"
                         f"{epoch:.2f}|{5*epoch:.1f}|{40*epoch:.1f}|")
    lines += ["", f"相对旧验证的 16.87 分钟，每轮预计节省 {16.87-v:.2f} 分钟，共 300 轮预计节省 "
              f"{5*(16.87-v):.1f} 小时。负值表示增加。", "",
              "训练列沿用上次实测，三组共用一次新验证计时。整轮与 300 轮为推算，未计排队、保存和早停。"
              "按训练吞吐优先考虑 off，最终由项目负责人决定。"]
    Path("report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


@torch.no_grad()
def run():
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    assert world == 8 and int(os.environ["RANK"]) == rank
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(0.95, rank)
    assert torch.cuda.is_bf16_supported() and "H20" in torch.cuda.get_device_name(rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    args, va = validation_data()
    torch.manual_seed(42)
    net = MeTVelocityNet(**args)
    assert sum(p.numel() for p in net.parameters()) == 71854596
    model = Objective(net).eval().requires_grad_(False).cuda()
    plan = validation_batches(len(va), rank, world)
    assert len(plan) == 275 and all(plan)
    it = stream(va, plan[:2] + plan)

    def score():
        h, y = [z.cuda(non_blocking=True) for z in next(it)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(h, y), len(h)

    for _ in range(2):
        score()
    torch.cuda.manual_seed(42 + rank)
    total = torch.zeros((), device="cuda", dtype=torch.float64)
    seen = 0
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in plan:
        loss, n = score()
        total.add_(loss, alpha=n)
        seen += n
    local_sum = total.item()
    dist.all_reduce(total)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    assert torch.isfinite(total).item()
    records = [None] * world
    dist.all_gather_object(records, dict(rank=rank, windows=seen, seconds=elapsed, loss_sum=local_sum))
    if rank == 0:
        write_report(records)
        print("Validation complete. See report.md and results.csv.", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    run()
~~~

### FILE network.py

~~~python
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class SpatialBlock(nn.Module):
    """Pre-normalized ViT block with attention confined to one frame."""

    def __init__(self, dim: int, num_heads: int, grid: int = 0, window_size: int = 0,
                 shift_size: int = 0, drop_path: float = 0.0):
        super().__init__()
        self.drop_path = drop_path
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        if window_size:
            # Clip shifted windows at the frame edges instead of wrapping and masking.
            # Group equal lengths so each SDPA call sees only real tokens, without padding.
            positions = torch.arange(grid**2).reshape(grid, grid)
            starts = range(shift_size - window_size if shift_size else 0, grid, window_size)
            groups = {}
            for y in starts:
                for x in starts:
                    ids = positions[max(y, 0):y + window_size, max(x, 0):x + window_size].flatten()
                    groups.setdefault(ids.numel(), []).append(ids)
            self.lengths = tuple(groups)
            self.splits = tuple(length * len(group) for length, group in groups.items())
            order = torch.cat([ids for group in groups.values() for ids in group])
            self.register_buffer("order", order, persistent=False)
            self.register_buffer("restore", order.argsort(), persistent=False)
        self.attention_norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attention_out = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
        )

    def _attend(self, tokens: torch.Tensor, length: int) -> torch.Tensor:
        q, k, v = self.qkv(tokens).reshape(
            -1, length, 3, self.num_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4).unbind()
        spatial = F.scaled_dot_product_attention(q, k, v)
        return spatial.transpose(1, 2).reshape_as(tokens)

    def _drop_path(self, branch: torch.Tensor, frames: int) -> torch.Tensor:
        if not self.training or not self.drop_path:
            return branch
        # Flattened [B*T, N, C]. Share one draw across a sample's frames and patches.
        keep = 1.0 - self.drop_path
        mask = branch.new_empty((branch.shape[0] // frames, 1, 1, 1)).bernoulli_(keep)
        return (branch.unflatten(0, (-1, frames)) * mask.div_(keep)).flatten(0, 1)

    def forward(self, tokens: torch.Tensor, frames: int = 1) -> torch.Tensor:
        norm = self.attention_norm(tokens)
        if self.window_size:
            windows = [
                self._attend(norm.index_select(1, ids), length)
                for ids, length in zip(self.order.split(self.splits), self.lengths)
            ]
            # TokenMemory must always see the original row-major patch positions.
            spatial = torch.cat(windows, dim=1).index_select(1, self.restore)
        else:
            spatial = self._attend(norm, tokens.shape[1])
        tokens = tokens + self._drop_path(self.attention_out(spatial), frames)
        return tokens + self._drop_path(self.mlp(tokens), frames)


class TokenMemory(nn.Module):
    """One GRU per depth, shared across spatial positions and time."""

    def __init__(self, dim: int, memory_dim: int):
        super().__init__()
        self.input_norm = nn.LayerNorm(dim)
        self.gru = nn.GRU(dim, memory_dim, batch_first=True)
        self.state_norm = nn.LayerNorm(memory_dim)
        self.readout = nn.Linear(memory_dim, dim)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(
        self, tokens: torch.Tensor, state: torch.Tensor | None, *, all_states=False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, time, patches, dim = tokens.shape
        sequences = self.input_norm(tokens).transpose(1, 2).reshape(batch * patches, time, dim)
        history, state = self._recur(sequences, state)
        memory = self.readout(self.state_norm(history))
        memory = memory.reshape(batch, patches, time, dim).transpose(1, 2)
        if all_states:
            # Each raw h_t initializes its own one-step query, in (batch, time, patch) order.
            states = history.reshape(batch, patches, time, -1).transpose(1, 2)
            state = states.reshape(1, batch * time * patches, -1)
        return tokens + memory, state

    def _recur(self, sequences, state):
        return self.gru(sequences, state)


class MeTVelocityNet(nn.Module):
    """Process the observed prefix and one noisy continuation with shared weights."""

    def __init__(
        self,
        in_frames: int,
        latent_size: int,
        patch_size: int,
        dim: int,
        depth: int,
        num_heads: int,
        memory_layers: tuple[int, ...],
        memory_dim: int,
        window_size: int | list[int] = 0,
        shift_size: int | list[int] = 0,
        drop_path_rate: float = 0.0,
        persistent_memory: bool = False,
    ):
        super().__init__()
        if not 0 <= drop_path_rate < 1:
            raise ValueError("drop_path_rate must be in [0, 1).")
        if min(in_frames, latent_size, patch_size, dim, depth, num_heads, memory_dim) < 1:
            raise ValueError("Frame count and MeT dimensions must be positive.")
        if latent_size % patch_size or dim % num_heads:
            raise ValueError("patch_size must divide latent_size and num_heads must divide dim.")
        if dim < 2:
            raise ValueError("dim must be at least 2 for the flow-time embedding.")
        if not memory_layers or tuple(sorted(set(memory_layers))) != memory_layers:
            raise ValueError("memory_layers must be non-empty, unique, and increasing.")
        if memory_layers[0] < 1 or memory_layers[-1] > depth:
            raise ValueError("memory_layers uses one-based spatial block indices within depth.")

        self.in_frames = in_frames
        self.latent_size = latent_size
        self.patch_size = patch_size
        self.patch_grid = latent_size // patch_size
        # Each memory update ends a stage. The last stage feeds the velocity head.
        ends = (*memory_layers, depth) if memory_layers[-1] < depth else memory_layers
        if type(window_size) is int and type(shift_size) is int:
            window_size = [window_size] * len(ends)
            shift_size = [shift_size] * len(ends)
        if (not isinstance(window_size, list) or not isinstance(shift_size, list)
                or len(window_size) != len(ends) or len(shift_size) != len(ends)):
            raise ValueError("Provide window_size and shift_size as two integers or one pair per stage.")
        windows = []
        for end, window, shift in zip(ends, window_size, shift_size):
            if type(window) is not int or window < 0 or (window and self.patch_grid % window):
                raise ValueError("window_size must be zero or a positive divisor of the patch grid.")
            if type(shift) is not int or shift < 0 or (shift and shift >= window):
                raise ValueError("shift_size must be zero for global attention or in [0, window_size).")
            windows.extend([(window, shift)] * (end - len(windows)))
        self.history_ckpt = self.query_ckpt = 0
        self.dim = dim
        self.memory_layers = memory_layers

        patches = self.patch_grid**2
        self.patch_embed = nn.Linear(4 * patch_size**2, dim)
        self.spatial_embed = nn.Parameter(torch.empty(1, 1, patches, dim))
        self.persistent_memory = persistent_memory
        # A stream has no fixed window index. Use one clean and one noisy role.
        self.frame_embed = nn.Parameter(torch.empty(1, 2 if persistent_memory else in_frames + 1, 1, dim))
        nn.init.trunc_normal_(self.spatial_embed, std=0.02)
        nn.init.trunc_normal_(self.frame_embed, std=0.02)

        half = dim // 2
        frequencies = torch.exp(-math.log(10000) * torch.arange(half) / half)
        self.register_buffer("flow_frequencies", frequencies, persistent=False)
        self.flow_embed = nn.Sequential(nn.Linear(2 * half, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList(
            SpatialBlock(dim, num_heads, self.patch_grid, window, shift if i % 2 else 0,
                         drop_path=drop_path_rate * (i / max(1, depth - 1)))
            for i, (window, shift) in enumerate(windows)
        )
        self.memory = nn.ModuleDict({
            str(layer): TokenMemory(dim, memory_dim)
            for layer in memory_layers
        })
        self.velocity_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4 * patch_size**2))

    def _embed_frames(self, frames: torch.Tensor, start: int) -> torch.Tensor:
        batch, time = frames.shape[:2]
        grid, size = self.patch_grid, self.patch_size
        patches = frames.reshape(batch, time, 4, grid, size, grid, size)
        patches = patches.permute(0, 1, 3, 5, 2, 4, 6)
        tokens = self.patch_embed(patches.reshape(batch, time, grid**2, 4 * size**2))
        spatial = self.spatial_embed.to(dtype=tokens.dtype)
        if self.persistent_memory:
            frame = self.frame_embed[:, 1:] if start else self.frame_embed[:, :1]
        else:
            frame = self.frame_embed[:, start:start + time]
        frame = frame.to(dtype=tokens.dtype)
        return tokens + spatial + frame

    def _run_blocks(
        self, tokens: torch.Tensor, prefix: tuple[torch.Tensor, ...] | None = None, *,
        target=False, all_states=False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        states = []
        for layer, spatial in enumerate(self.blocks, start=1):
            count = self.query_ckpt if target else self.history_ckpt
            if self.training and torch.is_grad_enabled() and layer <= count:
                tokens = checkpoint(spatial, tokens.flatten(0, 1), frames=tokens.shape[1],
                                    use_reentrant=False, preserve_rng_state=True).reshape_as(tokens)
            else:
                tokens = spatial(tokens.flatten(0, 1), frames=tokens.shape[1]).reshape_as(tokens)
            key = str(layer)
            if key in self.memory:
                state = None if prefix is None else prefix[len(states)]
                tokens, state = self.memory[key](tokens, state, all_states=all_states)
                states.append(state)
            if not target and layer == self.memory_layers[-1]:
                break
        return tokens, tuple(states)

    def encode_history(self, history: torch.Tensor) -> tuple[torch.Tensor, ...]:
        expected = (self.in_frames, 4, self.latent_size, self.latent_size)
        if history.ndim != 5 or history.shape[1:] != expected:
            raise ValueError(f"Expected history shape [B, {expected}], got {tuple(history.shape)}.")
        _, prefix = self._run_blocks(self._embed_frames(history, start=0))
        return prefix

    def advance_memory(self, frame, prefix):
        """Commit one completed latent, never the intermediate Euler states."""
        _, states = self._run_blocks(self._embed_frames(frame[:, None], start=0), prefix)
        return states

    def predict_transitions(self, history, x_s, flow_time, *, warmup_steps=0):
        """Teacher forcing: the query for frame t+1 sees clean frames through t only."""
        prefix = None
        if warmup_steps:
            # Keep all GRU states, but discard detached BF16 weight casts before supervision.
            with torch.no_grad():
                _, prefix = self._run_blocks(self._embed_frames(history[:, :warmup_steps], start=0))
            torch.clear_autocast_cache()
            history = history[:, warmup_steps:]
        _, prefixes = self._run_blocks(self._embed_frames(history, start=0), prefix, all_states=True)
        return self.predict_velocity(x_s, flow_time, prefixes)

    def predict_velocity(
        self, x_s: torch.Tensor, flow_time: torch.Tensor, prefix: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        batch = x_s.shape[0]
        tokens = self._embed_frames(x_s[:, None], start=self.in_frames)
        angles = 1000.0 * flow_time.float()[:, None] * self.flow_frequencies.float()
        time_features = torch.cat((angles.cos(), angles.sin()), dim=-1)
        time_embed = self.flow_embed(time_features.to(dtype=self.flow_embed[0].weight.dtype))
        tokens, _ = self._run_blocks(tokens + time_embed[:, None, None].to(tokens.dtype), prefix, target=True)

        patches = self.velocity_head(tokens[:, 0])
        grid, size = self.patch_grid, self.patch_size
        frames = patches.reshape(batch, grid, grid, 4, size, size)
        return frames.permute(0, 3, 1, 4, 2, 5).reshape(batch, 4, self.latent_size, self.latent_size)

    def forward(self, history: torch.Tensor, x_s: torch.Tensor, flow_time: torch.Tensor) -> torch.Tensor:
        return self.predict_velocity(x_s, flow_time, self.encode_history(history))
~~~

### FILE sevir.py

~~~python
"""SEVIR VIL windows in pixel space or normalized FlowCast latent space."""

import json
from datetime import date
from math import isfinite
from pathlib import Path
from warnings import warn

import numpy as np
from torch.utils.data import Dataset


def load_latent_stats(path):
    with Path(path).open(encoding="utf-8") as file:
        stats = json.load(file)
    mean, std = float(stats["latent_mean"]), float(stats["latent_std"])
    if not isfinite(mean) or not isfinite(std) or std <= 0:
        raise ValueError(f"Invalid FlowCast latent statistics in {path}")
    return mean, std


class SEVIRDataset(Dataset):
    """Read 49-frame event records and enumerate windows within a date split."""

    def __init__(self, data_args, split, *, latents, forecast_frames):
        import zarr

        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")
        if list(data_args.get("variables", ["vil"])) != ["vil"]:
            raise ValueError("This dataset supports only VIL")
        if data_args.get("vil_norm", "linear") != "linear":
            raise ValueError("The frozen FlowCast autoencoder requires vil_norm: linear")

        self.latents = latents
        self.in_frames = int(data_args.get("in_frames", 13))
        self.out_frames = int(data_args.get("out_frames", 12) if forecast_frames is None
                              else forecast_frames)
        self.window_size = self.in_frames + self.out_frames
        if self.in_frames < 1 or self.out_frames < 1 or self.window_size > 49:
            raise ValueError("A SEVIR window needs positive context and forecast lengths totaling at most 49")
        # Shorter histories can start later to keep the same forecast origins.
        start_offset = data_args.get("window_start_offset", 0)
        if type(start_offset) is not int or not 0 <= start_offset <= 49 - self.window_size:
            raise ValueError("window_start_offset must leave room for a complete SEVIR window")

        train_before = date.fromisoformat(str(data_args.get("date_train_before", "2019-01-01")))
        val_before = date.fromisoformat(str(data_args.get("date_val_before", "2019-06-01")))
        if train_before >= val_before:
            raise ValueError("date_train_before must precede date_val_before")

        with Path(data_args["event_timestamps_path"]).open(encoding="utf-8") as file:
            timestamps = json.load(file)
        threshold = float(data_args.get("vil_missing_threshold", 0.05))
        missing_map = {}
        # The latent split uses the event IDs selected when the store was built.
        missing_path = data_args.get("vil_missing_path")
        if not latents and threshold < 1.0 and missing_path:
            with Path(missing_path).open(encoding="utf-8") as file:
                missing_map = json.load(file)
        if latents:
            self.mean, self.std = load_latent_stats(data_args["latent_stats_path"])

        event_types = data_args.get("event_type", ["storm"])
        if isinstance(event_types, str):
            event_types = [event_types]
        strides = data_args.get("stride", {})
        root = Path(data_args["zarr_root"])
        variable = data_args.get("latent_store", "vil_latent") if latents else "vil"
        event_shape = (49, 4, 48, 48) if latents else (384, 384, 49)
        self.arrays = {}
        events = []
        missing_timestamps = []
        for event_type in event_types:
            path = root / variable / event_type
            array = zarr.open(str(path / "data.zarr"), mode="r")
            ids = zarr.open(str(path / "ids.zarr"), mode="r")
            expected_shape = (ids.shape[0], *event_shape)
            if array.shape != expected_shape:
                raise ValueError(f"Unexpected data shape {array.shape} in {path}; expected "
                                 f"{expected_shape} based on the event IDs")
            self.arrays[event_type] = array
            event_timestamps = timestamps.get(event_type, {})
            ratios = missing_map.get(event_type, {})
            id_indices = {
                identifier.decode("utf-8") if isinstance(identifier, bytes) else identifier: index
                for index, identifier in enumerate(ids[:].tolist())
            }
            for event_id, index in sorted(id_indices.items()):
                if ratios:
                    if event_id not in ratios:
                        raise ValueError(f"Missing VIL quality entry for {event_type}/{event_id}")
                    if ratios[event_id] > threshold:
                        continue
                timestamp = event_timestamps.get(event_id)
                if timestamp is None:
                    missing_timestamps.append(f"{event_type}/{event_id}")
                    continue
                day = date.fromisoformat(timestamp[:10])
                event_split = "train" if day < train_before else "val" if day < val_before else "test"
                if event_split == split:
                    events.append((timestamp, event_type, event_id, index))

        if missing_timestamps:
            warn(f"Skipped {len(missing_timestamps)} SEVIR events without timestamps, "
                 f"including {', '.join(missing_timestamps[:3])}", stacklevel=2)

        events.sort(key=lambda event: event[0])
        self.windows = []
        for _, event_type, event_id, index in events:
            stride = int(strides.get(event_type, 12))
            if stride < 1:
                raise ValueError(f"Stride for {event_type} must be positive")
            self.windows.extend(
                (event_type, event_id, index, start)
                for start in range(start_offset, 50 - self.window_size, stride)
            )
        self.num_events = len(events)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        event_type, _, event_index, start = self.windows[index]
        array = self.arrays[event_type]
        frames = slice(start, start + self.window_size)
        if self.latents:
            window = array[event_index, frames].astype(np.float32, copy=False)
            window = (window - self.mean) / self.std
        else:
            window = array[event_index, :, :, frames].astype(np.float32)
            window[window == 255] = 0
            window = (window.transpose(2, 0, 1)[:, None] / 255.0)
        return window[:self.in_frames], window[self.in_frames:]
~~~

</details>
