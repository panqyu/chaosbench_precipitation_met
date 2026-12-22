# H20 测试任务单｜Persistent Swin-MeT · D512-H768 · 四处 GRU · PS1 · W3S6

**交给服务器 Agent 的指令**　请在获配的单机 H20 上提交并监控下述基准测试，直到完成扫描、复测和报告核验。回传中文 `report.md`、`results.csv`、运行目录及作业号，保留原始测量。**报告交付即停止。正式训练由项目负责人另行决定。** 不启动长期训练，不保存或续训模型，不改动运行中的作业、原仓库、权重和数据。

我们要回答三个问题。关闭重计算时，每卡能稳定装下多少个窗口？相同 BS 下，重计算能节省多少显存，增加多少耗时？允许增大 BS 并相应减少累积次数后，哪组配置每轮最快，哪组留有更充足的显存余量？

## 1. 固定实验条件

| 项目 | 测试口径 |
|---|---|
| 硬件 | 默认单机 4 张独占 H20。若只获配 2 张，请在准备前设置 `export N=2`。一轮扫描和复测用同一批卡。建议四卡约 32 个 CPU 核、192 GiB 主存、32 GiB 共享内存 |
| 主干 | 48×48×4 latent，patch=1，每帧 2304 个 token。D=512，18 个 Swin 块，16 头，窗口 8，交替移位 0/4。第 3、6、9、12 块后各有独立 GRU，H=768。可训练参数 71,854,596 |
| 记忆 | 独立窗口的四组初态均为零。10 帧真值中，z1–z3 无梯度预热，z4–z9 逐时更新记忆并分别监督 z5–z10。六步间保留梯度。滚动验证只把完成 Euler 积分的预测写入状态 |
| 数据 | 只读 SEVIR VIL 的 FlowCast 预编码 latent，storm/random 步幅 4/12。训练窗口从事件下标 9 起，4+6 帧。验证从下标 7 起，6 帧历史。两者首目标都在下标 13。核验训练 48,929、单步验证 13,710、12 步验证 12,620 个窗口 |
| 更新 | 从同一初始化开始，BF16 autocast、FP32 参数、FM 速度 MSE、σ=0.01、AdamW 1e−4、权重衰减 0.01、DropPath 0→0.2、全局梯度裁剪 1.0、EMA 0.999。每卡 4 个加载进程 |
| 显存 | 每个 rank 启动即设置 `torch.cuda.set_per_process_memory_fraction(0.95, rank)`。这是 PyTorch 分配器上限。驱动、上下文和 NCCL 还会使用显存，另存 `nvidia-smi` 采样 |
| 对照 | `off` 关闭重计算。`h4 / h8 / h12` 仅重算历史分支前 4 / 8 / 12 个空间块。`h12q9 / h12q18` 另重算带噪目标分支前 9 / 18 个空间块。使用非重入 checkpoint，保留随机数状态。GRU、无梯度预热与验证都不重算 |

**批次按窗口计。** 每次完整更新固定 408 个窗口，即 2,448 个监督转移。每卡累积 `ceil(408 / (卡数 × 单卡 BS 上限))` 次，在所有微批间均匀拆分。四卡下 BS 上限 4、6、8、10、12 对应累积 26、17、13、11、9 次。上限 8 的实际微批是 7 或 8。非末次微批关闭 DDP 同步，损失乘 `本微批窗口数 × 卡数 / 本次实际全局窗口数`，末次梯度同步后更新一次参数和 EMA。每轮 119 次完整更新，另测 377 个窗口的真实尾批。

## 2. 准备一次性运行目录

在服务器保留收到的 **Markdown 原文件**，在文件所在目录使用 Bash 执行下段。文件改名时更新 `DOC`。已内嵌模型、数据读取、参数、启动器和报告脚本。依赖现场已有的 Python 3.10+、CUDA 版 PyTorch、PyYAML、NumPy、Zarr 2、NCCL、`flock` 和 `nvidia-smi`。可沿用 H20 的 `met-sevir` 环境。无需获取开发分支，也无需 AE 权重。

默认沿用上次 H20 目录。路径变化时预先导出 `SEVIR_BASE`、`VENV`、`ZARR_ROOT`、`ASSETS`。`ASSETS` 指向 MeT 仓库的 `assets/sevir` 目录，只读取时间戳与归一化统计。脚本核对文件摘要。请保留输出的 `RUN` 绝对路径。

~~~bash
set -euo pipefail
DOC="$(realpath met_512_h768_gru4_ps1_w3s6_h20_benchmark.md)"
BASE="$(realpath "${SEVIR_BASE:-/data3/h20_docker_train}")"
VENV="$(realpath "${VENV:-$BASE/env/met-sevir}")"
ZARR_ROOT="$(realpath "${ZARR_ROOT:-$BASE/result/sevir-data-zarr}")"
ASSETS="$(realpath "${ASSETS:-$BASE/result/runs/swin_resume.vsYacGnX/code/assets/sevir}")"
N="${N:-4}"
[[ "$N" == 4 || "$N" == 2 ]]
test -x "$VENV/bin/python"
for split in storm random; do
  for name in ids data; do test -d "$ZARR_ROOT/vil_latent/$split/$name.zarr"; done
done
RUN="$(mktemp -d "$BASE/result/runs/met512_w3s6_bench.XXXXXXXX")"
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
    "job.sh": "094639984d20cdb4f83c44094ffc80c7a9f7b14fdb8fcb0ae75351f340b5930d",
    "worker.py": "50eb2c6f0e42ac204414fc0b2fff0994b3ff38fff8aebb9c274c9adccb2d70e4",
    "sweep.py": "5708cdaff0242f76cd375d8de7bd6bd613b66670325cafe80ed7818ec90940e3",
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

## 3. 选择一种提交方式

单机只运行一个 `job.sh`，内部自动拉起多卡进程。使用现场的 H20 资源名、账户和时限，保留调度器分配的 `CUDA_VISIBLE_DEVICES`。不要把两种方式都执行。

**Slurm 集群**使用以下模板。按站点约定补充分区、账户和时限，将 `gpu:h20` 替换为实际 H20 GRES 名称。

~~~bash
source "$RUN/paths.sh"
sbatch --nodes=1 --ntasks=1 --gres="gpu:h20:$N" --cpus-per-task=32 --mem=192G \
  --job-name=met512-w3s6-bench --export=ALL,RUN="$RUN" \
  --output="$RUN/scheduler-%j.log" "$RUN/job.sh"
~~~

**已获配独占卡的持久服务器**可在分配范围内后台启动。先确认可见卡恰好是获配的 2 或 4 张 H20。

~~~bash
echo "Assigned GPUs: ${CUDA_VISIBLE_DEVICES:?请使用已获配的卡}"
nohup bash "$RUN/job.sh" >> "$RUN/scheduler.log" 2>&1 < /dev/null &
echo "$!" | tee "$RUN/pid.txt"
~~~

提交后记录作业号、节点、GPU 型号和实际容量，检查 `scheduler*.log`、`raw/*.log` 和 `gpu.csv`。进程退出后核对 `report.md` 的完成状态与 `results.csv`。作业提交后应持续跟踪到报告生成。

## 4. 脚本执行的测试与判定

1. **扫描 P0**　每档从单卡 BS=2 起，按所有可实现的微批上限从小到大试到首次 CUDA OOM 或每卡仅一次微批。包含 5、7、9 等奇数档。均分后上限相同的只测一次，例如四卡上限 16 实际最大为 15，按 15 记。按显存需求随 BS 总体递增的假设提前停止，边界仅代表本次实测。每组启动新进程，预热 2 次完整更新、计时 5 次，再跑一次尾批。
2. **核对数值**　同 BS、同种子对比第一步全局损失和裁剪前梯度范数。相对差超 0.5% 且绝对差超 1e−6 时暂停核查。不能用不同 BS 的随机轨迹比较预测精度。梯度缺失、出现非有限值、数据异常或通信故障都应查明原因，避免误报显存不足。
3. **复测 P1/P2**　从分配器剩余空间至少 3 GiB 的短测中选最快的关闭组和最快的两组重计算配置。两轮复测顺序相反，每轮重新初始化，预热 3 次、计时 15 次、另测尾批。再用 EMA 做单步验证和 12 步滚动验证，固定每卡 6 个窗口，各预热 2 批并计时 6 批。滚动验证逐时效计算速度损失，前 11 次各额外用 10 步 Euler 生成下一帧。
4. **统计与估时**　按每次更新最慢 rank 的同步墙钟时间统计，包含取数据、传输、前反向、通信、裁剪、AdamW 与 EMA，排除进程启动和计时预热。训练吞吐量为 `408 / 平均更新秒数`。每轮预计耗时为 `119 × 平均更新秒数 + 尾批秒数 + 两类验证预计秒数`。300 轮为预算参考，未含排队、保存断点和早停。
5. **复核候选**　两次平均耗时相差不超过 5%、各轮耗时变异系数不超过 10%、含验证的最小显存余量至少 3 GiB 才列为稳定。另标出距最快吞吐 3% 以内余量最大的方案。这些阈值仅供本次筛选。若一侧没有稳定结果，报告缺项与原因，说明证据有限，等负责人判断。

每组的 `*.status` 记录成功或 CUDA OOM，OOM 组结束后由新进程继续。若作业中断，保留旧日志，在相同环境和卡上重新 `export RUN=原目录绝对路径` 并按原方式提交。脚本根据完成标记跳过已测组合。若上次故障组没有完成标记，重试前另存该组日志。更换 GPU、数据、代码或软件环境时另建目录。若预检失败或作业无法恢复，请交付已完成的行、故障日志和未测项，标记报告为未完成。

## 5. 报告交付清单

- **核心文件**　`report.md` 与 `results.csv`。报告包含各档通过及 OOM 边界、同 BS 耗时变化和显存节省、复测吞吐、训练和验证分项、每轮估时及 300 轮卡时。CSV 保留首步损失和梯度范数。短测结果与稳定复测分开解释。
- **管理员 Agent 补充**　在报告末尾追加现场结论。写明每卡实际 BS、累积次数、各档重计算的速度和余量、GPU 利用率及异常。若吞吐差异落入波动范围，说明尚难区分。若重计算省显存但未加速，也要明确写出。只给候选方案，最终由负责人选。
- **保留证据**　`raw/*.json` 的逐卡、逐步记录，`raw/*.log`、`environment.json`、`hardware.csv`、`gpu.csv`、调度日志、`files.sha256` 与本任务原文。报告采用窗口/秒，避免与逐帧吞吐混用。全程无需访问测试集或发布至外部平台。

<details>
<summary>附录 · 可审阅的完整测试程序，已由第 2 节自动提取</summary>

模型和数据实现取自 `chaosbench_precipitation_met` 当前 W3S6 工作副本中的 `met_lfm/model.py` 和 `met_lfm/data.py`。仅保留本次基准所需网络与数据读取，按 `scripts/h20/train768.py` 的分批和 EMA 验证方法使用原生 DDP。基准配置 `spec.yaml` 仅供本单脚本读取。计时不包含 Lightning 回调及持久化开销。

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
flock -n 9 || { echo "Another benchmark owns this RUN"; exit 1; }
source ./paths.sh
source "$VENV/bin/activate"
: "${CUDA_VISIBLE_DEVICES:?use assigned H20 GPUs only}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLOSC_NTHREADS=1
export PYTHONUNBUFFERED=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1 PYTORCH_ALLOC_CONF=expandable_segments:True
sha256sum -c files.sha256
python -m py_compile sevir.py network.py worker.py sweep.py
python - <<'PY'
import json, os, socket, sys
from pathlib import Path
import torch, zarr
from worker import datasets, MeTVelocityNet
n = int(os.environ["N"])
assert n in (2, 4) and torch.cuda.device_count() == n
gpus = [torch.cuda.get_device_properties(i) for i in range(n)]
assert all("H20" in p.name and p.total_memory == gpus[0].total_memory and p.name == gpus[0].name for p in gpus)
uuids = ["GPU-" + str(p.uuid).removeprefix("GPU-") for p in gpus]
assert len(set(uuids)) == n
args, train, val = datasets()
model = MeTVelocityNet(**args)
assert sum(p.numel() for p in model.parameters()) == 71854596
for ds, t, f in [(train,4,6),(val[0],6,1),(val[1],6,12)]:
    x, y = ds[0]
    assert x.shape == (t,4,48,48) and y.shape == (f,4,48,48)
    print(len(ds), x.shape, y.shape)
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
python sweep.py
test -s results.csv && test -s report.md
~~~

### FILE worker.py

~~~python
"""One fresh torchrun per case. No checkpoints or training resumption."""
import copy
import math
import os
import sys
import time
import json
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from network import MeTVelocityNet
from sevir import SEVIRDataset

GIB = 2**30
GLOBAL = 408
MODES = {"off": (0, 0), "h4": (4, 0), "h8": (8, 0),
         "h12": (12, 0), "h12q9": (12, 9), "h12q18": (12, 18)}


def datasets():
    cfg = yaml.safe_load(Path("spec.yaml").read_text(encoding="utf8"))
    args = cfg["model_args"]
    args["memory_layers"] = tuple(args["memory_layers"])
    data = cfg["data_args"]
    data.update(zarr_root=os.environ["ZARR_ROOT"],
                event_timestamps_path="event_timestamps.json",
                latent_stats_path="flowcast_latent_stats.json")
    assert (data["memory_warmup_steps"], data["supervised_steps"]) == (3, 6)
    tr = SEVIRDataset(dict(data, in_frames=4, window_start_offset=9),
                      "train", latents=True, forecast_frames=6)
    va = [SEVIRDataset(data, "val", latents=True, forecast_frames=n) for n in (1, 12)]
    assert (len(tr), len(va[0]), len(va[1])) == (48929, 13710, 12620)
    assert tr.windows[0][-1] == 9 and all(ds.windows[0][-1] == 7 for ds in va)
    return args, tr, va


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


@torch.no_grad()
def validate(net, h, future):
    prefix = net.encode_history(h)
    values = []
    for k in range(future.shape[1]):
        values.append(fm(lambda x, t: net.predict_velocity(x, t, prefix), future[:, k]))
        if k + 1 < future.shape[1]:
            x = torch.randn_like(h[:, -1])
            for step in range(10):
                t = torch.full((len(h),), step * 0.1, device=h.device)
                x = x + 0.1 * net.predict_velocity(x, t, prefix)
            prefix = net.advance_memory(x, prefix)
    return torch.stack(values)


def batches(order, world, rank, cap, updates):
    acc = math.ceil(GLOBAL / (world * cap))
    groups = [order[i*GLOBAL:(i+1)*GLOBAL] for i in range(updates)] + [order[-377:]]
    out = []
    for group in groups:
        size, extra = divmod(len(group), world * acc)
        assert size >= 1 and size + bool(extra) <= cap
        for shard in range(rank, world * acc, world):
            start = shard * size + min(shard, extra)
            out.append(group[start:start + size + (shard < extra)])
    return acc, out


def stream(dataset, plan):
    return iter(DataLoader(dataset, batch_sampler=plan, pin_memory=True,
                           num_workers=4, multiprocessing_context="spawn"))


def start():
    dist.barrier()
    torch.cuda.synchronize()
    return time.perf_counter()


def finish(t0):
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def peaks():
    return dict(allocated=torch.cuda.max_memory_allocated()/GIB,
                reserved=torch.cuda.max_memory_reserved()/GIB)


def run(mode, cap, phase, dest):
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(0.95, rank)
    prop = torch.cuda.get_device_properties(rank)
    assert "H20" in prop.name and world in (2, 4) and torch.cuda.is_bf16_supported()
    dist.init_process_group("nccl", timeout=timedelta(minutes=6))
    args, tr, va = datasets()
    torch.manual_seed(42)
    net = MeTVelocityNet(**args)
    assert sum(p.numel() for p in net.parameters()) == 71854596
    net.history_ckpt, net.query_ckpt = MODES[mode]
    net.cuda()
    model = DDP(Objective(net), device_ids=[rank], broadcast_buffers=False)
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.01)
    warm, timed = (2, 5) if phase == 0 else (3, 15)
    seed = 42 + phase
    order = torch.randperm(len(tr), generator=torch.Generator().manual_seed(seed)).tolist()
    acc, plan = batches(order, world, rank, cap, warm + timed)
    it = stream(tr, plan)
    rows = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(warm + timed + 1):
        actual = GLOBAL if step < warm + timed else 377
        t0 = start()
        total = torch.zeros((), device="cuda")
        seen = 0
        opt.zero_grad(set_to_none=True)
        for i in range(acc):
            h, y = [z.cuda(non_blocking=True) for z in next(it)]
            torch.cuda.manual_seed(seed + 1000000 + (step*acc + i)*world + rank)
            with model.no_sync() if i+1 < acc else nullcontext():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(h, y)
                (loss * (len(h) * world / actual)).backward()
            total.add_(loss.detach(), alpha=len(h))
            seen += len(h)
        if step == 0 and any(p.grad is None for p in net.parameters()):
            raise RuntimeError("Missing gradients")
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for avg, p in zip(ema.parameters(), net.parameters()):
                avg.lerp_(p, 0.001)
        elapsed = finish(t0)
        if not math.isfinite(total.item()):
            raise RuntimeError("Nonfinite loss")
        rows.append(dict(seconds=elapsed, end_unix=time.time(), seen=seen,
                         loss_sum=total.item(), norm=norm.item()))
        if rank == 0:
            print(f"update {step+1}/{warm+timed+1} rank0={elapsed:.3f}s n={actual}", flush=True)
    result = dict(rank=rank, gpu=prop.name, gib=prop.total_memory/GIB, warm=warm,
                  acc=acc, sizes=sorted(set(map(len, plan[:acc]))), train=peaks(), steps=rows)
    del it
    if phase:
        # Same EMA validation microbatch for all finalists. Keep optimizer and EMA resident.
        opt.zero_grad(set_to_none=True)
        for label, ds in zip(("single", "rollout"), va):
            plan = [list(range(6*j, 6*j+6)) for j in range(rank, 8*world, world)]
            it = stream(ds, plan)
            torch.cuda.reset_peak_memory_stats()
            durations = []
            for i in range(8):
                t0 = start()
                h, y = [z.cuda(non_blocking=True) for z in next(it)]
                torch.cuda.manual_seed(seed + i*world + rank)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    value = validate(ema, h, y)
                durations.append(finish(t0))
                if not torch.isfinite(value).all().item():
                    raise RuntimeError("Nonfinite EMA validation")
            result[label] = dict(seconds=durations[2:], **peaks())
            del it
    records = [None] * world
    dist.all_gather_object(records, result)
    if rank == 0:
        for j in range(len(rows)):
            assert sum(r["steps"][j]["seen"] for r in records) == (377 if j == len(rows)-1 else GLOBAL)
        Path(dest).write_text(json.dumps(records, allow_nan=False), encoding="utf8")
    dist.destroy_process_group()


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
~~~

### FILE sweep.py

~~~python
"""Run once per assigned node. Every CUDA process exits between cases."""
import csv
from datetime import datetime
import json
import math
import os
import statistics as stats
import subprocess
import sys
from pathlib import Path

from worker import MODES, GLOBAL

root = Path("raw")
world = int(os.environ["N"])
mean = stats.mean
rows = []


def summarize(row, records):
    assert len(records) == world
    first = records[0]
    steps = list(zip(*(r["steps"] for r in records)))
    times = [max(s["seconds"] for s in group) for group in steps]
    steady = times[first["warm"]:-1]
    sec = mean(steady)
    tail = times[-1]
    train = (119*sec + tail)/60
    margin = min(0.95*r["gib"] - r["train"]["reserved"] for r in records)
    row.update(micro="/".join(map(str, sorted({b for r in records for b in r["sizes"]}))),
               acc=first["acc"], n=len(steady), seconds=sec,
               p50=stats.median(steady), p90=sorted(steady)[math.ceil(len(steady)*0.90)-1],
               cv_pct=100*stats.pstdev(steady)/sec, windows_s=GLOBAL/sec,
               allocated=max(r["train"]["allocated"] for r in records),
               reserved=max(r["train"]["reserved"] for r in records), margin=margin,
               first_loss=sum(s["loss_sum"] for s in steps[0])/GLOBAL, first_norm=steps[0][0]["norm"],
               tail_s=tail, train_min=train)
    if row["phase"]:
        for key, count in (("single", 13710), ("rollout", 12620)):
            batches = zip(*(r[key]["seconds"] for r in records))
            row[key+"_min"] = mean(max(group) for group in batches)*math.ceil(count/(6*world))/60
            row["margin"] = min(row["margin"], min(0.95*r["gib"]-r[key]["reserved"] for r in records))
        row["epoch_min"] = train + row["single_min"] + row["rollout_min"]
    return row


def case(mode, cap, phase=0):
    name = f"p{phase}_{mode}_b{cap}"
    print(datetime.now().astimezone().isoformat(), name, flush=True)
    log, result, done = (root/(name+s) for s in (".log", ".json", ".status"))
    if not done.exists():
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
               f"--nproc-per-node={world}", "--max-restarts=0", "worker.py",
               mode, str(cap), str(phase), str(result)]
        with log.open("w", encoding="utf8") as stream:
            rc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT).returncode
        status = "OK"
        if rc or not result.exists():
            text = log.read_text(encoding="utf8", errors="replace").lower()
            status = "OOM" if any(s in text for s in ("cuda out of memory", "cuda error: out of memory",
                                                       "cuda out-of-memory")) else "ERROR"
        if status != "ERROR":
            done.write_text(status)
    else:
        status = done.read_text().strip()
    row = dict(phase=phase, mode=mode, cap=cap, status=status, log=str(log))
    rows.append(row)
    if status == "OK":
        summarize(row, json.loads(result.read_text()))
        if phase == 0 and mode != "off":
            ref = next((r for r in rows if r["mode"] == "off" and r["cap"] == cap and r["status"] == "OK"), None)
            if ref:
                row["cost_pct"] = (row["seconds"]/ref["seconds"]-1)*100
                row["saved_gib"] = ref["allocated"] - row["allocated"]
                if not all(math.isclose(ref[k], row[k], rel_tol=0.005, abs_tol=1e-6)
                           for k in ("first_loss", "first_norm")):
                    row["status"] = "CHECK"
    report("测试中")
    if row["status"] in ("ERROR", "CHECK"):
        raise RuntimeError(f"{name} {row['status']}, see {log} and results.csv")
    return status == "OK"


def scan(mode):
    # Only test distinct maximum microbatch sizes attainable with equal splitting.
    sizes = sorted({math.ceil(GLOBAL/(world*k)) for k in range(1, GLOBAL//world + 1)} - {1})
    for b in sizes:
        if not case(mode, b):
            break


def best(ckpt, count):
    candidates = [r for r in rows if not r["phase"] and r["status"] == "OK"
                  and r["margin"] >= 3 and (r["mode"] != "off") == ckpt]
    return [(r["mode"], r["cap"]) for r in sorted(candidates, key=lambda r:r["seconds"])[:count]]


def finalists():
    picks = best(False, 1) + best(True, 2)
    for phase in (1, 2):
        for mode, b in (picks if phase == 1 else picks[::-1]):
            case(mode, b, phase)
    return picks


def fmt(row, key):
    return f"{row[key]:.2f}" if key in row else "—"


def report(state):
    if rows:
        with open("results.csv", "w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
    info = json.loads(Path("environment.json").read_text())
    lines = [f"# H20 性能测试报告 · {state}", "",
             f"单机 {world} × {info['gpu']}，每卡 {info['gib']:.1f} GiB。PyTorch {info['torch']}，CUDA {info['cuda']}。",
             "D512 / H768 · 四处 GRU · PS1 · Persistent W3S6 · BF16 · 全局 408 · 分配器上限 95%。",
             "off 关闭重计算。h、q 后的数字分别指历史、带噪目标分支从首层起重算的空间块数量。",
             f"作业 {info['job']}，目录 {Path.cwd()}。本次只测资源与速度，未启动正式训练。", "",
             "## 复测结果与候选方案", ""]
    repeated = {}
    for row in rows:
        if row["phase"]:
            repeated.setdefault((row["mode"], row["cap"]), []).append(row)
    good = []
    for (m, b), pair in repeated.items():
        if len(pair) != 2 or any(r["status"] != "OK" for r in pair):
            lines.append(f"- {m} BS≤{b} 未通过两轮复测，见明细。")
            continue
        speed = GLOBAL/mean(r["seconds"] for r in pair)
        gap = 100*abs(pair[0]["seconds"]-pair[1]["seconds"])/mean(r["seconds"] for r in pair)
        margin = min(r["margin"] for r in pair)
        epoch = mean(r["epoch_min"] for r in pair)
        stable = gap <= 5 and margin >= 3 and max(r["cv_pct"] for r in pair) <= 10
        label = "通过" if stable else "需复核"
        lines.append(f"- **{m} BS≤{b}** {label}。{speed:.2f} 窗口/秒，两次耗时相差 {gap:.1f}%，"
                     f"最小余量 {margin:.2f} GiB。含两类验证约 {epoch:.2f} 分钟/轮，"
                     f"300 轮约 {5*epoch:.1f} 小时，合计 {5*epoch*world:.0f} 卡时。")
        if stable:
            good.append((speed, m, b, margin, epoch))
    if state.startswith("已完成") and good:
        fastest = max(good)
        safe = max((t for t in good if t[0] >= fastest[0]*0.97), key=lambda t:t[3])
        shortest = min(good, key=lambda t:t[4])
        lines += ["", f"含验证预计用时最短为 **{shortest[1]} BS≤{shortest[2]}**，每轮约 {shortest[4]:.2f} 分钟。",
                  f"吞吐最高为 **{fastest[1]} BS≤{fastest[2]}**。速度差在 3% 内、余量最大的候选为 "
                  f"**{safe[1]} BS≤{safe[2]}**。"]
        off = [x[0] for x in good if x[1] == "off"]
        on = [x[0] for x in good if x[1] != "off"]
        if off and on:
            lines.append(f"允许各自选择 BS 后，复测通过的最快重计算方案相对最快关闭方案吞吐变化 **{(max(on)/max(off)-1)*100:+.2f}%**。")
        else:
            lines.append("缺少通过复测的开关对照，无法判断重计算的净收益。")
    else:
        lines.append("当前尚无可定案的对比结果。")
    lines += ["", "## 单卡微批边界", "", "|模式|最大实测通过 BS|最小实测 OOM BS|",
              "|---|---:|---:|"]
    for m in MODES:
        sub = [r for r in rows if not r["phase"] and r["mode"] == m]
        high = max((r["cap"] for r in sub if r["status"] == "OK"), default="—")
        fail = min((r["cap"] for r in sub if r["status"] == "OOM"), default="—")
        lines.append(f"|{m}|{high}|{fail}|")
    lines += ["", "## 各组训练测量", "",
              "P0 为扫描，P1、P2 为两轮独立复测。时间按最慢卡统计，单位秒。显存单位 GiB。"
              "同 BS 的耗时变化和 allocated 节省量以 P0 关闭重计算为基准。横线表示缺测或没有配对。",
              "", "|阶段|模式|BS 上限|实际 BS|累积|状态|均值|P50|P90|CV %|窗口/秒|峰值 allocated|峰值 reserved|余量|耗时变化 %|节省 GiB|",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        fields = ["seconds","p50","p90","cv_pct","windows_s","allocated","reserved","margin","cost_pct","saved_gib"]
        lines.append(f"|P{r['phase']}|{r['mode']}|{r['cap']}|{r.get('micro','—')}|{r.get('acc','—')}|"
                     f"{r['status']}|" + "|".join(fmt(r,k) for k in fields)+"|")
    lines += ["", "## 各阶段每轮预计用时（分钟）", "",
              "|阶段|模式|BS 上限|训练|单步验证|12 步滚动验证|合计|", "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["phase"] and r["status"] == "OK":
            lines.append(f"|P{r['phase']}|{r['mode']}|{r['cap']}|" +
                         "|".join(fmt(r,k) for k in ("train_min","single_min","rollout_min","epoch_min"))+"|")
    lines += ["", "估算按 119 个完整更新加实测尾批、两种验证的短测均速外推。未计断点写盘、"
              "排队、初始化和早停。余量按各卡分配器上限减峰值 reserved 取最小值，复测含验证。"
              "每项速度代表训练窗口，乘 6 得监督转移数/秒。", "", "## 异常与日志", ""]
    lines += [f"- {r['status']} · {r['log']}" for r in rows if r["status"] != "OK"] or ["未记录失败项。"]
    lines += ["", "请结合 GPU 采样、数据读取和异常日志核对结果。保留报告供负责人选择，至此停止。"]
    Path("report.md").write_text("\n".join(lines)+"\n", encoding="utf8")


if __name__ == "__main__":
    root.mkdir(exist_ok=True)
    try:
        for mode in MODES:
            scan(mode)
        picks = finalists()
        report("已完成扫描与复测" if picks else "已完成扫描，无足够余量的候选")
    except BaseException:
        report("未完成，需核查日志")
        raise
    print("Benchmark ended. See report.md. No production launch.", flush=True)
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
