# MeT-768 随机 Rollout 微调续训单｜Epoch 50 → 100

> **给服务器管理员**　请在原 SEVIR 训练环境中，从已完成的第 50 轮完整断点继续训练第 51–100 轮。请先核验来源，再在独立目录执行下列命令。首轮恢复成功后回传作业号、日志路径和步数，继续跑满 100 轮。第 75 轮只汇报进展，无需暂停。若断点或进度不匹配，请保留现场并报告，禁止退回基线重新训练。

| 交接项 | 执行标准 |
|---|---|
| 代码 | [MeT 训练版本 fb56cca](https://github.com/panqyu/chaosbench_precipitation_met/tree/fb56cca8ab2205086b0032100295a8dad674d46b) · [原 50 轮进度](https://github.com/panqyu/chaosbench_precipitation_met/tree/met-rollout-progress) |
| 起点 | `epoch_050.ckpt`，缺失时仅接受核验通过的第 50 轮 `last.ckpt`。`global_step=5700`，下一次更新为 5701 |
| 终点 | 累计 100 轮，每轮 114 次更新，新增 5,700 次，最终 `global_step=11400` |
| 完整恢复 | 在线网络、EMA、AdamW 一阶和二阶矩、优化器步数、Lightning 训练循环、历史最佳值和等待计数 |
| 保持不变 | AdamW 恒定学习率 `1e-5`、权重衰减 `1e-4`、EMA `0.999`、梯度裁剪 `1.0`、BF16、有效批量 408、种子 42 |
| 监督 | 13 帧历史，K 取 `[1,2,3,4,6,9,12]`，概率 `[.40,.20,.15,.10,.05,.05,.05]`。每帧 10 步 Euler，前 K−1 帧无梯度，只监督末帧 |
| 保存 | 保持每轮 EMA 单步验证、每 2 轮更新 `last.ckpt`，第 55、60、…、100 轮独立保存。原目录所有文件保留 |
| 资源参考 | 优先沿用末轮单机 8 卡 H20。按最近 10 轮均值估算，另需约 10.7 小时，未含排队和独立评估。建议新目录预留 40 GiB |

**为什么需要专用续训入口**　原脚本会校验 50 轮配置签名，并拒绝已正常结束的作业。原 `EarlyStopping` 会从断点恢复 `patience=50` 和 `wait_count=47`，若没有改善，可能在第 53 轮提前结束。下面只在独立代码副本里接入已核验的第 50 轮断点，恢复后将 `patience` 延长为 100，保留原计数和历史最低值。原 `best.ckpt` 对应第 3 轮，`source.ckpt` 是微调前基线，二者均不可用于续训。

## 1. 定位原作业，创建独立目录

在调度器分配的持久作业或 tmux 中使用 Bash。先激活原训练环境，进入原 MeT 仓库根目录，设置 `OLD_CFG` 为第 50 轮实际使用的 YAML 绝对路径。旧文件名可能仍含 `4gpu`，以实际日志和断点为准。确认原训练已结束，检查此前是否已启动同一续训任务。在同一个 Bash 会话中完成第 1、2 节和首次启动。以下命令仅针对 Linux 服务器。

```bash
set -euo pipefail
# 示例，请按服务器实际位置设置。仅使用本次作业获得的 GPU。
# source /absolute/path/to/env/met-sevir/bin/activate
# cd /absolute/path/to/chaosbench_precipitation_met
# export OLD_CFG=/absolute/path/to/met_768_rollout_XXXXXXXX/formal_4gpu.local.yaml
# 若调度器尚未设置 CUDA_VISIBLE_DEVICES，请设置为已分配设备的列表。
OLD_CFG="$(realpath "${OLD_CFG:?请设置原训练配置路径}")"
export OLD_CFG
test -r "$OLD_CFG"
REV=fb56cca8ab2205086b0032100295a8dad674d46b
git cat-file -e "$REV^{commit}"
export EXT="$(dirname "$OLD_CFG")/resume_e100"
mkdir "$EXT"  # 首次准备专用。若已存在，先检查原续训进度，勿重建。
mkdir "$EXT/code"
git archive "$REV" | tar -x -C "$EXT/code"
printf '%s\n' "$REV" > "$EXT/commit.txt"
cd "$EXT/code"
export MET_CONFIG="$EXT/resume_100.local.yaml"
export PYTHONDONTWRITEBYTECODE=1
nvidia-smi
df -h "$EXT"
python -c 'import torch, lightning; print(torch.__version__, lightning.__version__)'
```

## 2. 一次性校验和准备

仅加载本机可信作业的断点。脚本从旧配置解析数据和输出目录，检查上次结束记录、完整签名、张量、优化器和回调。它将原断点逐字节复制到 `$EXT/epoch_050.ckpt`，记录两份文件的 SHA-256。任何校验失败均先查原因，勿删掉断言强行启动。

```bash
python - <<'PY' | tee "$EXT/prepare.log"
import json, os, shutil, subprocess
from pathlib import Path
import torch, yaml
from scripts.h20 import train768 as t

if not __debug__:
    raise SystemExit("请关闭 Python -O 后重试")
ext = Path(os.environ["EXT"])
cfg = t.production_config(os.environ["OLD_CFG"])
a, m = cfg["train_args"], cfg["model_args"]
old = Path(a["output_dir"])
assert a["seed"] == 42 and a["max_epochs"] == a["patience"] == 50
assert m["rollout_steps"] == [1, 2, 3, 4, 6, 9, 12]
assert m["rollout_probs"] == [.40, .20, .15, .10, .05, .05, .05]
assert m["learning_rate"] == 1e-5 and m["ema_decay"] == .999 and m["sample_steps"] == 10
with (old / "events.jsonl").open() as f:
    end = [r for r in map(json.loads, f) if r["event"] == "epoch"][-1]
assert (end["epoch"], end["global_step"], end["reason"]) == (50, 5700, "max_epochs")
assert abs(end["val_loss"] - .26383248) < 1e-6 and end["wait_count"] == 47
src = old / "checkpoints/epoch_050.ckpt"
if not src.exists():
    src = old / "checkpoints/last.ckpt"
sig = t.signature_for(cfg, t.PARAMS, t.N_TRAIN_12, t.N_VAL)
h = t.check_state(src, sig, epoch=50, scan=True)
assert (h["step"], h["reason"], h["wait_count"]) == (5700, "max_epochs", 47)
assert abs(h["best_val"] - .26331499) < 1e-6 and h["best_val"] == end["best_val"]
ck = torch.load(src, map_location="cpu", weights_only=False, mmap=True)
assert len(ck["optimizer_states"]) == 1 and not ck.get("lr_schedulers")
groups = ck["optimizer_states"][0]["param_groups"]
assert groups and all(g["lr"] == 1e-5 and g["weight_decay"] == 1e-4 for g in groups)
del ck
seed = ext / "epoch_050.ckpt"
assert not seed.exists() and not (ext / "train").exists()
shutil.copyfile(src, seed)
hashes = subprocess.check_output(["sha256sum", str(src), str(seed)], text=True)
assert len({line.split()[0] for line in hashes.splitlines()}) == 1
(ext / "source.sha256").write_text(hashes)
print(hashes, end)
a.update(output_dir=str(ext / "train"), max_epochs=100, patience=100,
         milestones=list(range(55, 101, 5)))
cfg["eval_args"]["output_dir"] = str(ext / "eval")
with open(os.environ["MET_CONFIG"], "x") as f:
    yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

# 仅修改 git archive 导出的副本。新断点仍完整执行原签名校验。
p = Path("scripts/h20/train768.py")
assert p.resolve() == ext / "code/scripts/h20/train768.py"
s = p.read_text()
def replace_once(old, new):
    global s
    assert s.count(old) == 1, "训练代码与指定版本不符"
    s = s.replace(old, new)

replace_once("max_epochs=50, patience=50, milestones=list(range(5, 51, 5))",
             "max_epochs=100, patience=100, milestones=list(range(55, 101, 5))")
replace_once("    if not options:\n        return None, None", '''    if not options:
        # 已发布过新断点却全部缺失时，禁止静默退回第 50 轮。
        events = out / "events.jsonl"
        if events.exists():
            with events.open() as f:
                if any(r.get("saved") for r in map(json.loads, f) if r["event"] == "epoch"):
                    raise RuntimeError("Missing continuation checkpoints")
        path = out.parent / "epoch_050.ckpt"
        old = dict(signature, max_epochs=50, patience=50, milestones=list(range(5, 51, 5)))
        meta = check_state(path, old, epoch=50)
        if (meta["step"], meta["reason"], meta["wait_count"]) != (5700, "max_epochs", 47):
            raise RuntimeError("Wrong source checkpoint")
        # 只对这次入口返回续训标记，磁盘上的源断点保持原样。
        return path, dict(meta, reason="extend_50_to_100")''')
replace_once("    def on_train_start(self, trainer, pl_module):", '''    def on_train_start(self, trainer, pl_module):
        step = trainer.global_step
        opt = trainer.optimizers[0]
        if not (50 <= trainer.current_epoch < 100 and step == trainer.current_epoch * 114):
            raise RuntimeError("Incorrect resume progress")
        if not opt.state or any(int(v["step"]) != step for v in opt.state.values()):
            raise RuntimeError("AdamW state did not resume")
        if any(g["lr"] != 1e-5 for g in opt.param_groups):
            raise RuntimeError("Unexpected learning rate")
        if step == 5700:
            if self.early.wait_count != 47 or abs(float(self.early.best_score) - .26331499) > 1e-6:
                raise RuntimeError("EarlyStopping history did not resume")
            self.early.patience = self.cfg["patience"]
        if self.early.patience != 100:
            raise RuntimeError("Wrong patience")
        if trainer.is_global_zero:
            print("RESUME_OK", step, "lr=1e-5 patience=100", flush=True)''')
compile(s, str(p), "exec")
p.write_text(s)
print("Prepared", ext)
PY
sha256sum -c "$EXT/source.sha256"
bash scripts/h20/run768.sh check | tee "$EXT/check.log"
```

## 3. 预检、开训和首轮验收

首次 `check` 应显示 `next_epoch=51`、`resume` 指向 `$EXT/epoch_050.ckpt`、`steps_per_epoch=114`、`train=46411`、`val=13710`，输出目录为 `$EXT/train`。若出现 `resume=null`、`next_epoch=1` 或加载基线的提示，停止并排查。原配置里的 `warm_start_checkpoint` 仅保留作原始签名的一部分。

```bash
: "${CUDA_VISIBLE_DEVICES:?请确认调度器分配的 GPU}"
bash scripts/h20/run768.sh start 2>&1 | tee -a "$EXT/train.log"
```

在另一个终端激活同一环境并恢复 `EXT`，然后查看进度。下表的轮次均从 1 开始，Lightning 断点内部 `epoch` 从 0 开始。

```bash
cd "${EXT:?请恢复续训目录绝对路径}/code"
export MET_CONFIG="$EXT/resume_100.local.yaml"
bash scripts/h20/run768.sh status
tail -n 8 "$EXT/train/events.jsonl"
```

| 检查点 | 应看到的结果 |
|---|---|
| 首次恢复 | `RESUME_OK 5700 lr=1e-5 patience=100`，`start` 记录为 `next_epoch=51, global_step=5700, wait_count=47` |
| 首次优化 | `epoch=51, update=1, global_step=5701` |
| 第 51 轮完成 | `global_step=5814`，训练与验证损失均有限。回传作业号、GPU、目录、日志和预计完成时间 |
| 第 52 轮完成 | `global_step=5928`，已发布并回读 `train/checkpoints/last.ckpt`。第 53 轮应继续运行 |
| 第 75 轮完成 | `global_step=8550`，汇报当前和历史最低 `val_loss`，继续运行 |
| 第 100 轮完成 | `global_step=11400`、`reason=max_epochs`，保留 `last.ckpt` 和 `epoch_100.ckpt` |

**中断恢复**　需要计划停机时，在监控终端执行 `bash scripts/h20/run768.sh pause`，等本轮验证、保存和进程退出。再次分配设备后，恢复原环境、`EXT`、`MET_CONFIG`，进入 `$EXT/code`，执行 `status`、`check`，确认无活跃作业且恢复点为最新完整断点，再重复本节 `start` 命令。不要重复执行第 1、2 节。意外中断时未保存的轮次可能重算。若已完成 100 轮，直接进入验收。

## 4. 完成验收与回传

在训练进程正常退出后，从 `$EXT/code` 执行以下只读检查。最终验收直接检查断点，已完成的作业再次运行 `run768.sh check` 会被正常拒绝。

```bash
set -euo pipefail
cd "${EXT:?请恢复续训目录绝对路径}/code"
export MET_CONFIG="$EXT/resume_100.local.yaml"
sha256sum -c "$EXT/source.sha256"
python - <<'PY' | tee "$EXT/acceptance.log"
import json, os
from pathlib import Path
from scripts.h20 import train768 as t

if not __debug__:
    raise SystemExit("请关闭 Python -O 后重试")
cfg = t.production_config(os.environ["MET_CONFIG"])
out = Path(cfg["train_args"]["output_dir"])
sig = t.signature_for(cfg, t.PARAMS, t.N_TRAIN_12, t.N_VAL)
with (out / "events.jsonl").open() as f:
    rows = {r["epoch"]: r for r in map(json.loads, f) if r["event"] == "epoch"}
assert set(rows) == set(range(51, 101))
assert all(r["global_step"] == e * 114 for e, r in rows.items())
assert rows[100]["reason"] == "max_epochs"
root = out / "checkpoints"
for e in cfg["train_args"]["milestones"]:
    t.check_state(root / f"epoch_{e:03d}.ckpt", sig, epoch=e, scan=(e == 100))
for name in ("last.ckpt", "epoch_100.ckpt"):
    h = t.check_state(root / name, sig, epoch=100, scan=(name == "last.ckpt"))
    assert (h["step"], h["reason"], h["best_val"]) == (11400, "max_epochs", rows[100]["best_val"])
print("PASS", rows[100])
PY
```

- **训练结果**　回传 `prepare.log`、`check.log`、`train.log`、`train/events.jsonl`、`acceptance.log` 的位置，以及断点目录、源 SHA-256、总耗时和异常记录。若续训期间未刷新单步最低值，原作业的 `best.ckpt` 仍是历史最佳，新目录可以没有 `best.ckpt`。
- **评估交接**　列出第 50、55、…、100 轮的权重路径。优先完成训练并回传验收记录，单步 `val_loss` 与多步预报效果分别报告。

## 附录｜可选的 12 步预报复评

仅在已有独立评估资源和预算时执行，不影响续训进度。下面沿用原执行单的 Val 前 200 个事件做快速对比，重新测第 50 轮作为基准。该子集按时间排序，集中于 1 月上旬，强风暴事件较少。结论仅适用于该子集。完整 Val 复评时将 `limit_events` 改为 `None`，另设输出目录，且所有候选权重使用相同样本。Test 不参与选模。

按统一窗口、批量和种子使用 EMA 推理。汇总每份 `metrics.json` 的 `csi_from_mean_m`、`csi_m_from_mean_lead_time` 最后 4 项的均值（45–60 分钟）和 `crps_mean`，报告相对第 50 轮的差值。

```bash
set -euo pipefail
cd "${EXT:?请恢复续训目录绝对路径}/code"
: "${CUDA_VISIBLE_DEVICES:?请在单卡评估作业中执行}"
export MET_CONFIG="$EXT/resume_100.local.yaml"
python - <<'PY'
import os, yaml
from pathlib import Path
from met_lfm.config import load_config
cfg = load_config(os.environ["MET_CONFIG"])
cfg["eval_args"].update(split="val", limit_events=200, use_ema=True)
with (Path(os.environ["EXT"]) / "eval_val.local.yaml").open("x") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
PY
for e in {50..100..5}; do
    name=$(printf 'epoch_%03d' "$e")
    file="$EXT/train/checkpoints/$name.ckpt"
    if [[ "$e" == 50 ]]; then file="$EXT/epoch_050.ckpt"; fi
    python eval.py --config "$EXT/eval_val.local.yaml" --checkpoint "$file" \
        --split val --rollout 12 --members 4 --steps 10 --batch-size 1 --seed 42 \
        --output-dir "$EXT/eval/$name"
done
```
