# Pure Swin-MeT-768 正则化续训操作单

请在原 SEVIR 服务器上执行一次完整断点续训。请保留原目录与三个检查点，所有新日志和权重写入独立目录。旧作业应已停止写入。只读取本项目可信的 Lightning 完整检查点。

| 核对项 | 续训设置 |
|---|---|
| 模型 | Pure Swin-MeT-768，18 层，窗口 8，移位 4，133,974,288 个可训练参数 |
| AdamW | 学习率保持 `0.0001`，恢复优化器后将所有参数组的 `weight_decay` 从 `0.0001` 改为 `0.01` |
| DropPath | `drop_path_rate=0.2`，18 层从 0 线性增加至 0.2。注意力与 MLP 分开抽样，同一样本 13 帧历史共享掩码。验证和推理关闭 |
| 进度 | 恢复模型、EMA、AdamW 一阶和二阶矩、epoch、global_step 和历史最佳验证值。总上限 300 轮，每轮 127 步，有效批量 408 |
| 早停 | 保留原等待计数。仅当旧作业已耗尽 32 轮耐心时，重置等待计数为 0，保留历史最佳值。新目录若未刷新历史最佳值，可能没有新的 `best.ckpt` |

## 1. 准备独立代码和输出目录

在 Linux 的 Bash 中激活原训练环境。将 `REPO` 设为含本次修改的 MeT 代码目录，`CKPTS` 设为存放三个原始检查点的目录。输出写入当前路径下的新目录。

```bash
set -euo pipefail
REPO="$(realpath /替换为更新后的MeT代码目录)"
CKPTS="$(realpath /替换为原检查点目录)"
export CKPTS
test -f "$REPO/tests/test_swin_resume.py"
RUN="$(mktemp -d "$PWD/swin_resume.XXXXXXXX")"
export RUN
echo "RUN=$RUN"
mkdir "$RUN/code"
cp -R "$REPO"/{configs,met_lfm,scripts,tests,eval.py} "$RUN/code/"
```

## 2. 选择源检查点，只执行一次

在上一步的同一个 Bash 环境运行。程序核对三个文件的配置、训练步数、优化器和 EMA，按内部完成轮次选择最新文件，同轮优先 `last.ckpt`。若任一文件损坏或配置不符，请保留日志并停止，避免跳过最新进度。沿用旧训练时的绝对数据、AE 与元数据路径，请保持这些路径可读。

```bash
set -euo pipefail
cd "$RUN/code"
export MET_CONFIG="$RUN/swin_resume.yaml"
export OMP_NUM_THREADS=1
python -m unittest discover -s tests -p 'test_swin*.py' -v 2>&1 | tee "$RUN/tests.log"
python - <<'PY' | tee "$RUN/selection.log"
import os
from pathlib import Path
import torch
import yaml
from met_lfm.config import load_config, PATH_KEYS
from scripts.h20.train768 import PARAMS, N_TRAIN, N_VAL, check_state, signature_for

root, run = Path(os.environ["CKPTS"]), Path(os.environ["RUN"])
cfg = load_config("configs/met_sevir_768_swin.yaml")
saved = torch.load(root / "last.ckpt", map_location="cpu", weights_only=False, mmap=True)["h20"]["signature"]
for section, key in (("model_args", "model"), ("data_args", "data")):
    for field in PATH_KEYS[section]:
        cfg[section][field] = saved[key][field]
        if not Path(cfg[section][field]).exists():
            raise FileNotFoundError(cfg[section][field])
old = signature_for(cfg, PARAMS, N_TRAIN, N_VAL)
old["model"] = dict(old["model"], weight_decay=1e-4)
del old["model"]["drop_path_rate"]
candidates = []
for name in ("last.ckpt", "best.ckpt", "epoch_100.ckpt"):
    path = root / name
    meta = check_state(path, old, epoch=100 if name == "epoch_100.ckpt" else None)
    print(name, "epoch", meta["epoch"], "step", meta["step"], "wait", meta["wait_count"], "reason", meta["reason"])
    candidates.append((meta["epoch"], path))
epoch, src = max(candidates, key=lambda pair: pair[0])
if epoch >= 300:
    raise RuntimeError("Already at the 300-epoch limit")
check_state(src, old, epoch=epoch, scan=True)
cfg["train_args"].update(output_dir=str(run / "train"), swin_resume_checkpoint=str(src))
cfg["eval_args"]["output_dir"] = str(run / "eval")
with Path(os.environ["MET_CONFIG"]).open("x", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print("SOURCE", src, "NEXT_EPOCH", epoch + 1, "GLOBAL_STEP", epoch * 127, "RUN", run)
PY
bash scripts/h20/run768.sh check 2>&1 | tee "$RUN/check.log"
```

请核对 `check` 输出的 `resume` 与 `SOURCE` 一致，`next_epoch` 与 `NEXT_EPOCH` 一致，训练和验证窗口分别为 51,447 和 13,710。若选中第 100 轮，应从第 101 轮、全局步数 12,700 继续。若出现 `resume=null`、`next_epoch=1` 或任何报错，请停止。记录上方打印的 `RUN` 绝对路径。

## 3. 在调度器的 GPU 作业内启动

在与原训练相同的 Python 环境中执行，保持调度器分配的 `CUDA_VISIBLE_DEVICES`。支持单机 2、4、6、8 卡，优先沿用原卡数。只启动一份脚本，脚本内部自行拉起 DDP。使用本节前请替换第一行路径。重启时也只执行本节，复用同一个 `RUN`。

```bash
export RUN='/替换为第1步已创建的RUN绝对路径'
set -euo pipefail
cd "$RUN/code"
export MET_CONFIG="$RUN/swin_resume.yaml"
test -s "$MET_CONFIG"
echo "${CUDA_VISIBLE_DEVICES:?需要在已获配 GPU 的作业内运行}"
python - <<'PY'
import os
from scripts.h20.train768 import production_config
cfg = production_config(os.environ["MET_CONFIG"])
assert cfg["train_args"]["swin_resume_checkpoint"]
assert cfg["train_args"]["output_dir"] == os.path.join(os.environ["RUN"], "train")
PY
bash scripts/h20/run768.sh start 2>&1 | tee -a "$RUN/train.log"
```

- **第一步更新前**，检查 `$RUN/train/events.jsonl` 的 `swin_resume` 记录。应有 `lr=0.0001`、`weight_decay=0.01`、`drop_path_rate=0.2` 和已恢复的非零 `global_step`。随后 `start` 给出下一轮编号。缺少记录或数值不符时请停止并回传日志。
- **首个续训轮次结束后**，确认训练和验证损失有限、`global_step` 增加 127。每两个完整轮次更新 `last.ckpt`，暂停或结束时也会保存。新目录中已有检查点时优先使用其中最新的完整进度。无需再次导入旧文件。
- **暂停与恢复**，在另一终端恢复同一环境并设置相同的 `RUN` 和 `MET_CONFIG`，进入 `$RUN/code` 后执行 `bash scripts/h20/run768.sh status` 或 `bash scripts/h20/run768.sh pause`。暂停会等本轮验证和保存完成。请勿运行原版从头训练命令、`probe` 或 `warm_start`。
- **请回传** 作业号、卡数、`RUN` 路径、源文件与轮次、`swin_resume` 和 `start` 两条日志、首轮损失及首个新检查点路径。若失败，请保留现场并回传报错，切勿覆盖原检查点。
