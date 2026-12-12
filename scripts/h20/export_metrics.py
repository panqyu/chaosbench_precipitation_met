"""Build a shareable epoch snapshot. No network access or Git operations."""
import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

COLUMNS = ("epoch", "global_step", "train_loss_epoch", "val_loss_epoch",
           "world_size", "train_s", "val_s", "wall_s", "wait_count")
INTS = {"epoch", "global_step", "world_size", "wait_count"}
ROOT = Path(__file__).resolve().parents[2] / "metrics"
MARKER = '<script id="epochs" type="text/csv">'


def completed(run):
    """Follow the active checkpoint lineage. Ignore progress and a partial final line."""
    rows = {}
    with (run / "events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            if not line.strip():
                continue
            event = json.loads(line)
            if event["event"] == "start":
                start = event["next_epoch"]
                if event["params"] != 133974288 or event["global_step"] != (start - 1) * 127:
                    raise ValueError("Expected a full MeT-768 training run")
                rows = {n: row for n, row in rows.items() if n < start}
            if event["event"] == "epoch":
                n = event["epoch"]
                rows[n] = dict(epoch=n, global_step=event["global_step"],
                               train_loss_epoch=event["train_loss"], val_loss_epoch=event["val_loss"],
                               world_size=event["world"], train_s=event["train_s"],
                               val_s=event["val_s"], wall_s=event["wall_s"],
                               wait_count=event["wait_count"])
    return [rows[n] for n in sorted(rows)]


def numeric_csv(rows):
    """Only serialize finite, explicitly typed numbers. Never interpolate event strings."""
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    best = math.inf
    best_n = 0
    for n, row in enumerate(rows, 1):
        values = {k: (int if k in INTS else float)(row[k]) for k in COLUMNS}
        if any(not math.isfinite(v) or v < 0 for v in values.values()):
            raise ValueError(f"Invalid numeric measurement at epoch {n}")
        if values["val_loss_epoch"] < best:
            best, best_n = values["val_loss_epoch"], n
        if (values["epoch"] != n or n > 300 or values["global_step"] != n * 127
                or values["world_size"] not in (2, 4, 6, 8) or values["wait_count"] != n - best_n
                or values["wall_s"] <= 0 or values["train_s"] + values["val_s"] > values["wall_s"] + 0.002):
            raise ValueError(f"Inconsistent training progress at epoch {n}")
        writer.writerow(values)
    if not best_n:
        raise ValueError("No completed epoch")
    return out.getvalue()


def preview(browser, html, png):
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([str(browser), "--headless=new", "--disable-gpu", "--no-first-run",
                        "--disable-background-networking", "--disable-extensions", "--hide-scrollbars",
                        "--user-data-dir=" + profile, "--window-size=1200,820", "--force-device-scale-factor=1.5",
                        "--screenshot=" + str(png), html.as_uri() + "#preview"],
                       check=True, timeout=60)
        if not png.is_file() or png.stat().st_size < 10000:
            raise RuntimeError("Check browser rendering")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=Path, help="Directory containing the local training events")
    src.add_argument("--csv", type=Path, help="Already sanitized numeric epoch table")
    parser.add_argument("--stdout", action="store_true", help="Only emit numeric CSV")
    parser.add_argument("--browser", type=Path, help="Chrome or Chromium executable for PNG generation")
    args = parser.parse_args()
    if args.run:
        rows = completed(args.run)
    else:
        with args.csv.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    data = numeric_csv(rows)
    if args.stdout:
        sys.stdout.write(data)
        return
    if not args.browser:
        parser.error("Specify --browser for the static preview or use --stdout")
    page = ROOT / "index.html"
    head, tail = page.read_text(encoding="utf-8").split(MARKER)
    body = head + MARKER + "\n" + data + tail[tail.index("</script>"):]
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp)
        (stage / page.name).write_text(body, encoding="utf-8", newline="\n")
        (stage / "metrics.csv").write_text(data, encoding="utf-8", newline="\n")
        preview(args.browser, stage / page.name, stage / "loss_curves.png")
        for name in (page.name, "metrics.csv", "loss_curves.png"):
            os.replace(stage / name, ROOT / name)


if __name__ == "__main__":
    main()
