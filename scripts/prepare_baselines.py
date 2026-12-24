"""Fetch only the pinned model sources needed for SEVIR baselines. No training code or weights."""

from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1] / "met_lfm" / "_upstream"


def fetch(folder, repo, revision, prefix, files):
    for name in files:
        source = name if name == "LICENSE" else prefix + name
        path = ROOT / folder / name
        if path.exists():
            continue
        url = f"https://raw.githubusercontent.com/{repo}/{revision}/{source}"
        print(url, flush=True)
        with urlopen(url, timeout=45) as response:
            data = response.read()
        if folder == "simvp" and name == "model.py":
            # Upstream expects model.py and modules.py on the top-level import path.
            data = data.replace(b"from modules import ", b"from .modules import ")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


if __name__ == "__main__":
    fetch("simvp", "gaozhangyang/SimVP-Simpler-yet-Better-Video-Prediction",
          "4dcd4451282e014573ca4346ced8223e342f7893", "", ["model.py", "modules.py"])
    fetch("earthformer", "amazon-science/earth-forecasting-transformer",
          "7732b03bdb366110563516c3502315deab4c2026", "src/earthformer/",
          ["LICENSE", "utils/registry.py", "cuboid_transformer/cuboid_transformer.py",
           "cuboid_transformer/cuboid_transformer_patterns.py", "cuboid_transformer/utils.py"])
