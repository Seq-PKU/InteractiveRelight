from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ROOT = Path("models")
DINO_REPO_URL = "https://github.com/facebookresearch/dinov2.git"
DINO_REPO_REL_PATH = Path("depths/dinov2")
DINO_REPO_MARKER = DINO_REPO_REL_PATH / "dinov2" / "hub" / "depthers.py"

FILES = {
    "dinov2-small-depth": [
        (
            "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
            "depths/dinov2/checkpoints/dinov2_vits14_pretrain.pth",
        ),
        (
            "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_nyu_dpt_head.pth",
            "depths/dinov2/checkpoints/dinov2_vits14_nyu_dpt_head.pth",
        ),
    ],
}


def project_path(path: Path) -> Path:
    if path.expanduser().is_absolute():
        return path.expanduser()
    return PROJECT_ROOT / path


def ensure_dinov2_repo(model_root: Path, repo_url: str) -> None:
    repo_dir = model_root / DINO_REPO_REL_PATH
    marker = model_root / DINO_REPO_MARKER
    if marker.exists():
        print(f"exists: {repo_dir}")
        return

    repo_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = repo_dir.parent / ".dinov2-clone-tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    print(f"clone: {repo_url}")
    print(f"   -> {repo_dir}")
    subprocess.run(["git", "clone", "--depth", "1", repo_url, str(tmp_dir)], check=True)
    for child in tmp_dir.iterdir():
        if child.name == ".git":
            continue
        target = repo_dir / child.name
        if target.exists():
            continue
        shutil.move(str(child), str(target))
    shutil.rmtree(tmp_dir)


def download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"exists: {dst}")
        return
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    print(f"download: {url}")
    print(f"      -> {dst}")
    with urllib.request.urlopen(url) as response, tmp.open("wb") as f:
        shutil.copyfileobj(response, f)
    os.replace(tmp, dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", type=Path, default=Path(os.environ.get("RTDR_MODEL_ROOT", str(DEFAULT_MODEL_ROOT))))
    parser.add_argument("--dinov2-repo-url", default=DINO_REPO_URL)
    parser.add_argument(
        "--group",
        action="append",
        choices=sorted([*FILES, "dinov2-source"]),
        default=None,
        help="Model group to download. Defaults to DINOv2 source plus small depth checkpoints.",
    )
    args = parser.parse_args()

    model_root = project_path(args.model_root)
    groups = args.group or ["dinov2-source", "dinov2-small-depth"]
    for group in groups:
        if group == "dinov2-source":
            ensure_dinov2_repo(model_root, args.dinov2_repo_url)
            continue
        for url, rel_path in FILES[group]:
            download(url, model_root / rel_path)


if __name__ == "__main__":
    main()
