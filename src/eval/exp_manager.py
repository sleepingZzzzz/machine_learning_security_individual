"""Experiment data snapshots under runs/expN.

Note: log.md / baseline record-keeping is intentionally NOT automated here —
the user maintains those manually to encourage deeper reflection. This module
only archives experiment *data* (config snapshot, results, curves, manifest).
"""

from __future__ import annotations

import json
import csv
import importlib.metadata
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from src import config as cfg
from src.data.selection import sha256_file


def runs_dir() -> Path:
    return cfg.RUNS_DIR


def next_exp_id() -> int:
    root = runs_dir()
    root.mkdir(parents=True, exist_ok=True)
    max_id = 0
    for p in root.iterdir():
        if p.is_dir():
            m = re.fullmatch(r"exp(\d+)", p.name)
            if m:
                max_id = max(max_id, int(m.group(1)))
    return max_id + 1


def exp_dir(exp_id: int) -> Path:
    return runs_dir() / f"exp{exp_id}"


def capture_environment(device) -> dict[str, Any]:
    """Capture the actual environment and source tree, including uncommitted code."""
    import torch

    def git(*args):
        try:
            result = subprocess.run(["git", "-C", str(cfg.PROJECT_ROOT), *args],
                                    capture_output=True, text=True, check=True)
            return result.stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    packages = {}
    for name in ("torch", "torchvision", "robustbench", "timm", "numpy", "Pillow", "matplotlib", "tqdm"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    paths = sorted((cfg.PROJECT_ROOT / "src").rglob("*.py"))
    paths += [cfg.PROJECT_ROOT / "datasets" / "download.py", cfg.PROJECT_ROOT / "requirements.txt"]
    status = git("status", "--porcelain")
    return {
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "packages": packages, "device": str(device),
        "cuda_runtime": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "git_head": git("rev-parse", "HEAD"), "git_status": status,
        "git_dirty": bool(status) if status is not None else None,
        "source_sha256": {str(p.relative_to(cfg.PROJECT_ROOT)).replace('\\', '/'): sha256_file(p)
                          for p in paths if p.is_file()},
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "reproducibility_note": "Seeds are recorded; bitwise equality across devices or library versions is not guaranteed.",
    }


def set_run_status(out: Path, status: str, error: str | None = None) -> None:
    value = {"status": status, "timestamp": datetime.now().astimezone().isoformat(), "error": error}
    (out / "status.json").write_text(json.dumps(value, indent=2), encoding="utf-8")


def begin_experiment(hyperparams: dict, selection: dict, records: list[dict],
                     args: dict, environment: dict) -> tuple[int, Path]:
    """Freeze configuration and exact inputs before model loading or evaluation."""
    while True:
        exp_id = next_exp_id()
        out = exp_dir(exp_id)
        try:
            out.mkdir(exist_ok=False)
            break
        except FileExistsError:
            continue
    index_path = out / "selected_indices.csv"
    with index_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    protocol = {
        "timestamp": datetime.now().astimezone().isoformat(), "argv": sys.argv,
        "cwd": str(Path.cwd()), "arguments": args,
        "configuration": hyperparams, "selection": selection,
        "selected_indices_sha256": sha256_file(index_path),
    }
    for name, value in (("config.json", hyperparams), ("protocol.json", protocol),
                        ("environment.json", environment)):
        (out / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
    if selection.get("split_manifest") is not None:
        (out / "split_manifest.json").write_text(json.dumps(selection["split_manifest"], indent=2), encoding="utf-8")
        source = Path(selection["exclusions_path"])
        shutil.copy2(source, out / "excluded_ids.txt")
    set_run_status(out, "prepared")
    return exp_id, out


def export_experiment(source: Path, destination: Path) -> None:
    """Copy a completed snapshot to a new display directory, never overwrite."""
    if json.loads((source / "status.json").read_text(encoding="utf-8"))["status"] != "completed":
        raise ValueError("Only completed experiments may be exported")
    if destination.exists():
        raise FileExistsError(f"Export destination already exists: {destination}")
    shutil.copytree(source, destination)


def snapshot_hyperparameters(
    *,
    n_samples: int,
    epsilons: list[float],
    batch_size: int,
    whitebox: bool = False,
    transfer_opts: dict[str, Any] | None = None,
    surrogate_name: str | None = None,
    surrogate_members: list[str] | None = None,
    dataset: str | None = None,
    targets: list[str] | None = None,
    image_size: int | None = None,
    indices_csv: str | None = None,
) -> dict[str, Any]:
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "surrogate_model": surrogate_name or cfg.SURROGATE_MODEL_NAME,
        "surrogate_members": surrogate_members or [cfg.SURROGATE_MODEL_NAME],
        "target_models": targets if targets is not None else list(cfg.TARGET_MODEL_NAMES),
        "include_whitebox": whitebox,
        "transfer_opts": transfer_opts or {},
        "dataset": dataset or cfg.DATASET,
        "threat_model": cfg.THREAT_MODEL,
        "n_samples": n_samples,
        "epsilons": epsilons,
        "batch_size": batch_size,
        "pgd_steps": cfg.PGD_STEPS,
        "pgd_random_start": cfg.PGD_RANDOM_START,
        "gaussian_variance": cfg.GAUSSIAN_VARIANCE,
        "resize_size": None if dataset == "cifar10" else cfg.RESIZE_SIZE,
        "image_size": image_size if image_size is not None else cfg.IMAGE_SIZE,
        "indices_csv": indices_csv if indices_csv is not None else str(cfg.INDICES_CSV),
    }


def save_experiment(
    *,
    exp_id: int,
    hyperparams: dict[str, Any],
    manifest: dict[str, Any],
    results_csv: Path,
    curves_png: Path,
    elapsed_sec: float,
    panels_png: Path | None = None,
) -> Path:
    out = exp_dir(exp_id)
    out.mkdir(parents=True, exist_ok=True)

    (out / "config.json").write_text(json.dumps(hyperparams, indent=2), encoding="utf-8")
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    paths = {
        "results_csv": "results.csv",
        "curves_png": "curves.png",
        "config": "config.json",
        "manifest": "run_manifest.json",
    }
    if panels_png is not None:
        paths["panels_png"] = "curves_panels.png"

    meta = {
        "exp_id": exp_id,
        "elapsed_sec": round(elapsed_sec, 2),
        "paths": paths,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    shutil.copy2(results_csv, out / "results.csv")
    shutil.copy2(curves_png, out / "curves.png")
    if panels_png is not None:
        shutil.copy2(panels_png, out / "curves_panels.png")
    return out
