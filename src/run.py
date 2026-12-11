"""Main entry point: smoke test and full security evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import tempfile
import time
from functools import partial
from pathlib import Path
from dataclasses import asdict

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.attacks.gaussian_linf import gaussian_linf_baseline
from src.attacks.pgd_linf import pgd_linf
from src.attacks.transfer_pgd import transfer_pgd_linf
from src.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_RUN_SEED,
    DEFAULT_SELECTION_SEED,
    DEFAULT_SEED,
    CIFAR10_PER_CLASS,
    DATA_ROOT,
    IMAGE_DIR,
    HOLDOUT_IMAGE_DIR,
    HOLDOUT_INDICES_CSV,
    HOLDOUT_MANIFEST,
    DI_PROB,
    EPSILONS,
    GAUSSIAN_VARIANCE,
    IMAGE_SIZE,
    INDICES_CSV,
    MI_MOMENTUM,
    PGD_RANDOM_START,
    PGD_STEPS,
    ROBUST_MODEL_NAME,
    STANDARD_MODEL_NAME,
    SUBMISSION_INDICES_CSV,
    TI_KERNEL_SIZE,
    TI_SIGMA,
    TRANSFER_LOSS,
    get_dataset_profile,
)
from src.data.cifar_subset import CIFAR10Balanced
from src.data.imagenet_subset import ImageNetSubset, load_indices
from src.data.selection import select_classes, sha256_file, validate_imagenet_indices
from src.data.transforms import get_eval_transform
from src.eval.auc import compute_auc
from src.eval.exp_manager import (
    begin_experiment,
    capture_environment,
    export_experiment,
    set_run_status,
    save_experiment,
    snapshot_hyperparameters,
)
from src.eval.robust_accuracy import accuracy, robust_accuracy
from src.eval.sec_curve import plot_per_model_panels, plot_security_curves
from src.models.ensemble import EnsembleModel
from src.models.robustbench_loader import (
    list_available_models,
    list_recommended_robust_models,
    load_robustbench_model,
)


def _tensor_dataset(subset: ImageNetSubset):
    """Apply eval transform (to [0,1] tensor) and yield (tensor, label)."""
    tfm = get_eval_transform()
    tensors, labels = [], []
    for row in subset.indices:
        from PIL import Image

        path = subset.image_dir / f"{row.image_id}.JPEG"
        img = Image.open(path).convert("RGB")
        tensors.append(tfm(img))
        labels.append(row.class_idx)
    return torch.stack(tensors), torch.tensor(labels, dtype=torch.long)


class TensorDataset(torch.utils.data.Dataset):
    def __init__(self, xs: torch.Tensor, ys: torch.Tensor):
        self.xs = xs
        self.ys = ys

    def __len__(self):
        return len(self.ys)

    def __getitem__(self, idx):
        return self.xs[idx], self.ys[idx]


def make_loader(subset: ImageNetSubset, batch_size: int) -> DataLoader:
    xs, ys = _tensor_dataset(subset)
    return DataLoader(TensorDataset(xs, ys), batch_size=batch_size, shuffle=False)


def build_eval_loader(
    data_kind: str,
    *,
    batch_size: int,
    split: str | None = None,
    num_classes: int | None = None,
    selection_seed: int = DEFAULT_SELECTION_SEED,
) -> tuple[DataLoader, dict, list[dict]]:
    """Select whole classes from a fixed split and retain the exact evaluated IDs."""
    metadata = {"dataset": data_kind, "selection_seed": selection_seed}
    if data_kind == "imagenet":
        split = split or "dev"
        choices = {"dev": (INDICES_CSV, IMAGE_DIR, 4),
                   "legacy-submission": (SUBMISSION_INDICES_CSV, IMAGE_DIR, 1),
                   "holdout": (HOLDOUT_INDICES_CSV, HOLDOUT_IMAGE_DIR, 1)}
        if split not in choices:
            raise ValueError(f"Unknown ImageNet split: {split}")
        csv_path, image_dir, per_class = choices[split]
        rows = load_indices(csv_path)
        validate_imagenet_indices(rows, per_class)
        if split == "holdout":
            manifest = json.loads(HOLDOUT_MANIFEST.read_text(encoding="utf-8"))
            if manifest["indices_sha256"] != sha256_file(csv_path):
                raise ValueError("Holdout index hash differs from its frozen split manifest")
            exclusions_path = HOLDOUT_MANIFEST.parent / "excluded_ids.txt"
            if manifest["excluded_ids_sha256"] != sha256_file(exclusions_path):
                raise ValueError("Holdout exclusion hash mismatch")
            excluded = set(exclusions_path.read_text(encoding="utf-8").splitlines())
            if {row.image_id for row in rows} & excluded:
                raise ValueError("Holdout overlaps the recorded exclusion set")
            historical_checks = []
            for source in manifest["exclusion_sources"]:
                path = DATA_ROOT / source["file"]
                # The archived exclusion list is sufficient on a new machine.
                # If a historical index is present, it must still match.
                if path.exists() and sha256_file(path) != source["sha256"]:
                    raise ValueError(f"Historical exclusion index changed: {path}")
                historical_checks.append({"file": source["file"],
                                          "status": "verified" if path.exists() else "absent; frozen exclusions used"})
            for row in rows:
                if sha256_file(image_dir / f"{row.image_id}.JPEG") != manifest["image_sha256"][row.image_id]:
                    raise ValueError(f"Holdout JPEG hash mismatch: {row.image_id}")
            metadata.update(split_manifest=manifest, exclusions_path=str(exclusions_path),
                            historical_index_checks=historical_checks)
        classes = select_classes((r.class_idx for r in rows), num_classes, selection_seed)
        selected = [r for r in rows if r.class_idx in classes]
        subset = ImageNetSubset(image_dir=image_dir, indices=selected)
        missing = [r.image_id for r in selected if not (image_dir / f"{r.image_id}.JPEG").is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} selected images missing; first IDs: {missing[:5]}")
        records = [asdict(row) for row in selected]
        metadata.update(split=split, data_source=str(csv_path), source_indices_sha256=sha256_file(csv_path),
                        classes=classes, per_class=per_class)
        loader = make_loader(subset, batch_size=batch_size)
    elif data_kind == "cifar10":
        if split is not None:
            raise ValueError("--split is ImageNet-only; CIFAR-10 uses its balanced test subset")
        subset = CIFAR10Balanced(num_classes=num_classes, selection_seed=selection_seed)
        loader = DataLoader(subset, batch_size=batch_size, shuffle=False)
        records = [{"dataset_index": i, "class_idx": int(subset.base.targets[i])} for i in subset.selected]
        metadata.update(split="test", data_source="cifar10:balanced_test", classes=subset.classes,
                        per_class=CIFAR10_PER_CLASS, sample_seed=subset.sample_seed)
    else:
        raise ValueError(f"Unknown data_kind: {data_kind!r}")
    metadata.update(n_samples=len(records), num_classes=len(metadata["classes"]))
    print(f"Split={metadata['split']}, classes={metadata['num_classes']}, "
          f"per_class={metadata['per_class']}, n_samples={len(records)}")
    print(f"Indices/source: {metadata['data_source']}")
    return loader, metadata, records


def cmd_list_models() -> None:
    names = list_available_models()
    recommended = list_recommended_robust_models()
    print(f"Available ImageNet Linf models ({len(names)}):")
    for n in names:
        mark = " [recommended robust]" if n in recommended else ""
        mark = " [default standard]" if n == STANDARD_MODEL_NAME else mark
        mark = " [default robust]" if n == ROBUST_MODEL_NAME else mark
        print(f"  - {n}{mark}")
    print(f"\nDefault pair: {STANDARD_MODEL_NAME} (non-robust) + {ROBUST_MODEL_NAME} (robust)")


def evaluate_model(
    model_name: str,
    loader: DataLoader,
    device: torch.device,
    epsilons: list[float],
) -> dict[str, list[float]]:
    # RobustBench ImageNet models already apply ImageNet normalization internally.
    model = load_robustbench_model(model_name, device=device)

    results: dict[str, list[float]] = {"pgd": [], "gaussian": []}

    for eps in epsilons:
        if eps <= 0:
            acc = accuracy(model, loader, device)
            results["pgd"].append(acc)
            results["gaussian"].append(acc)
            continue

        pgd_fn = partial(
            pgd_linf,
            eps=eps,
            steps=PGD_STEPS,
            step_size=eps / 4,
            random_start=PGD_RANDOM_START,
        )
        gauss_fn = lambda m, x, y, e=eps: gaussian_linf_baseline(x, e, variance=GAUSSIAN_VARIANCE)

        results["pgd"].append(robust_accuracy(model, loader, pgd_fn, device))
        results["gaussian"].append(robust_accuracy(model, loader, gauss_fn, device))

    return results


def _pgd_craft(model, x, y, eps):
    return pgd_linf(
        model, x, y,
        eps=eps, steps=PGD_STEPS, step_size=eps / 4, random_start=PGD_RANDOM_START,
    )


def _transfer_craft(model, x, y, eps, opts: dict, image_size: int = IMAGE_SIZE):
    """Surrogate-side crafting with transfer enhancements (MI/DI/TI/margin)."""
    return transfer_pgd_linf(
        model, x, y,
        eps=eps, steps=PGD_STEPS, step_size=eps / 4, random_start=PGD_RANDOM_START,
        momentum=opts["momentum"], di_prob=opts["di_prob"],
        ti_kernel_size=opts["ti_kernel"], ti_sigma=opts["ti_sigma"],
        loss=opts["loss"], image_size=image_size,
    )


def _default_transfer_opts() -> dict:
    return {"loss": "ce", "momentum": 0.0, "di_prob": 0.0, "ti_kernel": 0, "ti_sigma": 0.0}


def evaluate_suite(
    surrogate,
    surrogate_name: str,
    target_models: dict,
    loader: DataLoader,
    device: torch.device,
    epsilons: list[float],
    *,
    whitebox: bool = False,
    transfer_opts: dict | None = None,
    image_size: int = IMAGE_SIZE,
) -> dict[str, dict[str, list[float]]]:
    """
    Transfer (black-box) evaluation.

    Adversarial examples are crafted ONCE on the surrogate per batch, then transferred
    to each held-out target model (attack key ``pgd_transfer``). The Gaussian baseline
    (model-agnostic) is reported per model. With ``whitebox=True`` we also craft PGD on
    each model itself (``pgd_whitebox``) as a reference, not a certified bound, and include the
    surrogate as a reported model.
    """
    if transfer_opts is None:
        transfer_opts = _default_transfer_opts()

    report_models: dict = dict(target_models)
    if whitebox:
        report_models = {surrogate_name: surrogate, **target_models}

    results: dict[str, dict[str, list[float]]] = {}
    for name in report_models:
        results[name] = {"pgd_transfer": [], "gaussian": []} if name in target_models else {"gaussian": []}
        if whitebox:
            results[name]["pgd_whitebox"] = []

    for eps in epsilons:
        if eps <= 0:
            for name, m in report_models.items():
                acc = accuracy(m, loader, device)
                for key in results[name]:
                    results[name][key].append(acc)
            continue

        tgt_pgd_correct = {n: 0 for n in target_models}
        gauss_correct = {n: 0 for n in report_models}
        total = 0
        for images, labels in tqdm(loader, desc=f"transfer eps={eps:.4f}", leave=False):
            images = images.to(device)
            labels = labels.to(device)
            total += labels.size(0)

            x_adv = _transfer_craft(surrogate, images, labels, eps, transfer_opts, image_size)
            x_gauss = gaussian_linf_baseline(images, eps, variance=GAUSSIAN_VARIANCE)
            with torch.no_grad():
                for name, m in report_models.items():
                    gauss_correct[name] += (m(x_gauss).argmax(1) == labels).sum().item()
                for name, m in target_models.items():
                    tgt_pgd_correct[name] += (m(x_adv).argmax(1) == labels).sum().item()

        for name in report_models:
            results[name]["gaussian"].append(gauss_correct[name] / max(total, 1))
        for name in target_models:
            results[name]["pgd_transfer"].append(tgt_pgd_correct[name] / max(total, 1))

        if whitebox:
            for name, m in report_models.items():
                wb_fn = lambda mm, x, y, e=eps, mdl=m: _pgd_craft(mdl, x, y, e)
                results[name]["pgd_whitebox"].append(robust_accuracy(m, loader, wb_fn, device))

    return results


def save_results_csv(
    out_path: Path,
    epsilons: list[float],
    all_results: dict[str, dict[str, list[float]]],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "attack", "epsilon", "robust_accuracy"])
        for model_name, attacks in all_results.items():
            for attack_name, accs in attacks.items():
                for eps, acc in zip(epsilons, accs):
                    w.writerow([model_name, attack_name, eps, f"{acc:.6f}"])


def cmd_smoke(args: argparse.Namespace) -> None:
    device = choose_device(args.device)
    seed_run(args.seed)
    print(f"Device: {device}")

    subset = ImageNetSubset()
    if args.smoke_samples > len(subset):
        raise ValueError("smoke-samples exceeds available images")
    selected = random.Random(args.selection_seed).sample(subset.indices, args.smoke_samples)
    loader = make_loader(ImageNetSubset(indices=selected), batch_size=args.batch_size)

    model_names = [args.model or STANDARD_MODEL_NAME]
    if args.with_robust:
        model_names.append(ROBUST_MODEL_NAME)

    epsilons = [0.0, args.eps]
    for model_name in model_names:
        print(f"\nSmoke test: model={model_name}, n={args.smoke_samples}, eps={epsilons}")
        results = evaluate_model(model_name, loader, device, epsilons)
        for attack, accs in results.items():
            print(f"  {attack}: {accs}")


def choose_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; no evaluation was started")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def seed_run(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def cmd_full(args: argparse.Namespace) -> None:
    device = choose_device(args.device)
    seed_run(args.seed)
    print(f"Device: {device}")
    export_dir = Path(args.export_dir).resolve() if args.export_dir else None
    if export_dir is not None and export_dir.exists():
        raise FileExistsError(f"Export destination already exists; refusing overwrite: {export_dir}")

    profile = get_dataset_profile(args.dataset)
    loader, selection, records = build_eval_loader(
        profile.data_kind, batch_size=args.batch_size, split=args.split,
        num_classes=args.num_classes, selection_seed=args.selection_seed,
    )
    n_samples = selection["n_samples"]
    data_source = selection["data_source"]
    epsilons = EPSILONS if args.epsilons is None else args.epsilons
    transfer_opts = {
        "loss": args.transfer_loss if args.transfer_loss is not None else TRANSFER_LOSS,
        "momentum": args.mi_momentum if args.mi_momentum is not None else MI_MOMENTUM,
        "di_prob": args.di_prob if args.di_prob is not None else DI_PROB,
        "ti_kernel": args.ti_kernel if args.ti_kernel is not None else TI_KERNEL_SIZE,
        "ti_sigma": TI_SIGMA,
    }
    use_ensemble = args.surrogate_ensemble or (profile.surrogate_mode == "ensemble")
    surrogate_members = list(profile.surrogate_ensemble) if use_ensemble else [profile.surrogate_single]
    surrogate_name = "Ensemble[" + "+".join(surrogate_members) + "]" if use_ensemble else profile.surrogate_single
    hyperparams = snapshot_hyperparameters(
        n_samples=n_samples, epsilons=epsilons, batch_size=args.batch_size,
        whitebox=args.whitebox, transfer_opts=transfer_opts, surrogate_name=surrogate_name,
        surrogate_members=surrogate_members, dataset=profile.name, targets=list(profile.targets),
        image_size=profile.image_size, indices_csv=data_source,
    )
    hyperparams.update(
        split=selection["split"], num_classes=selection["num_classes"], per_class=selection["per_class"],
        run_seed=args.seed, selection_seed=args.selection_seed,
        step_size_rule="epsilon / 4", surrogate_ensemble_weights=(
            profile.surrogate_ensemble_weights if use_ensemble else None),
        cifar_sample_seed=DEFAULT_SEED if profile.data_kind == "cifar10" else None,
    )
    environment = capture_environment(device)
    arguments = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    exp_id, out = begin_experiment(hyperparams, selection, records, arguments, environment)
    print(f"Frozen protocol: {out / 'protocol.json'}")
    print(f"Surrogate: {surrogate_name}")
    print(f"Targets: {', '.join(profile.targets)}")
    print(f"Transfer options: {transfer_opts}; run seed={args.seed}")

    try:
        def load(name):
            return load_robustbench_model(name, device=device, dataset=profile.rb_dataset)

        members = [load(name) for name in surrogate_members]
        surrogate = (EnsembleModel(members, profile.surrogate_ensemble_weights).to(device).eval()
                     if use_ensemble else members[0])
        target_models = {name: load(name) for name in profile.targets}
        # Isolate attack RNG from random draws during model construction/loading.
        seed_run(args.seed)
        set_run_status(out, "running")
        t0 = time.time()
        all_results = evaluate_suite(
            surrogate, surrogate_name, target_models, loader, device, epsilons,
            whitebox=args.whitebox, transfer_opts=transfer_opts, image_size=profile.image_size,
        )
        auc_table = {
            name: {attack: compute_auc(epsilons, accs) for attack, accs in attacks.items()}
            for name, attacks in all_results.items()
        }
        elapsed = time.time() - t0
        manifest = {
            "dataset": profile.name, "split": selection["split"], "data_source": data_source,
            "epsilons": epsilons, "results": all_results, "auc": auc_table, "n_samples": n_samples,
            "num_classes": selection["num_classes"], "per_class": selection["per_class"],
            "surrogate": surrogate_name, "surrogate_members": surrogate_members,
            "targets": list(profile.targets), "whitebox": args.whitebox, "transfer_opts": transfer_opts,
            "run_seed": args.seed, "selection_seed": args.selection_seed,
            "selected_indices_sha256": sha256_file(out / "selected_indices.csv"),
            "elapsed_sec": round(elapsed, 2), "timing_scope": "evaluation and AUC, excluding data/model loading",
        }
        surrogate_whitebox = all_results.get(surrogate_name, {}).get("pgd_whitebox") if args.whitebox else None
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "results.csv"
            png_path = Path(td) / "curves.png"
            panels_path = Path(td) / "curves_panels.png"
            save_results_csv(csv_path, epsilons, all_results)
            plot_security_curves(all_results, epsilons, png_path)
            plot_per_model_panels(all_results, epsilons, panels_path,
                                  surrogate_name=surrogate_name, surrogate_whitebox=surrogate_whitebox)
            saved = save_experiment(
                exp_id=exp_id, hyperparams=hyperparams, manifest=manifest, results_csv=csv_path,
                curves_png=png_path, elapsed_sec=elapsed, panels_png=panels_path,
            )
        set_run_status(out, "completed")
    except BaseException as exc:
        set_run_status(out, "failed", f"{type(exc).__name__}: {exc}")
        raise
    for name, attacks in auc_table.items():
        print(f"{name}: {attacks}")
    print(f"Saved experiment data to {saved}")
    if export_dir is not None:
        export_experiment(saved, export_dir)
        print(f"Exported display snapshot to {export_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="MLSec Individual evaluation pipeline")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list-models", action="store_true", help="List ImageNet Linf models")
    action.add_argument("--smoke", action="store_true", help="Plain ImageNet PGD diagnostic (not the full transfer suite)")
    action.add_argument("--full", action="store_true", help="Run the transfer evaluation suite")
    parser.add_argument("--dataset", choices=["imagenet", "cifar10"], default="imagenet")
    parser.add_argument("--split", choices=["dev", "legacy-submission", "holdout"], default=None,
                        help="ImageNet only; default dev. CIFAR-10 always uses balanced test data.")
    parser.add_argument("--num-classes", type=int, default=None,
                        help="Select complete classes with a fixed seed; default all classes")
    parser.add_argument("--selection-seed", type=int, default=DEFAULT_SELECTION_SEED)
    parser.add_argument("--seed", type=int, default=DEFAULT_RUN_SEED, help="Run RNG seed (separate from data selection)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--smoke-samples", type=int, default=None, help="Number of images for --smoke only (default 10)")
    parser.add_argument("--model", type=str, default=None, help="Model for --smoke only")
    parser.add_argument("--with-robust", action="store_true", help="Also smoke-test the standard robust model")
    parser.add_argument("--eps", type=float, default=None, help="Budget for --smoke only (default 4/255)")
    parser.add_argument("--epsilons", type=float, nargs="+", default=None, help="Strictly increasing budgets for --full")
    parser.add_argument("--whitebox", action="store_true", help="Also run per-model white-box reference attacks")
    parser.add_argument("--transfer-loss", choices=["ce", "margin"], default=None)
    parser.add_argument("--mi-momentum", type=float, default=None)
    parser.add_argument("--di-prob", type=float, default=None)
    parser.add_argument("--ti-kernel", type=int, default=None)
    parser.add_argument("--surrogate-ensemble", action="store_true")
    parser.add_argument("--export-dir", type=Path, default=None,
                        help="Export the completed run into a NEW directory; existing paths are refused")
    parser.add_argument("--n", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--submission", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.n is not None or args.submission:
        parser.error("--n/--submission were retired. Use --split legacy-submission, --num-classes, or --smoke-samples; --num-classes counts CLASSES, not images.")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    for key in ("seed", "selection_seed"):
        if not 0 <= getattr(args, key) < 2 ** 32:
            parser.error(f"--{key.replace('_', '-')} must be in [0, 2**32)")
    if args.num_classes is not None and not 1 <= args.num_classes <= (1000 if args.dataset == "imagenet" else 10):
        parser.error("--num-classes exceeds the dataset's class count or is not positive")
    if args.dataset == "cifar10" and args.split is not None:
        parser.error("--split is ImageNet-only")
    if args.epsilons is not None:
        values = args.epsilons
        if len(values) < 2 or any(not math.isfinite(x) or not 0 <= x <= 1 for x in values) or any(a >= b for a, b in zip(values, values[1:])):
            parser.error("--epsilons requires at least two strictly increasing finite values in [0,1]")
    if args.mi_momentum is not None and (not math.isfinite(args.mi_momentum) or args.mi_momentum < 0):
        parser.error("--mi-momentum must be finite and nonnegative")
    if args.di_prob is not None and (not math.isfinite(args.di_prob) or not 0 <= args.di_prob <= 1):
        parser.error("--di-prob must be in [0,1]")
    if args.ti_kernel is not None and (args.ti_kernel < 0 or (args.ti_kernel > 1 and args.ti_kernel % 2 == 0)):
        parser.error("--ti-kernel must be 0, 1, or a positive odd integer")
    smoke_only = args.smoke_samples is not None or args.model is not None or args.with_robust or args.eps is not None
    full_only = (args.split is not None or args.num_classes is not None or args.epsilons is not None
                 or args.whitebox or args.transfer_loss is not None or args.mi_momentum is not None
                 or args.di_prob is not None or args.ti_kernel is not None or args.surrogate_ensemble
                 or args.export_dir is not None)
    if not args.smoke and smoke_only:
        parser.error("--smoke-samples/--model/--with-robust/--eps require --smoke")
    if not args.full and full_only:
        parser.error("Split, class-selection, transfer and export options require --full")
    if args.smoke:
        if args.dataset != "imagenet":
            parser.error("--smoke is an ImageNet diagnostic; use --full for CIFAR-10")
        args.smoke_samples = 10 if args.smoke_samples is None else args.smoke_samples
        args.eps = 4 / 255 if args.eps is None else args.eps
        if args.smoke_samples <= 0 or not math.isfinite(args.eps) or not 0 <= args.eps <= 1:
            parser.error("Smoke samples must be positive and epsilon must be finite in [0,1]")
        cmd_smoke(args)
    elif args.full:
        cmd_full(args)
    else:
        if args.dataset != "imagenet":
            parser.error("--list-models currently lists ImageNet models only")
        cmd_list_models()


if __name__ == "__main__":
    main()
