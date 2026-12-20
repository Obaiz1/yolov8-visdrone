"""Fine-tune a FRESH YOLOv8n instance, initialised from the official COCO-pretrained yolov8n.pt, on the
VisDrone training manifest. The validation split is used only for monitoring and for choosing best.pt.
The test split is never touched here.

  python src/train.py                 # settings from config/training_config.yaml
  python src/train.py --resume        # continue an interrupted run from runs/train/<name>/weights/last.pt
  python src/train.py --smoke         # 1-epoch pipeline check on 16 train / 16 val images (outputs/smoke_test/)
  python src/train.py --device 0      # CUDA GPU (e.g. Google Colab)
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CHECKPOINT_REDACTION_NOTE,
    OUTPUTS,
    PROJECT_ROOT,
    TRAINING_OUT,
    VISDRONE_TRAIN_NAMES,
    environment_info,
    load_config,
    now_iso,
    redact_checkpoint,
    redact_paths,
    rel,
    resolve_data_root,
    save_json,
    sha256_file,
    tensors_sha256,
)
from evaluate import get_pretrained  # noqa: E402

RUNS = PROJECT_ROOT / "runs" / "train"  # raw Ultralytics run folders (git-ignored); key files are copied to outputs/


def read_results_csv(path: Path) -> list[dict]:
    import csv

    with open(path, encoding="utf-8") as f:
        return [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(f)]


def make_smoke_yaml(data_yaml: Path) -> Path:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    lines = (root / "val.txt").read_text(encoding="utf-8").splitlines()[:16]
    (root / "smoke_val.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cfg["val"] = "smoke_val.txt"
    p = root / "smoke_data.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--name", default="yolov8n_visdrone")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO

    cfg = load_config(args.config)
    tcfg = dict(cfg["train"])
    for k in ("epochs", "batch", "device", "workers"):
        if getattr(args, k) is not None:
            tcfg[k] = getattr(args, k)
    data_root = resolve_data_root(args.data_root, cfg)
    data_yaml = data_root / "yolo" / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"{data_yaml} missing - run src/prepare_dataset.py first")

    pretrained = get_pretrained(cfg)
    pre_sha = sha256_file(pretrained)
    name = args.name + ("_smoke" if args.smoke else "")
    run_dir = RUNS / name
    t0 = time.time()
    print(f"[{now_iso()}] pretrained checkpoint {rel(pretrained)} sha256={pre_sha}", flush=True)

    if args.resume:
        last = run_dir / "weights" / "last.pt"
        if not last.exists():
            raise FileNotFoundError(f"nothing to resume: {last}")
        print(f"resuming {rel(last)}", flush=True)
        YOLO(str(last)).train(resume=True)
    else:
        if run_dir.exists() and not args.smoke:
            raise FileExistsError(f"{rel(run_dir)} exists - use --resume, or delete/rename it for a new run")
        kwargs = dict(
            data=str(data_yaml), imgsz=int(tcfg["imgsz"]), epochs=int(tcfg["epochs"]), batch=int(tcfg["batch"]),
            optimizer=tcfg["optimizer"], lr0=float(tcfg["lr0"]), seed=int(cfg["seed"]), deterministic=bool(tcfg["deterministic"]),
            workers=int(tcfg["workers"]), patience=int(tcfg["patience"]), device=tcfg["device"], pretrained=True,
            project=str(RUNS), name=name, exist_ok=args.smoke, val=True, plots=True, verbose=True,
        )
        if args.smoke:  # tiny pipeline check, never used as a result
            kwargs.update(data=str(make_smoke_yaml(data_yaml)), fraction=16, epochs=1, plots=False)
            if run_dir.exists():
                shutil.rmtree(run_dir)
        model = YOLO(str(pretrained))  # fresh instance of the original checkpoint (separate from the baseline)
        model.train(**kwargs)
    elapsed = time.time() - t0

    best, last = run_dir / "weights" / "best.pt", run_dir / "weights" / "last.pt"
    if not best.exists():
        raise FileNotFoundError(f"training finished but {rel(best)} was not written")
    check = YOLO(str(best))  # must load in a fresh instance with the 10 VisDrone classes
    names = [check.names[i] for i in range(len(check.names))]
    if names != VISDRONE_TRAIN_NAMES:
        raise RuntimeError(f"best.pt has unexpected classes: {names}")
    rows = read_results_csv(run_dir / "results.csv")
    fit_key = "metrics/mAP50-95(B)"
    best_row = max(rows, key=lambda r: float(r[fit_key]))

    dest = (OUTPUTS / "smoke_test" / "training") if args.smoke else TRAINING_OUT
    (dest / "weights").mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dest / "weights" / "best.pt")
    # Ultralytics stores this machine's absolute paths inside the checkpoint: publish it with placeholders. The
    # tensors are untouched (checked by tensors_sha256); the unredacted original stays in the git-ignored run folder.
    best_pub = dest / "weights" / "best.pt"
    orig_sha, orig_weights = sha256_file(best_pub), tensors_sha256(best_pub)
    redact_checkpoint(best_pub, data_root)
    if tensors_sha256(best_pub) != orig_weights:
        raise RuntimeError("checkpoint tensors changed during path redaction")
    for f in ["results.csv", "results.png", "confusion_matrix.png", "confusion_matrix_normalized.png",
              "BoxPR_curve.png", "BoxF1_curve.png", "labels.jpg"]:
        if (run_dir / f).exists():
            shutil.copy2(run_dir / f, dest / f)
    # args.yaml holds absolute paths of this machine: publish it with placeholders (<DATA_ROOT>, ., ~)
    (dest / "args.yaml").write_text(redact_paths((run_dir / "args.yaml").read_text(encoding="utf-8"), data_root), encoding="utf-8")
    run_args = yaml.safe_load((dest / "args.yaml").read_text(encoding="utf-8"))
    nbs, batch = int(run_args.get("nbs", 64)), int(run_args["batch"])
    summary = {
        "smoke_test": args.smoke,
        "finished_at": now_iso(),
        "wall_time_minutes_this_session": round(elapsed / 60, 1),
        "pretrained_checkpoint": {"file": cfg["model"]["pretrained"], "sha256": pre_sha,
                                  "source": "https://github.com/ultralytics/assets/releases (official Ultralytics asset)"},
        "data": {"train_manifest": "outputs/manifests/train.txt", "val_manifest": "outputs/manifests/val.txt",
                 "fraction": run_args.get("fraction")},
        "epochs_requested": int(run_args["epochs"]),
        "epochs_completed": len(rows),
        "early_stopped": len(rows) < int(run_args["epochs"]),
        "best_epoch": int(float(best_row["epoch"])),
        "best_checkpoint_criterion": "highest validation mAP50-95 (Ultralytics fitness weights [P,R,mAP50,mAP50-95] = [0,0,0,1])",
        "best_val_metrics": {k: float(best_row[k]) for k in best_row if k.startswith("metrics/")},
        "final_settings": {k: run_args.get(k) for k in [
            "model", "imgsz", "epochs", "batch", "nbs", "optimizer", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs",
            "cos_lr", "patience", "seed", "deterministic", "workers", "device", "amp", "close_mosaic", "mosaic", "mixup",
            "hsv_h", "hsv_s", "hsv_v", "translate", "scale", "fliplr", "flipud", "degrees", "box", "cls", "dfl", "cache", "rect"]},
        "effective_batch_size": batch * max(round(nbs / batch), 1),
        "gradient_accumulation_steps": max(round(nbs / batch), 1),
        "mosaic_note": "close_mosaic >= epochs means mosaic augmentation is switched off for the whole run"
                       if int(run_args.get("close_mosaic", 0)) >= int(run_args["epochs"]) else "mosaic used except final close_mosaic epochs",
        "best_pt": {"path": rel(best_pub), "sha256": sha256_file(best_pub), "bytes": best_pub.stat().st_size,
                    "loads_in_fresh_instance": True, "class_names": names,
                    "tensors_sha256": orig_weights, "sha256_before_path_redaction": orig_sha,
                    "path_redaction": CHECKPOINT_REDACTION_NOTE},
        "last_pt_sha256": sha256_file(last) if last.exists() else None,
        "environment": environment_info(),
    }
    save_json(summary, dest / "training_summary.json")
    print(f"best epoch {summary['best_epoch']} / {summary['epochs_completed']}; best.pt -> {rel(dest / 'weights' / 'best.pt')}", flush=True)


if __name__ == "__main__":
    main()
