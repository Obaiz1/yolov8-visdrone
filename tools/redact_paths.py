"""Replace personal absolute paths in saved outputs with placeholders before the project is published.

Ultralytics prints and saves absolute paths (dataset cache files, args.yaml, and the training arguments stored inside
best.pt). Only the path text is changed: the dataset folder becomes <DATA_ROOT>, the project folder '.', the home
folder '~'. Nothing else is edited; for best.pt the network tensors are checked to be bit-identical before and after
(tensors_sha256), and training_summary.json records the file hash before and after the redaction.

  python tools/redact_paths.py           # outputs/**/*.{txt,yaml,yml,json,csv,md}, the notebook and best.pt
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import (  # noqa: E402
    CHECKPOINT_REDACTION_NOTE,
    TRAINING_OUT,
    load_config,
    load_json,
    redact_checkpoint,
    redact_paths,
    resolve_data_root,
    save_json,
    sha256_file,
    tensors_sha256,
)

SUFFIXES = {".txt", ".yaml", ".yml", ".json", ".csv", ".md"}


def redact_best_pt(data_root: Path) -> bool:
    ckpt, summary_p = TRAINING_OUT / "weights" / "best.pt", TRAINING_OUT / "training_summary.json"
    if not ckpt.exists():
        return False
    before_sha, before_weights = sha256_file(ckpt), tensors_sha256(ckpt)
    if not redact_checkpoint(ckpt, data_root):
        return False
    if tensors_sha256(ckpt) != before_weights:  # never expected; the evaluated weights must stay exactly the same
        raise RuntimeError("best.pt tensors changed during path redaction - restore it from runs/train/")
    if summary_p.exists():
        summary = load_json(summary_p)
        bp = summary["best_pt"]
        bp.setdefault("sha256_before_path_redaction", before_sha)  # the file that was trained, evaluated and benchmarked
        bp.update(sha256=sha256_file(ckpt), bytes=ckpt.stat().st_size, tensors_sha256=before_weights,
                  path_redaction=CHECKPOINT_REDACTION_NOTE)
        save_json(summary, summary_p)
    print("redacted paths in outputs/training/weights/best.pt (tensors unchanged; hashes recorded in training_summary.json)")
    return True


def main() -> None:
    data_root = resolve_data_root(None, load_config())
    # the checkpoint first: it updates training_summary.json, which the text pass below then also covers
    changed = int(redact_best_pt(data_root))
    files = [p for p in (ROOT / "outputs").rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES
             and "smoke_test" not in p.parts]
    files += [ROOT / "YOLOv8_VisDrone_Assignment.ipynb"]
    for p in files:
        if not p.exists():
            continue
        old = p.read_text(encoding="utf-8-sig" if p.suffix == ".txt" else "utf-8", errors="strict")
        new = redact_paths(old, data_root)
        if new != old:
            p.write_text(new, encoding="utf-8")
            changed += 1
            print(f"redacted paths in {p.relative_to(ROOT).as_posix()}")
    print(f"{changed} file(s) changed")


if __name__ == "__main__":
    main()
