"""Shared helpers: paths, configuration, class definitions, hashing and environment capture.

All scripts import from here so that every stage uses exactly the same settings.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "training_config.yaml"
OUTPUTS = PROJECT_ROOT / "outputs"
MANIFESTS = OUTPUTS / "manifests"
METRICS = OUTPUTS / "metrics"
PREDICTIONS = METRICS / "predictions"
FIGURES = OUTPUTS / "figures"
SAMPLES = OUTPUTS / "samples"
TRAINING_OUT = OUTPUTS / "training"
MODELS_DIR = PROJECT_ROOT / "models"  # downloaded pretrained checkpoint (git-ignored)

# ---------------------------------------------------------------------------
# VisDrone2019-DET categories (official IDs). 0 = ignored region, 11 = others.
# ---------------------------------------------------------------------------
VISDRONE_ID_TO_NAME = {
    0: "ignored-region",
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
    11: "others",
}
# The 10 foreground classes used for fine-tuning. YOLO class index = official ID - 1.
VISDRONE_TRAIN_NAMES = [VISDRONE_ID_TO_NAME[i] for i in range(1, 11)]

# ---------------------------------------------------------------------------
# Shared evaluation taxonomy (name based, never by numeric index).
# ---------------------------------------------------------------------------
SHARED_CLASSES = ["person", "bicycle", "car", "truck", "bus", "motorcycle"]
SHARED_ID = {name: i + 1 for i, name in enumerate(SHARED_CLASSES)}  # COCO-style category ids 1..6
COCO_TO_SHARED = {
    "person": "person",
    "bicycle": "bicycle",
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "motorcycle": "motorcycle",
}
VISDRONE_TO_SHARED = {
    "pedestrian": "person",
    "people": "person",
    "bicycle": "bicycle",
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "motor": "motorcycle",
}
# VisDrone classes with no COCO counterpart. Their GT boxes become ignore regions in the
# primary comparison (a detection on a van is neither rewarded nor punished, for both models).
VISDRONE_EXCLUDED = ["van", "tricycle", "awning-tricycle"]


def load_config(path: str | Path | None = None) -> dict:
    with open(path or CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_data_root(cli_value: str | None, cfg: dict) -> Path:
    """CLI flag > VISDRONE_DATA_ROOT environment variable > config value (relative to project root)."""
    value = cli_value or os.environ.get("VISDRONE_DATA_ROOT") or cfg["data"]["data_root"]
    p = Path(value).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save_json(obj, path: str | Path, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, default=_json_default)
        f.write("\n")


def load_json(path: str | Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def rel(path: str | Path) -> str:
    """Path relative to the project root (for logs/JSON, so no personal machine paths are stored)."""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(path).name if Path(path).is_absolute() else Path(path).as_posix()


def redact_paths(text: str, data_root: str | Path | None = None) -> str:
    """Replace personal absolute paths with placeholders before files are published: the dataset folder -> <DATA_ROOT>,
    the project folder -> '.', the home folder -> '~'. Only path text changes. Plain, forward-slash and JSON-escaped
    spellings are handled, case-insensitively (Windows paths)."""
    pairs = []
    if data_root:
        pairs.append((str(Path(data_root).resolve()), "<DATA_ROOT>"))
    pairs += [(str(PROJECT_ROOT), "."), (str(Path.home()), "~")]
    for src, dst in pairs:
        for variant in sorted({src, src.replace("\\", "/"), src.replace("\\", "\\\\")}, key=len, reverse=True):
            text = re.sub(re.escape(variant), lambda m: dst, text, flags=re.IGNORECASE)
    return text


CHECKPOINT_REDACTION_NOTE = ("personal absolute paths stored in the checkpoint metadata (train_args, model.args, model.pt_path) "
                             "replaced by placeholders (<DATA_ROOT>, '.', '~'); the tensors are unchanged (same tensors_sha256 "
                             "before and after)")


def tensors_sha256(ckpt_path: str | Path) -> str:
    """SHA-256 over the network tensors of an Ultralytics checkpoint (name, dtype, shape and raw bytes of every parameter
    and buffer of the model Ultralytics loads: EMA if present, else model). Unlike the file hash it ignores metadata such
    as stored paths, so equal values mean the same weights."""
    import torch

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model = ck.get("ema") or ck["model"]
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        t = t.detach().cpu().contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update((t.view(torch.int16) if t.dtype == torch.bfloat16 else t).numpy().tobytes())
    return h.hexdigest()


def redact_checkpoint(ckpt_path: str | Path, data_root: str | Path | None = None) -> bool:
    """Replace personal absolute paths that Ultralytics stores in a checkpoint (train_args, model.args, string attributes
    such as model.pt_path) with the placeholders of redact_paths(). Tensors are not touched. The file is rewritten only
    if something changed; returns True in that case."""
    import torch

    ckpt_path = Path(ckpt_path)
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    n_changed = 0

    def fix(o):
        nonlocal n_changed
        if isinstance(o, str):
            new = redact_paths(o, data_root)
            n_changed += new != o
            return new
        if isinstance(o, dict):
            return {k: fix(v) for k, v in o.items()}
        if type(o) in (list, tuple):
            return type(o)(fix(v) for v in o)
        return o  # numbers, None, tensors, other objects: unchanged

    for key in list(ck):
        if key in ("model", "ema"):
            if ck[key] is None:
                continue
            for attr, val in list(vars(ck[key]).items()):  # public str/dict attributes only, never the tensors
                if not attr.startswith("_") and isinstance(val, (str, dict)):
                    before, new = n_changed, fix(val)
                    if n_changed != before:
                        setattr(ck[key], attr, new)
        else:
            before, new = n_changed, fix(ck[key])
            if n_changed != before:
                ck[key] = new
    changed = n_changed > 0
    if changed:
        tmp_dir = ckpt_path.parent / ".redact_tmp"
        tmp_dir.mkdir(exist_ok=True)
        torch.save(ck, tmp_dir / ckpt_path.name)  # same file name, so the archive's internal folder name stays the same
        os.replace(tmp_dir / ckpt_path.name, ckpt_path)
        tmp_dir.rmdir()
    return changed


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def read_manifest(path: str | Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def environment_info() -> dict:
    """Capture versions and hardware actually used (no user names or personal paths)."""
    info = {
        "captured_at": now_iso(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "in_colab": "google.colab" in sys.modules or bool(os.environ.get("COLAB_RELEASE_TAG")),
    }
    pkgs = {}
    for name in ["torch", "torchvision", "ultralytics", "cv2", "numpy", "pandas", "matplotlib", "pycocotools", "yaml", "PIL"]:
        try:
            mod = __import__(name)
            pkgs[name] = getattr(mod, "__version__", "installed")
        except Exception as e:  # noqa: BLE001
            pkgs[name] = f"not available ({type(e).__name__})"
    info["packages"] = pkgs
    try:
        import torch

        info["torch_threads"] = torch.get_num_threads()
        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_version"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        pass
    if sys.platform == "win32":
        try:
            import subprocess

            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True, text=True, timeout=20,
            ).stdout.strip()
            if out:
                info["processor"] = out
        except Exception:  # noqa: BLE001
            pass
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["processor"] = line.split(":", 1)[1].strip()
                break
    return info
