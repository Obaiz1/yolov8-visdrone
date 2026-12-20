"""Path redaction used before publishing logs and the checkpoint (no personal machine paths in the repository)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import PROJECT_ROOT, redact_checkpoint, redact_paths, tensors_sha256  # noqa: E402


def test_redact_paths_all_spellings():
    home = Path.home()
    data = home / "some-data" / "VisDrone"
    text = "\n".join([
        f"cache: {data / 'yolo' / 'labels' / 'train.cache'}",
        f"model: {PROJECT_ROOT / 'models' / 'yolov8n.pt'}",
        f"venv: {home / 'venv' / 'python.exe'}",
        "posix: " + str(PROJECT_ROOT).replace("\\", "/") + "/runs",
        json.dumps({"p": str(data / "x.jpg")}),
        str(home).upper() + "\\other",
    ])
    out = redact_paths(text, data)
    assert str(home).lower() not in out.lower()
    assert str(home).replace("\\", "/").lower() not in out.lower()
    assert "<DATA_ROOT>" in out and "models" in out and "~" in out
    assert json.loads(out.splitlines()[4])["p"].startswith("<DATA_ROOT>")


def test_redact_paths_leaves_other_text_alone():
    s = "epoch 3/10 box_loss 1.84 mAP50 0.119 file 9999938_00000_d_0000516.jpg"
    assert redact_paths(s, Path.home() / "x") == s


def test_redact_checkpoint_keeps_tensors(tmp_path):
    import torch

    torch.manual_seed(0)
    model = torch.nn.Linear(4, 3).half()  # stands in for the Ultralytics model object stored in best.pt
    data = Path.home() / "some-data" / "VisDrone"
    model.args = {"data": str(data / "yolo" / "data.yaml"), "imgsz": 640}
    model.pt_path = str(PROJECT_ROOT / "models" / "yolov8n.pt")
    ckpt = {"model": model, "ema": None, "epoch": 9, "train_args": {"project": str(PROJECT_ROOT / "runs" / "train"), "lr0": 0.001}}
    path = tmp_path / "best.pt"
    torch.save(ckpt, path)
    before = tensors_sha256(path)

    assert redact_checkpoint(path, data) is True
    assert tensors_sha256(path) == before  # same weights
    assert redact_checkpoint(path, data) is False  # idempotent
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    assert ck["model"].args == {"data": str(data / "yolo" / "data.yaml").replace(str(data), "<DATA_ROOT>"), "imgsz": 640}
    assert ck["model"].pt_path == str(PROJECT_ROOT / "models" / "yolov8n.pt").replace(str(PROJECT_ROOT), ".")
    assert ck["train_args"] == {"project": str(PROJECT_ROOT / "runs" / "train").replace(str(PROJECT_ROOT), "."), "lr0": 0.001}
    assert ck["epoch"] == 9 and ck["ema"] is None
    assert str(Path.home()).lower() not in path.read_bytes().decode("latin-1").lower()
