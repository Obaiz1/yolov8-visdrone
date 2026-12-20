"""Generate YOLOv8_VisDrone_Assignment.ipynb (numbered cells that call the project scripts).

python tools/build_notebook.py   -> writes the notebook WITHOUT outputs; execute it with
python tools/run_notebook.py     -> executes it in place so the real outputs are retained.
"""
import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
# used only when running in Colab: the verified URL of the published repository (outputs/repository.json)
_REPO_JSON = ROOT / "outputs" / "repository.json"
REPO_URL = json.loads(_REPO_JSON.read_text(encoding="utf-8")).get("verified_url") if _REPO_JSON.exists() else None
REPO_DIR = REPO_URL.rstrip("/").rsplit("/", 1)[-1] if REPO_URL else ROOT.name  # folder that `git clone` creates
if REPO_URL:
    COLAB_GET_CODE = f"""    # this project's public GitHub repository
    if not Path("{REPO_DIR}").exists():
        subprocess.run(["git", "clone", "{REPO_URL}"], check=True)
    os.chdir("{REPO_DIR}")"""
else:
    COLAB_GET_CODE = """    raise RuntimeError("the repository is not published yet: upload the project folder to Colab instead")"""

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# Small Object Detection Using YOLOv8 — Baseline vs Fine-Tuned Model
**AI 375 Computer Vision — Assignment 02**
**Student:** Obaiz Mehmood (F2023376067), University of Management and Technology (UMT)

This notebook runs the whole experiment by calling the Python scripts in `src/` (so the notebook and the
scripts can never disagree). Every number and figure shown below is read from files produced by those scripts.

**Question:** does fine-tuning YOLOv8n on the VisDrone drone dataset improve the detection of small, crowded
objects compared with the original COCO-pretrained YOLOv8n?

How to run:
* **Google Colab (GPU):** Runtime → Change runtime type → GPU, then run all cells. Set `FORCE_TRAIN = True`
  to train from scratch (otherwise existing results from the repository are reused).
* **Locally:** `pip install -r requirements.txt`, then run the cells. Heavy steps are skipped when their
  verified output files already exist, so re-running the notebook does not retrain the model.
""")

md("""
## 1. Setup
Detect where we are running (Colab or local), get the project code, and install the libraries.
""")
code(f"""
import os, sys, subprocess, json, shutil
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
{COLAB_GET_CODE}
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.250", "pycocotools", "imageio-ffmpeg",
                    "pypdf", "Markdown", "python-docx"], check=True)
else:
    # running from the project folder (or its tools/ subfolder)
    while not Path("src/common.py").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")
PROJECT = Path.cwd()
sys.path.insert(0, str(PROJECT / "src"))
print("project folder:", PROJECT.name, "| Colab:", IN_COLAB)
""")
code("""
# Record the software and hardware actually used (saved to outputs/environment.json)
from common import environment_info, save_json
env = environment_info()
save_json(env, "outputs/environment.json")
print(json.dumps({k: env[k] for k in ["python", "platform", "processor", "cuda_available", "gpu", "torch_threads"]}, indent=1))
print(json.dumps(env["packages"], indent=1))
""")

md("""
## 2. Configuration
All settings live in `config/training_config.yaml` (seed 42, image size 640, 10 epochs, batch 8, AdamW, lr0 = 0.001,
patience 5). `DATA_ROOT` is where the dataset is downloaded — outside the repository. On a GPU set `DEVICE = "0"`.
""")
code("""
import yaml, torch
cfg = yaml.safe_load(open("config/training_config.yaml", encoding="utf-8"))
DATA_ROOT = os.environ.get("VISDRONE_DATA_ROOT", "/content/datasets/VisDrone" if IN_COLAB else "datasets/VisDrone")
os.environ["VISDRONE_DATA_ROOT"] = DATA_ROOT
DEVICE = "0" if torch.cuda.is_available() else "cpu"
FORCE_PREPARE = False   # True: rebuild the YOLO dataset folders
FORCE_TRAIN = False     # True: train again even if outputs/training/weights/best.pt exists
FORCE_EVAL = False      # True: re-run both evaluations
print("device:", DEVICE)
print(yaml.safe_dump({k: cfg[k] for k in ["seed", "train"]}, sort_keys=False))
print(yaml.safe_dump({"evaluation": cfg["evaluation"]}, sort_keys=False))

def run(args):
    # run a project script and show its output
    print("$ python " + " ".join(args))
    p = subprocess.run([sys.executable] + args, capture_output=True, text=True)
    out = (p.stdout + p.stderr).strip().splitlines()
    print("\\n".join(out[-40:]))
    if p.returncode != 0:
        raise RuntimeError(f"command failed with exit code {p.returncode}")
""")

md("""
## 3. Dataset preparation
`src/prepare_dataset.py` downloads the official VisDrone2019-DET archives (train / val / test-dev), checks that every
selected image decodes and has an annotation file, checks that the official splits do not overlap, picks the seeded
subsets (1,000 training images, all 548 validation images, all 1,610 test-dev images) and converts the boxes to YOLO
format. Ignored regions (category 0), *others* (11) and score-0 boxes are **not** used as training targets.
If the dataset is already prepared, the cell only re-verifies the manifests (`--verify-only`).
""")
code("""
data_yaml = Path(DATA_ROOT) / "yolo" / "data.yaml"
if FORCE_PREPARE or not data_yaml.exists():
    run(["src/prepare_dataset.py", "--download"])
else:
    run(["src/prepare_dataset.py", "--verify-only"])
""")
code("""
import pandas as pd
stats = json.load(open("outputs/dataset_stats.json", encoding="utf-8"))
print("Images used per split:", {k: v["images"] for k, v in stats["selected"].items()})
print("Official split overlap check:", stats["official_split_overlap"])
pd.DataFrame({s: stats["selected"][s]["valid_objects_by_class"] for s in stats["selected"]})
""")

md("""
## 4. Unit tests
Hand-made examples check the evaluator (perfect / missing / duplicate / wrong-class detections, ignored regions,
pedestrian+people → person merge, agreement with COCOeval) and the annotation conversion.
""")
code("""
run(["-m", "pytest", "-q", "tests"])
""")

md("""
## 5. Baseline: original COCO-pretrained YOLOv8n (no VisDrone training)
COCO has 80 classes and VisDrone has 10, so both models are scored on 6 **shared** classes
(person, bicycle, car, truck, bus, motorcycle) using names, never class numbers. VisDrone *pedestrian* and *people* both
count as *person*; *van*, *tricycle*, *awning-tricycle*, *others* and ignored regions become "ignore" areas for both models.
""")
code("""
if FORCE_EVAL or not Path("outputs/metrics/baseline.json").exists():
    run(["src/evaluate.py", "--model", "baseline"])
b = json.load(open("outputs/metrics/baseline.json", encoding="utf-8"))
print("weights sha256:", b["weights"]["sha256"])
print("class mapping:", b["class_mapping_used"])
pd.Series(b["metrics"]).to_frame("baseline")
""")

md("""
## 6. Fine-tuning a separate YOLOv8n on VisDrone
A **new** model instance is created from the same `yolov8n.pt` file and trained on the training subset only.
The validation split is used to monitor training and to choose `best.pt` (highest validation mAP@0.5:0.95).
The test set is never used here.
""")
code("""
best = Path("outputs/training/weights/best.pt")
if FORCE_TRAIN or not best.exists():
    run(["src/train.py", "--device", DEVICE])
else:
    print("best.pt already exists -> training skipped (set FORCE_TRAIN = True to retrain)")
summary = json.load(open("outputs/training/training_summary.json", encoding="utf-8"))
print(json.dumps({k: summary[k] for k in ["epochs_completed", "best_epoch", "effective_batch_size", "best_checkpoint_criterion"]}, indent=1))
print(json.dumps(summary["final_settings"], indent=1))
pd.read_csv("outputs/training/results.csv").round(4)
""")

md("""
## 7. Fine-tuned model evaluation (identical protocol)
""")
code("""
if FORCE_EVAL or not Path("outputs/metrics/fine_tuned.json").exists():
    run(["src/evaluate.py", "--model", "fine_tuned"])
f = json.load(open("outputs/metrics/fine_tuned.json", encoding="utf-8"))
assert f["test_set"]["manifest_sha256"] == b["test_set"]["manifest_sha256"], "different test sets!"
pd.DataFrame({"baseline": b["metrics"], "fine_tuned": f["metrics"]})
""")

md("""
## 8. Inference speed (same CPU/GPU, batch 1, 640 px, images preloaded in memory)
""")
code("""
if FORCE_EVAL or not Path("outputs/metrics/speed_benchmark.json").exists():
    run(["src/benchmark_speed.py"])
sp = json.load(open("outputs/metrics/speed_benchmark.json", encoding="utf-8"))
pd.DataFrame({k: {m: v[m] for m in ["inference_mean_ms", "fps_inference", "end_to_end_mean_ms", "fps_end_to_end"]}
              for k, v in sp["models"].items()}).round(2)
""")

md("""
## 9. Comparison table and graphs
""")
code("""
run(["src/evaluate.py", "--compare"])
run(["src/analyze_errors.py"])
run(["src/visualize.py", "--figures"])
pd.read_csv("outputs/metrics/performance_comparison.csv")
""")
md("""
**Error analysis** (same matches as the metrics, confidence ≥ 0.25): what kind of false positives each model makes and
how recall depends on object size (small < 32×32 px, medium < 96×96 px, large).
""")
code("""
ea = json.load(open("outputs/metrics/error_analysis.json", encoding="utf-8"))["models"]
pd.DataFrame({m: {**{f"FP: {k}": v for k, v in r["fp_groups"].items()},
                  **{f"recall {k}": round(v, 4) for k, v in r["recall_by_size"].items()}} for m, r in ea.items()})
""")
code("""
from IPython.display import Image, display
for name in ["performance_comparison", "per_class_ap", "speed_comparison", "confidence_comparison", "training_validation_loss"]:
    p = Path(f"outputs/figures/{name}.png")
    if p.exists():
        print(name); display(Image(filename=str(p), width=950))
""")

md("""
## 10. Same-image comparisons: ground truth | baseline | fine-tuned
The six test images were chosen from annotation counts only (2 sparse, 2 medium, 2 crowded), before any model was run.
Boxes are shown at the same threshold (confidence ≥ 0.25) for both models.
""")
code("""
run(["src/visualize.py", "--samples"])
print(pd.read_csv("outputs/samples/samples_confidence_comparison.csv").to_string(index=False))
for p in sorted(Path("outputs/samples/comparisons").glob("*_comparison.jpg")):
    print(p.name); display(Image(filename=str(p), width=1000))
""")

md("""
## 11. Real-time demo (15–20 s)
The demo must run on a live camera or a real video stream, so it is executed **locally** (Colab has no webcam):

```
python src/demo.py --source 0 --duration 18                  # laptop webcam
python src/demo.py --source <video-or-stream> --duration 18 --source-label "describe the source honestly"
```
It draws boxes, class names, confidence scores and the measured FPS, and saves `outputs/demo/Demo_Video.mp4`.
""")
code("""
info = Path("outputs/demo/Demo_Video_info.json")
print(json.dumps(json.load(open(info)), indent=1) if info.exists() else "Demo video not recorded yet - see STATUS.md")
""")

md("""
## 12. Report and submission bundle
""")
code("""
run(["src/build_report.py"])
run(["src/verify_submission.py"])
if IN_COLAB:
    from google.colab import files
    for z in Path("submission").glob("*.zip"):
        files.download(str(z))
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}, "accelerator": "GPU"}
out = ROOT / "YOLOv8_VisDrone_Assignment.ipynb"
nbf.write(nb, out)
print("wrote", out.name, "with", len(cells), "cells")
