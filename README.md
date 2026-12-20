# Small Object Detection with YOLOv8 — Baseline vs Fine-Tuned (VisDrone)

**AI 375 Computer Vision — Assignment 02** · Obaiz Mehmood (F2023376067) · University of Management and Technology (UMT)

**Repository:** https://github.com/Obaiz1/yolov8-visdrone

Does fine-tuning YOLOv8n on drone imagery help it find **small, crowded objects**? This project compares
the original COCO-pretrained `yolov8n.pt` (baseline, no VisDrone training) with a separate copy of the same
checkpoint fine-tuned on VisDrone2019-DET, on the **same 1,610 test-dev images** with one shared evaluator.

## Results (VisDrone2019 test-dev, 6 shared classes, 640 px, CPU)

| Metric | Baseline (COCO) | Fine-tuned (VisDrone) |
|---|---:|---:|
| Precision (conf ≥ 0.25, IoU ≥ 0.5) | 0.727 | 0.717 |
| Recall (conf ≥ 0.25, IoU ≥ 0.5) | 0.069 | 0.259 |
| mAP@0.5 | 0.061 | 0.216 |
| mAP@0.5:0.95 | 0.033 | 0.121 |
| Inference time (ms / image, model forward) | 83.0 | 78.9 |
| FPS (1000 / inference ms) | 12.0 | 12.7 |
| AP_small (objects < 32×32 px) | 0.009 | 0.038 |
| Small-object recall | 0.013 | 0.117 |

![performance](outputs/figures/performance_comparison.png)

Details: [`outputs/metrics/performance_comparison.csv`](outputs/metrics/performance_comparison.csv) ·
report: [`report/Technical_Report.pdf`](report/Technical_Report.pdf) ·
notebook: [`YOLOv8_VisDrone_Assignment.ipynb`](YOLOv8_VisDrone_Assignment.ipynb) ·
full reproduction guide: [`README.txt`](README.txt)

## Fair comparison in one paragraph
COCO has 80 classes, VisDrone 10, and their class numbers mean different things. Both models are therefore scored by
**class name** on six shared classes (person ← pedestrian + people, bicycle, car, truck, bus, motorcycle ← motor).
VisDrone classes with no COCO equivalent (van, tricycle, awning-tricycle), "others", ignored regions and score-0 boxes
are treated as *ignore* areas for both models. AP uses pycocotools COCOeval (IoU 0.50:0.95, 500 detections/image);
Precision/Recall use a fixed operating point (confidence 0.25, IoU 0.5). See [`src/metrics.py`](src/metrics.py) and its tests.

## Quick start
```bash
pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -r requirements.txt
python src/prepare_dataset.py --download
python -m pytest -q tests
python src/evaluate.py --model baseline
python src/train.py                      # --device 0 on a GPU
python src/evaluate.py --model fine_tuned
python src/benchmark_speed.py && python src/evaluate.py --compare && python src/analyze_errors.py
python src/visualize.py --all && python src/build_report.py
python src/demo.py --source 0 --duration 18   # live webcam demo
```

## Repository layout
`src/` code · `tests/` unit tests · `config/` settings · `outputs/` real results (metrics, figures, samples, training log,
`best.pt`) · `report/` technical report · `SUBMISSION_CHECKLIST.md` verified deliverables · `STATUS.md` what is pending.

## Licence and credits
Code: AGPL-3.0 (builds on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), AGPL-3.0).
Data: [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) (Zhu et al., TPAMI 2021) — academic use; not redistributed here.
See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
