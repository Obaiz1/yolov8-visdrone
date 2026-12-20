SMALL OBJECT DETECTION USING YOLOv8 - BASELINE vs FINE-TUNED MODEL
AI 375 Computer Vision - Assignment 02
Student: Obaiz Mehmood (F2023376067), University of Management and Technology (UMT)
GitHub repository: PENDING — repository not yet published (see STATUS.md)
(Generated from the experiment output files by src/build_report.py on 2026-12-20.)

======================================================================
1. WHAT THIS PROJECT DOES
======================================================================
It compares two YOLOv8n object detectors on the same held-out VisDrone drone images:
  * Baseline   : the official COCO-pretrained yolov8n.pt, used as-is (no VisDrone training).
  * Fine-tuned : a separate, fresh copy of the same yolov8n.pt fine-tuned on VisDrone training images;
                 best.pt chosen with the validation split only.
Both are evaluated with the same code, images, image size (640), batch 1, CPU, FP32, NMS settings and metrics.

======================================================================
2. DATASET
======================================================================
Dataset      : VisDrone2019-DET (AISKYEYE team, Tianjin University) - drone images of streets, with tiny,
               crowded and occluded pedestrians, people, bicycles, cars, vans, trucks, tricycles,
               awning-tricycles, buses and motors.
Official URLs: https://github.com/VisDrone/VisDrone-Dataset
               https://docs.ultralytics.com/datasets/detect/visdrone/  (download links used)
               https://www.kaggle.com/datasets/banuprasadb/visdrone-dataset/data  (instructor's mirror)
Archives     : https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip
               https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip
               https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-test-dev.zip
Splits used (official splits, subsets chosen with seed 42 BEFORE any experiment):
  * Train : 1,000 of the 6,471 official training images (54,051 objects)  -> outputs/manifests/train.txt
  * Val   : all 548 official validation images (38,759 objects)                  -> outputs/manifests/val.txt
  * Test  : all 1,610 official test-dev images (75,102 objects), labelled     -> outputs/manifests/test.txt
Why a training subset: training ran on a laptop CPU (no CUDA GPU); 1,000 images x 10 epochs took about
91 minutes. The validation and test sets were NOT reduced.
Leakage checks: no file name or identical image content is shared between the three official splits
(CRC32 + size of every image; MD5 of every selected image). Test-dev shares no video-sequence ids with
train or val. Note: 24 sequence-id prefixes occur in both official train and val, which can make
validation scores slightly optimistic; it does not affect the test evaluation.

======================================================================
3. PREPROCESSING (src/prepare_dataset.py)
======================================================================
VisDrone annotation line: x,y,w,h,score,category,truncation,occlusion (absolute pixels, top-left origin).
  * Training labels (YOLO): only category 1-10 boxes with score 1. Class id = category - 1.
    Box -> (x+w/2)/W, (y+h/2)/H, w/W, h/H, after clipping to the image; boxes < 1 px are dropped.
  * Not used as training targets: ignored regions (category 0), "others" (11) and score-0 boxes.
  * Truncation/occlusion flags are kept in the statistics; no box is removed because of them.
  * Original annotation files are never modified; conversion is idempotent (re-running rebuilds identical files).
  * Outputs: outputs/dataset_stats.json, outputs/logs/preprocessing_log.txt, outputs/manifests/.

======================================================================
4. FAIR EVALUATION: COCO (80 classes) vs VisDrone (10 classes)
======================================================================
Class ids of the two models do not mean the same thing, so both are scored on 6 SHARED classes, mapped by NAME:
  person     <- COCO person      ; VisDrone pedestrian + people
  bicycle    <- COCO bicycle     ; VisDrone bicycle
  car        <- COCO car         ; VisDrone car
  truck      <- COCO truck       ; VisDrone truck
  bus        <- COCO bus         ; VisDrone bus
  motorcycle <- COCO motorcycle  ; VisDrone motor
VisDrone van, tricycle, awning-tricycle, "others", ignored regions and score-0 boxes have no COCO class.
They become IGNORE boxes for both models (COCO "iscrowd" rule): a detection with >= 50% of its area inside
such a box is neither a true nor a false positive. Inference is limited to each model's mapped classes
(so COCO classes like "traffic light" are not counted as errors); after mapping, a class-aware NMS
(IoU 0.7) in the shared label space removes duplicate pedestrian/people boxes on the same person.
Metrics (src/metrics.py, unit-tested in tests/test_metrics.py):
  * mAP@0.5 and mAP@0.5:0.95: pycocotools COCOeval, IoU 0.50:0.05:0.95, max 500 detections per image,
    conf >= 0.001, macro average over the 6 classes.
  * Precision, Recall, FP, FN: fixed operating point conf >= 0.25 and IoU >= 0.5, greedy matching,
    micro-averaged (the matcher reproduces COCOeval's own matches exactly: agree).
  * Small objects: GT area < 32 x 32 px in original image coordinates (AP_small, small-object recall).
  * Crowded scenes: test images in the top quartile of annotated objects (>= 57 objects, 410 images).
  * Speed: same CPU, 200 fixed test images preloaded in memory, batch 1, warm-up, 2 alternating rounds;
    inference = model forward pass only; FPS = 1000 / mean inference ms (end-to-end reported separately).
The fine-tuned model's normal 10-class Ultralytics validation on test-dev is reported separately in
outputs/metrics/fine_tuned_10class_supplemental.json and is NOT comparable with the baseline.

======================================================================
5. RESULTS (VisDrone test-dev, 1,610 images, 6 shared classes)
======================================================================
Metric                               Baseline (COCO)   Fine-tuned (VisDrone)
Precision (conf>=0.25, IoU>=0.5)     0.727             0.717
Recall    (conf>=0.25, IoU>=0.5)     0.069             0.259
mAP@0.5                              0.061             0.216
mAP@0.5:0.95                         0.033             0.121
Inference time (ms/image, CPU)       83.0              78.9
FPS (1000 / inference ms)            12.0              12.7
AP_small (mAP@0.5:0.95, <32x32 px)   0.009             0.038
Small-object recall (conf>=0.25)     0.013             0.117
False positives / false negatives    1,774 / 63,468     6,974 / 50,549
Full table: outputs/metrics/performance_comparison.csv ; per class: outputs/metrics/per_class_comparison.csv
Error analysis (types of false positives, recall by object size): outputs/metrics/error_analysis.json / .csv

======================================================================
6. TRAINING CONFIGURATION (config/training_config.yaml; resolved values in outputs/training/args.yaml)
======================================================================
Model yolov8n.pt (COCO-pretrained) | image size 640 | epochs 10 (completed 10) | batch 8
(gradient accumulation 8 -> effective batch 64, Ultralytics nbs=64) | optimizer AdamW | learning rate lr0 = 0.001,
final lr factor lrf = 0.01 (linear), warm-up 3.0 epochs | weight decay 0.0005 | patience 5 | seed 42, deterministic=True |
workers 2 | device CPU | default Ultralytics augmentation (HSV, translate 0.1, scale 0.5, horizontal flip 0.5);
mosaic augmentation off for the whole run (close_mosaic = 10 ≥ 10 epochs).
Best checkpoint: epoch 10, chosen by the highest VALIDATION mAP@0.5:0.95 (val mAP@0.5 = 0.165).
best.pt: outputs/training/weights/best.pt (6.5 MB, sha256 e61f133a57b427b2...)
The absolute paths Ultralytics stores inside the checkpoint were replaced by placeholders; the tensors are unchanged
(file sha256 before: 723e71069a062ea6..., see outputs/training/training_summary.json).

======================================================================
7. EXECUTION ENVIRONMENT
======================================================================
Windows 11, 12th Gen Intel(R) Core(TM) i5-1235U, Python 3.12.15, PyTorch 2.16.0+cpu (CPU), Ultralytics 8.4.250, 8 torch threads.
No CUDA GPU was available, so everything ran on the CPU. Full details: outputs/environment.json.
Random seed: 42 (data subsets, Ultralytics training with deterministic=True, visual sample choice).

======================================================================
8. HOW TO REPRODUCE
======================================================================
Local (Windows/Linux, Python 3.10-3.12):
  python -m venv venv
  venv\Scripts\activate            (Linux/macOS: source venv/bin/activate)
  pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements.txt
  set VISDRONE_DATA_ROOT=D:\data\VisDrone     (optional; default: datasets/VisDrone inside the project)

  python src/prepare_dataset.py --download     # 1. download, verify, subset (seed 42), convert to YOLO
       (slow connection: python src/fetch_subset_remote.py  then  python src/prepare_dataset.py)
  python -m pytest -q tests                    # 2. unit tests of the evaluator and the conversion
  python src/evaluate.py --model baseline      # 3. baseline on test-dev (downloads yolov8n.pt)
  python src/train.py                          # 4. fine-tune (add --device 0 on a GPU; --resume after an interruption)
  python src/evaluate.py --model fine_tuned    # 5. fine-tuned model on the same test-dev images
  python src/evaluate.py --model fine_tuned --supplemental-10class   # optional 10-class check (not comparable)
  python src/benchmark_speed.py                # 6. inference time / FPS of both models on the same machine
  python src/evaluate.py --compare             # 7. comparison table (CSV)
  python src/analyze_errors.py                 #    error analysis: false-positive types, recall by object size
  python src/visualize.py --all                # 8. graphs + GT/baseline/fine-tuned sample panels
  python src/demo.py --source 0 --duration 18  # 9. live webcam demo -> outputs/demo/Demo_Video.mp4
  python src/build_report.py                   # 10. report PDF/DOCX, README.txt, VIVA_PREPARATION.md
  python src/verify_submission.py              # 11. checks every deliverable, writes SUBMISSION_CHECKLIST.md + ZIP

Google Colab: open YOLOv8_VisDrone_Assignment.ipynb, choose a GPU runtime, run all cells
(set FORCE_TRAIN = True to retrain). Save outputs to Google Drive if the session may disconnect;
train.py --resume continues from runs/train/yolov8n_visdrone/weights/last.pt.

======================================================================
9. WHERE THE ARTIFACTS ARE
======================================================================
Notebook (executed, outputs kept) : YOLOv8_VisDrone_Assignment.ipynb
Code                              : src/ (prepare_dataset, train, evaluate, metrics, visualize, demo, benchmark_speed, ...)
Configuration                     : config/training_config.yaml, config/data.yaml, outputs/training/args.yaml
Evaluation results                : outputs/metrics/baseline.json, fine_tuned.json, performance_comparison.csv,
                                    per_class_comparison.csv, speed_benchmark.json, error_analysis.json,
                                    predictions/ (raw + mapped, gzip)
Graphs                            : outputs/figures/*.png (+ the CSV data behind each graph)
Sample detections                 : outputs/samples/{ground_truth,baseline,fine_tuned,comparisons}/
Training files                    : outputs/training/ (results.csv, args.yaml, training_summary.json, weights/best.pt)
Demo video                        : PENDING — the live demo must be recorded on the student's machine with `python src/demo.py --source 0 --duration 18` (see STATUS.md).
Report                            : report/Technical_Report.pdf (+ .docx), report/report_source.md
Checks                            : SUBMISSION_CHECKLIST.md, STATUS.md, outputs/submission_manifest.json (SHA-256 of every file)

Licences: project code AGPL-3.0 (LICENSE) because it builds on Ultralytics YOLO (AGPL-3.0). VisDrone data are for
academic, non-commercial use and are not redistributed. See THIRD_PARTY_NOTICES.md.
