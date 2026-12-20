# Small Object Detection Using YOLOv8 — Baseline vs Fine-Tuned Model

<div class="meta"><b>AI 375 Computer Vision — Assignment 02</b> · <b>Obaiz Mehmood</b> (F2023376067) · University of Management and Technology (UMT) · 2026-12-20<br>
GitHub repository: <a href="https://github.com/Obaiz1/yolov8-visdrone">https://github.com/Obaiz1/yolov8-visdrone</a></div>

## 1. Introduction and objective

In drone images the camera looks down from tens of metres, so pedestrians, bicycles and cars are **tiny** (often smaller than 32 × 32 pixels),
**crowded** (parking lots, junctions) and **partly occluded** by trees, buildings or other objects. Small objects are hard for a detector for
three reasons: (1) YOLOv8 shrinks the image so its long side is 640 pixels, so a 20-pixel person becomes about 9 pixels (most test images are 1400 × 788) and covers only one or
two cells of the finest (stride-8) feature map; (2) a few pixels carry little texture, so people, bicycles and motorbikes look alike; (3) the
COCO photos used to pretrain YOLOv8 are taken at ground level, while drones see objects from above. The objective of this assignment is to
measure, experimentally, whether **fine-tuning YOLOv8n on the VisDrone drone dataset improves the detection of small objects** compared with
the original COCO-pretrained YOLOv8n, using the same architecture, image size, hardware and test images for both models.

## 2. Dataset and preprocessing

**Source.** VisDrone2019-DET [1] (AISKYEYE team, Tianjin University), downloaded from the official archives linked in the Ultralytics
documentation [2]. Every box has the format `x, y, w, h, score, category, truncation, occlusion` with ten object classes (pedestrian,
people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor), plus *ignored regions* (category 0) and *others* (category 11).

| Split (official) | Official images | Images used | Annotated objects (used images) | Objects per image | Objects < 32×32 px |
|---|---:|---:|---:|---:|---:|
| Train | 6,471 | **1,000** (seeded subset) | 54,051 | 54.0 | 60% |
| Validation | 548 | **548** (all) | 38,759 | — | — |
| Test-dev (held out) | 1,610 | **1,610** (all) | 75,102 | 46.6 (max 461) | 68% |

**Subset policy.** Training ran on a laptop CPU without a CUDA GPU, so a random subset of 1,000 training images was fixed with seed 42
*before* any experiment (manifest files in `outputs/manifests/`). Validation and test-dev were used completely.
**Conversion to YOLO format.** Only boxes of categories 1–10 with score 1 are training targets. Each box is clipped to the image and
converted to normalised centre format `(x + w/2)/W, (y + h/2)/H, w/W, h/H` with class id = category − 1; boxes thinner than 1 pixel are
dropped. Ignored regions, *others* and score-0 boxes are not used as targets (YOLO training has no "ignore" label). Truncation and
occlusion flags are kept in the statistics. Original annotation files are never modified and the conversion is idempotent.
**Leakage prevention.** Only the official splits are used. No file name or identical image content is shared between them (CRC32 and size of
every image; MD5 of every selected image). The test set was never used for training, checkpoint selection or threshold choice; the
operating point, small-object and crowded-scene definitions and the sample images were all fixed from annotations before any model was
run. Note: 24 video-sequence prefixes appear in both the official train and val splits (a property of the official split), so
validation scores may be slightly optimistic; test-dev shares no sequence with either.

## 3. Methodology

**Models.** Both models use the same YOLOv8n architecture at 640 pixels (3.16 M parameters with COCO's 80-class output layer, 3.01 M with the 10-class one). The **baseline** is the official
COCO-pretrained `yolov8n.pt` (SHA-256 `f59b3d833e2ff32e…`), never trained on VisDrone. The **fine-tuned** model is a separate, fresh copy of the
same file; Ultralytics keeps all pretrained layers and replaces the 80-class output layer with a 10-class one, then trains every layer on the
1,000 training images. The validation split is used only to monitor training and to pick `best.pt`.

| Training setting | Value | Training setting | Value |
|---|---|---|---|
| Epochs (requested / completed) | 10 / 10 | Image size | 640 × 640 (letterbox) |
| Batch size | 8 (gradient accumulation 8 → effective 64) | Optimizer | AdamW, momentum 0.937 |
| Learning rate | lr0 = 0.001, warm-up 3.0 epochs, linear decay to lr0 × 0.01 | Weight decay | 0.0005 |
| Early stopping | patience 5 | Seed | 42, deterministic = True |
| Augmentation | Ultralytics defaults: HSV, translate 0.1, scale 0.5, horizontal flip 0.5 | Mosaic | off for the whole run (close_mosaic = 10 ≥ 10 epochs) |
| Hardware | 12th Gen Intel(R) Core(TM) i5-1235U, CPU only, 91 min | Checkpoint rule | highest validation mAP@0.5:0.95 → epoch 10 |

**Evaluation taxonomy.** COCO has 80 classes and VisDrone 10, and their class numbers mean different things (COCO id 2 = car, VisDrone id 2 =
bicycle), so `model.val()` of the COCO model on VisDrone labels would be meaningless. Both models are therefore scored by **class name** on six
shared classes: person ← COCO *person* / VisDrone *pedestrian* + *people*; bicycle ← *bicycle* / *bicycle*; car ← *car* / *car*;
truck ← *truck* / *truck*; bus ← *bus* / *bus*; motorcycle ← *motorcycle* / *motor*. Vans, tricycles and awning-tricycles have no COCO class and
are not silently merged into other classes. Instead, these boxes, *others*, ignored regions and score-0 boxes (9,345 boxes in
test-dev) become **ignore areas** for both models (the COCO *crowd* rule): a detection with at least half of its area inside one is neither
a true nor a false positive. Each model's inference is restricted to its classes that map to the shared set, so the baseline is not penalised
for COCO-only classes such as "traffic light"; this removes those boxes from its precision count. After mapping, a class-aware NMS (IoU 0.7) in
the shared label space removes double boxes such as a *pedestrian* and a *people* box on the same person (2,327 boxes removed for
the fine-tuned model, 391 for the baseline). 68,202 test objects are evaluated.

**Protocol (identical for both models).** Same 1,610 test-dev images, image size 640, batch 1, CPU FP32, NMS IoU 0.7, at most 500
detections per image. **mAP@0.5** and **mAP@0.5:0.95** are computed with pycocotools COCOeval [3] (IoU 0.50:0.05:0.95, 101-point
interpolation, 500 detections per image, confidence ≥ 0.001, mean over the six classes). **Precision and Recall** use a fixed operating point
(confidence ≥ 0.25, IoU ≥ 0.5, greedy matching by confidence, all classes pooled); this unit-tested matcher reproduces COCOeval's own matches
exactly for both models. **Small objects** are ground-truth boxes smaller than 32 × 32 = 1024 pixels in the original image.
**Crowded scenes** are the top quartile of test images by annotated object count (≥ 57 objects, 410 images).
**Speed** is measured on the same CPU with 200 fixed test images already decoded in memory, batch 1, after warm-up, in 2 alternating
rounds; *inference time* is the model forward pass only and **FPS = 1000 / mean inference time** (end-to-end time incl. NMS is reported separately).

*Definitions.* **IoU** = overlap area ÷ union area of a predicted and a true box. **Precision** = TP / (TP + FP): share of drawn boxes that are
correct. **Recall** = TP / (TP + FN): share of real objects that are found. **AP** = area under the precision–recall curve of one class;
**mAP** = mean AP over classes (mAP@0.5:0.95 also averages over IoU thresholds 0.50–0.95, so it rewards tight boxes). **FPS** = images
processed per second. **Fine-tuning** = continuing the training of a pretrained network on a new dataset so it adapts to the new domain.

## 4. Experimental results

| Metric (test-dev, 6 shared classes) | Baseline (COCO YOLOv8n) | Fine-tuned (VisDrone YOLOv8n) | Change |
|---|---:|---:|---:|
| **Precision** (conf ≥ 0.25, IoU ≥ 0.5) | 0.727 | 0.717 | -0.011 |
| **Recall** (conf ≥ 0.25, IoU ≥ 0.5) | 0.069 | 0.259 | +0.189 |
| **mAP@0.5** | 0.061 | 0.216 | +0.155 (3.5×) |
| **mAP@0.5:0.95** | 0.033 | 0.121 | +0.088 (3.7×) |
| **Inference time** (ms/image, CPU) | 83.0 | 78.9 | — |
| **FPS** (1000 / inference time) | 12.0 | 12.7 | — |
| AP_small (objects < 32×32 px) | 0.009 | 0.038 | +0.030 (4.4×) |
| Small-object recall (conf ≥ 0.25) | 0.013 | 0.117 | +0.104 |
| True / false positives | 4,734 / 1,774 | 17,653 / 6,974 | +12,919 / +5,200 |
| False negatives (missed) | 63,468 | 50,549 | -12,919 |
| Crowded scenes: mAP@0.5 / recall | 0.060 / 0.064 | 0.190 / 0.194 | 3.2× mAP@0.5 |
| Other scenes: mAP@0.5 / recall | 0.061 / 0.077 | 0.231 / 0.339 | 3.8× mAP@0.5 |

<figure><img src="../outputs/figures/performance_comparison.png" style="width:100%"><figcaption>Figure 1. Baseline vs fine-tuned YOLOv8n on the same 1,610 test-dev images (values from <code>outputs/metrics/*.json</code>).</figcaption></figure>

| Class (test GT) | person (27,382) | bicycle (1,302) | car (28,074) | truck (2,659) | bus (2,940) | motorcycle (5,845) |
|---|---:|---:|---:|---:|---:|---:|
| AP@0.5 baseline → fine-tuned | 0.079 → 0.122 | 0.002 → 0.012 | 0.201 → 0.569 | 0.051 → 0.131 | 0.023 → 0.355 | 0.010 → 0.104 |
| Recall baseline → fine-tuned | 0.040 → 0.079 | 0.000 → 0.001 | 0.124 → 0.496 | 0.035 → 0.099 | 0.018 → 0.296 | 0.002 → 0.077 |

**Summary.** On the same 1,610 test-dev images, mAP@0.5 rose from 0.061 to 0.216 (3.5× higher) and mAP@0.5:0.95 rose from 0.033 to 0.121 after fine-tuning. Per class, AP@0.5 is higher for all 6 classes, most for car (0.201 → 0.569). Both models find large objects far more easily than small ones: recall for small / medium / large objects is 1.3% / 18.0% / 34.5% for the baseline and 11.7% / 56.9% / 67.5% for the fine-tuned model (conf ≥ 0.25; `outputs/metrics/error_analysis.json`).

<figure><img src="../outputs/figures/training_validation_loss.png" style="width:100%"><figcaption>Figure 2. Training and validation box, classification and DFL losses and validation mAP per epoch (from <code>outputs/training/results.csv</code>).</figcaption></figure>

The training losses fell steadily over the 10 epochs (box 1.979 → 1.658, classification 2.038 → 1.311, DFL 1.085 → 0.954), and the validation losses fell as well (box 1.924 → 1.701, classification 1.701 → 1.323, DFL 1.053 → 0.946). The total validation loss was (close to) its lowest at the last epoch, so there is no sign of over-fitting yet. Validation mAP@0.5:0.95 (ten VisDrone classes, not comparable with the six-class test numbers) went from 0.043 after epoch 1 to 0.091 at epoch 10 of 10 and was still rising at the end, so more epochs would very likely help.

<figure><img src="../outputs/figures/confidence_comparison.png" style="width:88%"><figcaption>Figure 3. Confidence scores of true and false positives (confidence ≥ 0.25, shared classes, same matching rule).</figcaption></figure>

Correct boxes get higher scores than wrong ones in both models: the median confidence of true / false positives is 0.471 / 0.329 for the baseline and 0.540 / 0.320 for the fine-tuned model, but the two distributions overlap, so no threshold separates them perfectly. The fine-tuned model has 12,919 more true positives than the baseline (17,653 vs 4,734); 4,937 of them are small objects, and its correct boxes are more confident than the baseline's (median 0.540 vs 0.471).

<figure class="split"><img src="../outputs/figures/sample_comparisons_montage_part1.jpg" style="width:76%"><img src="../outputs/figures/sample_comparisons_montage_part2.jpg" style="width:76%"><figcaption>Figure 4. Ground truth, baseline and fine-tuned detections on 6 test images chosen from annotation counts before any model was run (2 sparse, 2 medium, 2 crowded). Full-size panels with class names and confidences: <code>outputs/samples/</code>.</figcaption></figure>

In the 6 sample images (2 sparse, 2 medium, 2 crowded; chosen from annotation counts before any model was run) the fine-tuned model has more correct detections than the baseline in 6 of 6 images. Over all 6 images, true positives go from 9 to 73, missed objects from 176 to 112 and false positives from 4 to 16 (`outputs/samples/samples_summary.json`). Grey areas are ignored regions and excluded classes, where a box counts neither as right nor as wrong. In the most crowded sample (64 objects, 97% of them smaller than 32 × 32 px) even the fine-tuned model finds only 3.

## 5. Discussion

**Small objects.** 47,373 of the 68,202 evaluated test objects (69%) are smaller than 32 × 32 pixels. Fine-tuning improved their detection: AP_small went from 0.009 to 0.038 (4.4× higher) and small-object recall from 0.013 to 0.117 (629 → 5,566 small objects found). The most likely reason is the change of domain: COCO photos show objects from the side and fairly large, VisDrone shows them from above and tiny, and fine-tuning teaches the network exactly this view. Small objects remain the main weakness: 83% of the objects the fine-tuned model misses are small. The most common test image size is 1400 × 788 (933 of 1,610 images); it is shrunk to 640 pixels wide (factor 0.46), so a 20-pixel person becomes about 9 pixels, roughly one cell of YOLOv8's finest (stride-8) feature grid.

**Precision vs recall.** The baseline is cautious: 73% of its boxes at confidence ≥ 0.25 are correct, but it finds only 6.9% of the objects. The fine-tuned model finds 25.9% of the objects with precision 72%; precision stayed about the same (0.727 → 0.717), so the higher recall cost almost no precision. F1, which balances the two, rose from 0.127 to 0.380. The balance can be moved with the confidence threshold: at ≥ 0.5 the fine-tuned model would have precision 0.932 and recall 0.145 instead of 0.717 and 0.259 (it would lose 7,774 correct boxes and drop 6,255 false ones; computed from the same matches). Part of the baseline's high precision comes from the protocol: its COCO-only classes are switched off and its boxes on vans and tricycles are ignored.

**False positives.** At confidence ≥ 0.25 the baseline makes 1,774 false positives and the fine-tuned model 6,974. An error analysis with the same matching rule (`src/analyze_errors.py`) shows where the fine-tuned model's mistakes come from: 26% are boxes on background with no annotated object nearby (some may be objects nobody annotated), 31% are poorly placed boxes on the right object (IoU 0.1–0.5, easy to get for a 10-pixel object), 23% lie on an object of another class (most often a truck labelled 'car', 339 boxes) and 19% are duplicates. Most duplicates (976 of 1,346) are a second 'car' box on an object that was already found: NMS with IoU 0.7 keeps two boxes that overlap by less than 70%. The baseline's most frequent confusion is a truck labelled 'car' (139 boxes): seen from above, vehicle types are hard to tell apart for a model trained on ground-level photos.

**Crowded scenes.** In the 410 most crowded test images (≥ 57 objects each) mAP@0.5 rose from 0.060 to 0.190 and recall rose from 0.064 to 0.194; in the other 1,200 images mAP@0.5 rose from 0.061 to 0.231 and recall rose from 0.077 to 0.339. Fine-tuning helped crowded scenes less than the others (3.2× vs 3.8× mAP@0.5). Crowded images are harder mainly because their objects are smaller (78% of their objects are small, against 59% in the other images) and overlap, so neighbouring objects can be merged into one box. The limit of 500 boxes per image is above the largest number of objects in any test image (461), so even the most crowded image could in principle be fully detected.

**Speed.** Both models are YOLOv8n and differ only in the last layer (80 vs 10 classes), so the forward pass costs about the same: 83.0 vs 78.9 ms per image (12.0 vs 12.7 FPS) on this CPU, or 88.0 vs 84.0 ms including pre-processing and NMS. Fine-tuning therefore improved accuracy without a speed cost. About 13 FPS on a laptop CPU is enough for a slow live demo but not for 30 FPS video, and the usual ways to find more small objects (a 1280-pixel input has four times as many pixels; a bigger model) would make it slower.

**Limitations.** (1) Fine-tuning used 1,000 of the 6,471 training images and 10 epochs on a CPU, with mosaic augmentation off, so the model is far from fully trained. (2) A 640-pixel input is small for 1400 × 788 drone images. (3) Only six shared classes are compared; vans, tricycles and awning-tricycles are ignored for both models, so the numbers are not comparable with official ten-class VisDrone results (the fine-tuned model's own ten-class test mAP@0.5 is 0.158, reported separately in `outputs/metrics/fine_tuned_10class_supplemental.json`). (4) One training run with one seed, so there are no confidence intervals. (5) 24 video sequences occur in both the official train and val splits, so validation scores may be slightly optimistic (test-dev is not affected). (6) CPU timings depend on this laptop and its background load.

## 6. Conclusion

Fine-tuning the COCO-pretrained YOLOv8n on only 1,000 VisDrone images for 10 CPU epochs clearly improved detection on the held-out test-dev set: mAP@0.5 0.061 → 0.216, mAP@0.5:0.95 0.033 → 0.121, recall 0.069 → 0.259 and small-object AP 0.009 → 0.038, while precision stayed about the same (0.727 → 0.717) and the speed stayed the same. Adapting the detector to the drone viewpoint is therefore the most important step for small objects, even with little data and compute. The absolute small-object scores are still low. The next steps would be training on the full training set on a GPU for more epochs with mosaic augmentation, a larger input (1024–1280 px) or image tiling (cutting each image into overlapping crops), and a larger model or an extra high-resolution (P2) detection head.

**Deliverables.** Code, executed notebook and all outputs: <a href="https://github.com/Obaiz1/yolov8-visdrone">https://github.com/Obaiz1/yolov8-visdrone</a> · Demo video: PENDING — the live demo must be recorded on the student's machine with `python src/demo.py --source 0 --duration 18` (see STATUS.md).

**References and licences.** [1] P. Zhu, L. Wen, D. Du et al., "Detection and Tracking Meet Drones Challenge," *IEEE TPAMI* 44(11), 2021 —
VisDrone data for academic, non-commercial use (not redistributed). [2] G. Jocher, J. Qiu, A. Chaurasia, *Ultralytics YOLO* (YOLOv8),
https://github.com/ultralytics/ultralytics, AGPL-3.0; dataset guide https://docs.ultralytics.com/datasets/detect/visdrone/. [3] T.-Y. Lin
et al., "Microsoft COCO: Common Objects in Context," ECCV 2014; pycocotools (BSD-2). PyTorch (BSD-3), OpenCV (Apache-2.0). The
repository https://github.com/baturalpoz06/aerial-object-detection-yolov8 was noted as related work only; nothing was copied from it. This
project's code is AGPL-3.0 (see `LICENSE`, `THIRD_PARTY_NOTICES.md`).
