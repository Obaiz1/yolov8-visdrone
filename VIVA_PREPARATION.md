# Viva preparation — Assignment 02 (Obaiz Mehmood, F2023376067)

Short answers in simple English, with an optional Roman Urdu line (*RU*). All numbers below are copied
automatically from the experiment outputs (`outputs/metrics/*.json`) by `src/build_report.py`.

## 1. Basics

**What is YOLOv8?**
A one-stage object detector from Ultralytics. One forward pass of a CNN predicts boxes, class scores and
confidences for the whole image ("You Only Look Once"), then NMS removes duplicate boxes. It is anchor-free and
predicts at three scales (strides 8, 16, 32).
*RU: YOLOv8 aik hi dafa image dekh kar saare objects ke boxes aur class bata deta hai, is liye tez hai.*

**Why the nano model (YOLOv8n)?**
It is the smallest (3.16 M parameters with the 80-class COCO head, 3.01 M with the 10-class VisDrone head; ~6 MB file). It can be trained and run on a laptop CPU, which is all I had
(no CUDA GPU). The assignment allows yolov8n or yolov8s; both models in the comparison use the same yolov8n architecture.
*RU: Mere paas GPU nahi tha, is liye sab se chhota model liya taa ke CPU par train ho sake.*

**What does VisDrone contain?**
Drone photos of Chinese cities with 10 classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle,
bus, motor. Objects are tiny, crowded and often occluded. I used 1,000 training images (seeded subset of 6,471),
all 548 validation images and all 1,610 test-dev images. About 68% of the test objects are smaller than
32 × 32 pixels.

**Why are small objects hard?**
They cover very few pixels. Most test images are 1400 × 788 pixels (933 of 1,610); YOLO shrinks them to
640 pixels on the long side (factor 0.46), so a 20-pixel person becomes about 9 pixels — roughly one cell on
the finest (stride-8) feature map. There is little
texture, many objects overlap (crowds, parking lots) and the drone viewpoint (top-down) looks very different from the
ground-level COCO photos the baseline learned from.
*RU: Chhota object resize ke baad sirf chand pixels ka reh jata hai, aur upar se dekhne ka angle COCO se mukhtalif hai.*

## 2. Method

**Baseline vs fine-tuning?**
Baseline = the original COCO-pretrained yolov8n.pt used as-is, no VisDrone training. Fine-tuned = a *new* copy of the
same yolov8n.pt trained further on VisDrone training images (all layers updated, new 10-class output layer).
Fine-tuning re-uses what the network already knows (edges, shapes) and adapts it to the new domain and classes.

**Training settings?**
Image size 640, 10 epochs (10 completed), batch 8 (effective batch 64 through gradient accumulation),
AdamW optimizer, learning rate 0.001 with warm-up and linear decay, patience 5, seed 42, CPU. Training took about
91 minutes. best.pt = epoch 10, chosen by validation mAP@0.5:0.95.

**Train vs validation vs test?**
Train: the model learns from it. Validation: used during training only to watch progress and pick the best epoch
(best.pt). Test: touched once at the end to measure both models — never used for training, tuning or choosing anything.
*RU: Test set sirf aakhir mein ek dafa dono models ko check karne ke liye use hua.*

**Why the same resolution and the same test images for both?**
Otherwise the comparison is unfair: a higher resolution makes small objects bigger and easier, and a different test set
could be easier or harder. Only the training is different, so any difference comes from fine-tuning.

**Why did you need a class mapping?**
COCO has 80 classes and VisDrone has 10, and the class numbers mean different things (COCO id 2 = car, VisDrone id 2 =
bicycle). So I mapped by *name* to 6 shared classes: person (= pedestrian + people), bicycle, car, truck, bus,
motorcycle (= motor). A direct `model.val()` of the COCO model on VisDrone labels would compare wrong ids.
*RU: Dono datasets ke class number alag hain, is liye naam ke zariye 6 common classes banayi.*

**What happens to van, tricycle and awning-tricycle?**
COCO has no such classes. If I simply deleted them, the COCO model would be punished for calling a van a "car" (false
positive), and recall would be computed on fewer objects. So these boxes (and VisDrone "ignored regions", "others") are
*ignore areas*: a detection inside them is not counted as right or wrong — for both models in the same way.

## 3. Metrics

**Precision / Recall?** Precision = TP / (TP + FP): of the boxes the model drew, how many were correct.
Recall = TP / (TP + FN): of the real objects, how many were found. I measured both at confidence ≥ 0.25 and IoU ≥ 0.5.

**IoU?** Intersection over Union = overlap area / combined area of the predicted and true box (1 = perfect overlap).
A detection counts as correct if IoU ≥ 0.5 and the class is right.

**mAP?** For each class, AP is the area under the precision–recall curve (computed while lowering the confidence
threshold). mAP is the mean over classes. mAP@0.5 uses IoU 0.5; mAP@0.5:0.95 averages over IoU 0.50, 0.55 … 0.95, so it
also rewards tight boxes. I used the standard pycocotools COCOeval with up to 500 detections per image.

**False positive / false negative?** FP = a box where there is no matching object (or a duplicate / wrong class).
FN = a real object with no matching box.

**Loss curves?** box loss (how well the box fits), cls loss (class prediction), dfl loss (box-edge distribution). They
come from `outputs/training/results.csv`. Train and validation losses both going down means the model is learning
without obvious over-fitting; validation loss going up while training loss goes down would mean over-fitting.
*My curves:* The training losses fell steadily over the 10 epochs (box 1.979 → 1.658, classification 2.038 → 1.311, DFL 1.085 → 0.954), and the validation losses fell as well (box 1.924 → 1.701, classification 1.701 → 1.323, DFL 1.053 → 0.946). The total validation loss was (close to) its lowest at the last epoch, so there is no sign of over-fitting yet. Validation mAP@0.5:0.95 (ten VisDrone classes, not comparable with the six-class test numbers) went from 0.043 after epoch 1 to 0.091 at epoch 10 of 10 and was still rising at the end, so more epochs would very likely help.

**Inference time vs FPS?** Inference time = milliseconds for one image through the network (model forward only,
batch 1). FPS = 1000 / inference ms. End-to-end time adds pre-processing and NMS. Webcam FPS in the demo is lower again
because it also includes camera capture and drawing.

## 4. My actual results (test-dev, 6 shared classes)

| Metric | Baseline | Fine-tuned |
|---|---:|---:|
| Precision | 0.727 | 0.717 |
| Recall | 0.069 | 0.259 |
| mAP@0.5 | 0.061 | 0.216 |
| mAP@0.5:0.95 | 0.033 | 0.121 |
| AP_small (< 32×32 px) | 0.009 | 0.038 |
| Small-object recall | 0.013 | 0.117 |
| False positives | 1,774 | 6,974 |
| False negatives | 63,468 | 50,549 |
| Crowded scenes mAP@0.5 | 0.060 | 0.190 |
| Inference time (ms) / FPS | 83.0 / 12.0 | 78.9 / 12.7 |

* **Small objects:** AP_small 0.009 → 0.038; small-object recall 0.013 → 0.117 (5,566 of 47,373 small objects found).
* **Precision vs recall:** precision 0.727 → 0.717, recall 0.069 → 0.259.
* **False positives:** 1,774 → 6,974 (change +5,200); true positives 4,734 → 17,653.
* **Crowded scenes** (≥ 57 objects, 410 images): mAP@0.5 0.060 → 0.190, recall 0.064 → 0.194.
* **Recall by object size** (small / medium / large): baseline 1.3% / 18.0% / 34.5%, fine-tuned 11.7% / 56.9% / 67.5%.
* **What the fine-tuned model's false positives are** (`src/analyze_errors.py`): 26% background (no annotated object nearby),
  31% poorly placed boxes on the right object, 23% on an object of another class, 19% duplicates.
* **Moving the threshold:** at confidence ≥ 0.5 instead of 0.25 the fine-tuned model would have precision 0.932 and recall 0.145
  (baseline: 0.912 / 0.031) — a higher threshold buys precision with recall.
* **Speed:** both are YOLOv8n with the same backbone; only the last layer differs (80 vs 10 classes). Measured on this CPU:
  83.0 ms vs 78.9 ms per image (12.0 vs 12.7 FPS).

**What does the demo show?** PENDING — the live demo must be recorded on the student's machine with `python src/demo.py --source 0 --duration 18` (see STATUS.md).

## 5. Limitations (say these honestly)
* Only 1,000 training images and 10 epochs on a CPU — a GPU run on all 6,471 images and more epochs would likely do better.
* 640-pixel input shrinks tiny objects; higher resolution or tiling (SAHI) would help small objects but costs time.
* The comparison uses only 6 shared classes; van/tricycle/awning-tricycle are ignored for fairness.
* One training run with one seed — no error bars.
* 24 video-sequence prefixes appear in both official train and val, so validation scores may be a little optimistic (test is not affected).
* Our ignore rule follows COCOeval's crowd rule; the official VisDrone toolkit treats ignored regions slightly differently, so numbers are not directly comparable to the VisDrone leaderboard.

## 6. How to reproduce
`pip install -r requirements.txt` → `python src/prepare_dataset.py --download` → `python src/evaluate.py --model baseline` →
`python src/train.py` → `python src/evaluate.py --model fine_tuned` → `python src/benchmark_speed.py` →
`python src/evaluate.py --compare` → `python src/analyze_errors.py` → `python src/visualize.py --all` →
`python src/demo.py --source 0 --duration 18` → `python src/build_report.py`.
Seed 42 everywhere; manifests in `outputs/manifests/` fix exactly which images were used.
