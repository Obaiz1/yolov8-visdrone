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
bus, motor. Objects are tiny, crowded and often occluded. I used {{n_train}} training images (seeded subset of {{n_train_official}}),
all {{n_val}} validation images and all {{n_test}} test-dev images. About {{test_small_frac}} of the test objects are smaller than
32 × 32 pixels.

**Why are small objects hard?**
They cover very few pixels. Most test images are {{test_top_size}} pixels ({{test_top_size_n}} of {{n_test}}); YOLO shrinks them to
640 pixels on the long side (factor {{resize_factor}}), so a 20-pixel person becomes about {{px20}} pixels — roughly one cell on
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
Image size 640, {{epochs_req}} epochs ({{epochs_done}} completed), batch 8 (effective batch {{eff_batch}} through gradient accumulation),
AdamW optimizer, learning rate 0.001 with warm-up and linear decay, patience 5, seed 42, CPU. Training took about
{{train_minutes}} minutes. best.pt = epoch {{best_epoch}}, chosen by validation mAP@0.5:0.95.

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
*My curves:* {{loss_paragraph}}

**Inference time vs FPS?** Inference time = milliseconds for one image through the network (model forward only,
batch 1). FPS = 1000 / inference ms. End-to-end time adds pre-processing and NMS. Webcam FPS in the demo is lower again
because it also includes camera capture and drawing.

## 4. My actual results (test-dev, 6 shared classes)

| Metric | Baseline | Fine-tuned |
|---|---:|---:|
| Precision | {{b_p}} | {{f_p}} |
| Recall | {{b_r}} | {{f_r}} |
| mAP@0.5 | {{b_map50}} | {{f_map50}} |
| mAP@0.5:0.95 | {{b_map5095}} | {{f_map5095}} |
| AP_small (< 32×32 px) | {{b_aps}} | {{f_aps}} |
| Small-object recall | {{b_rs}} | {{f_rs}} |
| False positives | {{b_fp}} | {{f_fp}} |
| False negatives | {{b_fn}} | {{f_fn}} |
| Crowded scenes mAP@0.5 | {{b_c_map50}} | {{f_c_map50}} |
| Inference time (ms) / FPS | {{b_ms}} / {{b_fps}} | {{f_ms}} / {{f_fps}} |

* **Small objects:** AP_small {{b_aps}} → {{f_aps}}; small-object recall {{b_rs}} → {{f_rs}} ({{f_smallhit}} of {{f_smallgt}} small objects found).
* **Precision vs recall:** precision {{b_p}} → {{f_p}}, recall {{b_r}} → {{f_r}}.
* **False positives:** {{b_fp}} → {{f_fp}} (change {{d_fp}}); true positives {{b_tp}} → {{f_tp}}.
* **Crowded scenes** (≥ {{crowd_thr}} objects, {{n_crowded}} images): mAP@0.5 {{b_c_map50}} → {{f_c_map50}}, recall {{b_c_r}} → {{f_c_r}}.
* **Recall by object size** (small / medium / large): baseline {{b_rec_small}} / {{b_rec_medium}} / {{b_rec_large}}, fine-tuned {{f_rec_small}} / {{f_rec_medium}} / {{f_rec_large}}.
* **What the fine-tuned model's false positives are** (`src/analyze_errors.py`): {{f_fp_background}} background (no annotated object nearby),
  {{f_fp_localisation}} poorly placed boxes on the right object, {{f_fp_wrongclass}} on an object of another class, {{f_fp_duplicate}} duplicates.
* **Moving the threshold:** at confidence ≥ 0.5 instead of 0.25 the fine-tuned model would have precision {{f_p05}} and recall {{f_r05}}
  (baseline: {{b_p05}} / {{b_r05}}) — a higher threshold buys precision with recall.
* **Speed:** both are YOLOv8n with the same backbone; only the last layer differs (80 vs 10 classes). Measured on this CPU:
  {{b_ms}} ms vs {{f_ms}} ms per image ({{b_fps}} vs {{f_fps}} FPS).

**What does the demo show?** {{demo_text}}

## 5. Limitations (say these honestly)
* Only {{n_train}} training images and {{epochs_done}} epochs on a CPU — a GPU run on all {{n_train_official}} images and more epochs would likely do better.
* 640-pixel input shrinks tiny objects; higher resolution or tiling (SAHI) would help small objects but costs time.
* The comparison uses only 6 shared classes; van/tricycle/awning-tricycle are ignored for fairness.
* One training run with one seed — no error bars.
* {{train_val_shared_seq}} video-sequence prefixes appear in both official train and val, so validation scores may be a little optimistic (test is not affected).
* Our ignore rule follows COCOeval's crowd rule; the official VisDrone toolkit treats ignored regions slightly differently, so numbers are not directly comparable to the VisDrone leaderboard.

## 6. How to reproduce
`pip install -r requirements.txt` → `python src/prepare_dataset.py --download` → `python src/evaluate.py --model baseline` →
`python src/train.py` → `python src/evaluate.py --model fine_tuned` → `python src/benchmark_speed.py` →
`python src/evaluate.py --compare` → `python src/analyze_errors.py` → `python src/visualize.py --all` →
`python src/demo.py --source 0 --duration 18` → `python src/build_report.py`.
Seed 42 everywhere; manifests in `outputs/manifests/` fix exactly which images were used.
