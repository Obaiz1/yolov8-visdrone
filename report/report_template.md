# Small Object Detection Using YOLOv8 — Baseline vs Fine-Tuned Model

<div class="meta"><b>AI 375 Computer Vision — Assignment 02</b> · <b>Obaiz Mehmood</b> (F2023376067) · University of Management and Technology (UMT) · {{date}}<br>
GitHub repository: {{repo_link}}</div>

## 1. Introduction and objective

In drone images the camera looks down from tens of metres, so pedestrians, bicycles and cars are **tiny** (often smaller than 32 × 32 pixels),
**crowded** (parking lots, junctions) and **partly occluded** by trees, buildings or other objects. Small objects are hard for a detector for
three reasons: (1) YOLOv8 shrinks the image so its long side is 640 pixels, so a 20-pixel person becomes about {{px20}} pixels (most test images are {{test_top_size}}) and covers only one or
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
| Train | {{n_train_official}} | **{{n_train}}** (seeded subset) | {{train_objects}} | {{train_obj_per_img}} | {{train_small_frac}} |
| Validation | {{n_val}} | **{{n_val}}** (all) | {{val_objects}} | — | — |
| Test-dev (held out) | {{n_test}} | **{{n_test}}** (all) | {{test_objects}} | {{test_obj_per_img}} (max {{test_max_obj}}) | {{test_small_frac}} |

**Subset policy.** Training ran on a laptop CPU without a CUDA GPU, so a random subset of {{n_train}} training images was fixed with seed 42
*before* any experiment (manifest files in `outputs/manifests/`). Validation and test-dev were used completely.
**Conversion to YOLO format.** Only boxes of categories 1–10 with score 1 are training targets. Each box is clipped to the image and
converted to normalised centre format `(x + w/2)/W, (y + h/2)/H, w/W, h/H` with class id = category − 1; boxes thinner than 1 pixel are
dropped. Ignored regions, *others* and score-0 boxes are not used as targets (YOLO training has no "ignore" label). Truncation and
occlusion flags are kept in the statistics. Original annotation files are never modified and the conversion is idempotent.
**Leakage prevention.** Only the official splits are used. No file name or identical image content is shared between them (CRC32 and size of
every image; MD5 of every selected image). The test set was never used for training, checkpoint selection or threshold choice; the
operating point, small-object and crowded-scene definitions and the sample images were all fixed from annotations before any model was
run. Note: {{train_val_shared_seq}} video-sequence prefixes appear in both the official train and val splits (a property of the official split), so
validation scores may be slightly optimistic; test-dev shares no sequence with either.

## 3. Methodology

**Models.** Both models use the same YOLOv8n architecture at 640 pixels (3.16 M parameters with COCO's 80-class output layer, 3.01 M with the 10-class one). The **baseline** is the official
COCO-pretrained `yolov8n.pt` (SHA-256 `{{pre_sha}}…`), never trained on VisDrone. The **fine-tuned** model is a separate, fresh copy of the
same file; Ultralytics keeps all pretrained layers and replaces the 80-class output layer with a 10-class one, then trains every layer on the
{{n_train}} training images. The validation split is used only to monitor training and to pick `best.pt`.

| Training setting | Value | Training setting | Value |
|---|---|---|---|
| Epochs (requested / completed) | {{epochs_req}} / {{epochs_done}} | Image size | 640 × 640 (letterbox) |
| Batch size | 8 (gradient accumulation {{accum}} → effective {{eff_batch}}) | Optimizer | AdamW, momentum 0.937 |
| Learning rate | lr0 = 0.001, warm-up {{warmup}} epochs, linear decay to lr0 × {{lrf}} | Weight decay | {{wd}} |
| Early stopping | patience 5 | Seed | 42, deterministic = True |
| Augmentation | Ultralytics defaults: HSV, translate 0.1, scale 0.5, horizontal flip 0.5 | Mosaic | {{mosaic_text}} |
| Hardware | {{cpu}}, CPU only, {{train_minutes}} min | Checkpoint rule | highest validation mAP@0.5:0.95 → epoch {{best_epoch}} |

**Evaluation taxonomy.** COCO has 80 classes and VisDrone 10, and their class numbers mean different things (COCO id 2 = car, VisDrone id 2 =
bicycle), so `model.val()` of the COCO model on VisDrone labels would be meaningless. Both models are therefore scored by **class name** on six
shared classes: person ← COCO *person* / VisDrone *pedestrian* + *people*; bicycle ← *bicycle* / *bicycle*; car ← *car* / *car*;
truck ← *truck* / *truck*; bus ← *bus* / *bus*; motorcycle ← *motorcycle* / *motor*. Vans, tricycles and awning-tricycles have no COCO class and
are not silently merged into other classes. Instead, these boxes, *others*, ignored regions and score-0 boxes ({{test_ignore_boxes}} boxes in
test-dev) become **ignore areas** for both models (the COCO *crowd* rule): a detection with at least half of its area inside one is neither
a true nor a false positive. Each model's inference is restricted to its classes that map to the shared set, so the baseline is not penalised
for COCO-only classes such as "traffic light"; this removes those boxes from its precision count. After mapping, a class-aware NMS (IoU 0.7) in
the shared label space removes double boxes such as a *pedestrian* and a *people* box on the same person ({{f_merged}} boxes removed for
the fine-tuned model, {{b_merged}} for the baseline). {{test_eval_objects}} test objects are evaluated.

**Protocol (identical for both models).** Same {{n_test}} test-dev images, image size 640, batch 1, CPU FP32, NMS IoU 0.7, at most 500
detections per image. **mAP@0.5** and **mAP@0.5:0.95** are computed with pycocotools COCOeval [3] (IoU 0.50:0.05:0.95, 101-point
interpolation, 500 detections per image, confidence ≥ 0.001, mean over the six classes). **Precision and Recall** use a fixed operating point
(confidence ≥ 0.25, IoU ≥ 0.5, greedy matching by confidence, all classes pooled); this unit-tested matcher reproduces COCOeval's own matches
exactly for both models. **Small objects** are ground-truth boxes smaller than 32 × 32 = 1024 pixels in the original image.
**Crowded scenes** are the top quartile of test images by annotated object count (≥ {{crowd_thr}} objects, {{n_crowded}} images).
**Speed** is measured on the same CPU with {{speed_imgs}} fixed test images already decoded in memory, batch 1, after warm-up, in {{speed_rounds}} alternating
rounds; *inference time* is the model forward pass only and **FPS = 1000 / mean inference time** (end-to-end time incl. NMS is reported separately).

*Definitions.* **IoU** = overlap area ÷ union area of a predicted and a true box. **Precision** = TP / (TP + FP): share of drawn boxes that are
correct. **Recall** = TP / (TP + FN): share of real objects that are found. **AP** = area under the precision–recall curve of one class;
**mAP** = mean AP over classes (mAP@0.5:0.95 also averages over IoU thresholds 0.50–0.95, so it rewards tight boxes). **FPS** = images
processed per second. **Fine-tuning** = continuing the training of a pretrained network on a new dataset so it adapts to the new domain.

## 4. Experimental results

| Metric (test-dev, 6 shared classes) | Baseline (COCO YOLOv8n) | Fine-tuned (VisDrone YOLOv8n) | Change |
|---|---:|---:|---:|
| **Precision** (conf ≥ 0.25, IoU ≥ 0.5) | {{b_p}} | {{f_p}} | {{d_p}} |
| **Recall** (conf ≥ 0.25, IoU ≥ 0.5) | {{b_r}} | {{f_r}} | {{d_r}} |
| **mAP@0.5** | {{b_map50}} | {{f_map50}} | {{d_map50}} ({{x_map50}}) |
| **mAP@0.5:0.95** | {{b_map5095}} | {{f_map5095}} | {{d_map5095}} ({{x_map5095}}) |
| **Inference time** (ms/image, CPU) | {{b_ms}} | {{f_ms}} | — |
| **FPS** (1000 / inference time) | {{b_fps}} | {{f_fps}} | — |
| AP_small (objects < 32×32 px) | {{b_aps}} | {{f_aps}} | {{d_aps}} ({{x_aps}}) |
| Small-object recall (conf ≥ 0.25) | {{b_rs}} | {{f_rs}} | {{d_rs}} |
| True / false positives | {{b_tp}} / {{b_fp}} | {{f_tp}} / {{f_fp}} | {{d_tp}} / {{d_fp}} |
| False negatives (missed) | {{b_fn}} | {{f_fn}} | {{d_fn}} |
| Crowded scenes: mAP@0.5 / recall | {{b_c_map50}} / {{b_c_r}} | {{f_c_map50}} / {{f_c_r}} | {{x_c_map50}} mAP@0.5 |
| Other scenes: mAP@0.5 / recall | {{b_o_map50}} / {{b_o_r}} | {{f_o_map50}} / {{f_o_r}} | {{x_o_map50}} mAP@0.5 |

<figure><img src="../outputs/figures/performance_comparison.png" style="width:100%"><figcaption>Figure 1. Baseline vs fine-tuned YOLOv8n on the same {{n_test}} test-dev images (values from <code>outputs/metrics/*.json</code>).</figcaption></figure>

| Class (test GT) | person ({{gt_person}}) | bicycle ({{gt_bicycle}}) | car ({{gt_car}}) | truck ({{gt_truck}}) | bus ({{gt_bus}}) | motorcycle ({{gt_motorcycle}}) |
|---|---:|---:|---:|---:|---:|---:|
| AP@0.5 baseline → fine-tuned | {{b_ap50_person}} → {{f_ap50_person}} | {{b_ap50_bicycle}} → {{f_ap50_bicycle}} | {{b_ap50_car}} → {{f_ap50_car}} | {{b_ap50_truck}} → {{f_ap50_truck}} | {{b_ap50_bus}} → {{f_ap50_bus}} | {{b_ap50_motorcycle}} → {{f_ap50_motorcycle}} |
| Recall baseline → fine-tuned | {{b_r_person}} → {{f_r_person}} | {{b_r_bicycle}} → {{f_r_bicycle}} | {{b_r_car}} → {{f_r_car}} | {{b_r_truck}} → {{f_r_truck}} | {{b_r_bus}} → {{f_r_bus}} | {{b_r_motorcycle}} → {{f_r_motorcycle}} |

{{results_paragraph}}

<figure><img src="../outputs/figures/training_validation_loss.png" style="width:100%"><figcaption>Figure 2. Training and validation box, classification and DFL losses and validation mAP per epoch (from <code>outputs/training/results.csv</code>).</figcaption></figure>

{{loss_paragraph}}

<figure><img src="../outputs/figures/confidence_comparison.png" style="width:88%"><figcaption>Figure 3. Confidence scores of true and false positives (confidence ≥ 0.25, shared classes, same matching rule).</figcaption></figure>

{{confidence_paragraph}}

<figure class="split"><img src="../outputs/figures/sample_comparisons_montage_part1.jpg" style="width:76%"><img src="../outputs/figures/sample_comparisons_montage_part2.jpg" style="width:76%"><figcaption>Figure 4. Ground truth, baseline and fine-tuned detections on {{n_samples}} test images chosen from annotation counts before any model was run (2 sparse, 2 medium, 2 crowded). Full-size panels with class names and confidences: <code>outputs/samples/</code>.</figcaption></figure>

{{samples_paragraph}}

## 5. Discussion

{{discussion}}

## 6. Conclusion

{{conclusion}}

**Deliverables.** Code, executed notebook and all outputs: {{repo_link}} · Demo video: {{demo_text}}

**References and licences.** [1] P. Zhu, L. Wen, D. Du et al., "Detection and Tracking Meet Drones Challenge," *IEEE TPAMI* 44(11), 2021 —
VisDrone data for academic, non-commercial use (not redistributed). [2] G. Jocher, J. Qiu, A. Chaurasia, *Ultralytics YOLO* (YOLOv8),
https://github.com/ultralytics/ultralytics, AGPL-3.0; dataset guide https://docs.ultralytics.com/datasets/detect/visdrone/. [3] T.-Y. Lin
et al., "Microsoft COCO: Common Objects in Context," ECCV 2014; pycocotools (BSD-2). PyTorch (BSD-3), OpenCV (Apache-2.0). The
repository https://github.com/baturalpoz06/aerial-object-detection-yolov8 was noted as related work only; nothing was copied from it. This
project's code is AGPL-3.0 (see `LICENSE`, `THIRD_PARTY_NOTICES.md`).
