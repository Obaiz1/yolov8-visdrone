# Third-party notices, data terms and attribution

This repository contains original coursework code written for AI 375 Computer Vision, Assignment 02
(student: Obaiz Mehmood, F2023376067). It **uses** the third-party software, models and data listed
below. Their copyrights and licences remain with their owners. Nothing here is claimed as student work
except the project code, the experiment outputs that were produced by running it, and the written documents.

## Licence of this project

The project code is released under the **GNU Affero General Public License v3.0** (`LICENSE`).
AGPL-3.0 was chosen because the project builds on Ultralytics YOLO, which is AGPL-3.0 licensed;
Ultralytics states that software and models built with its code fall under AGPL-3.0 unless an
Ultralytics Enterprise licence is held (https://www.ultralytics.com/license). The fine-tuned weights
`outputs/training/weights/best.pt` were produced with Ultralytics YOLO and are shared under the same terms.
Copyright (C) 2026 Obaiz Mehmood for the original project code.

## Software

| Component | Version used | Licence | Source |
|---|---|---|---|
| Ultralytics YOLO (YOLOv8 implementation, trainer, predictor) | 8.4.250 | AGPL-3.0 | https://github.com/ultralytics/ultralytics |
| PyTorch / torchvision | 2.16.0 / 0.29.2 (CPU) | BSD-3-Clause | https://pytorch.org |
| OpenCV (opencv-python) | 5.1.0.95 | Apache-2.0 | https://opencv.org |
| pycocotools (COCO API, COCOeval) | 2.0.11 | BSD-2-Clause | https://github.com/ppwwyyxx/cocoapi |
| NumPy, pandas, Matplotlib, Pillow, PyYAML, requests, pytest | see requirements.txt | BSD / MIT-style / HPND / PSF | PyPI |
| imageio-ffmpeg (bundled FFmpeg binary, H.264 encoding of the demo) | 0.8.2 | BSD-2-Clause (wrapper); FFmpeg LGPL/GPL | https://github.com/imageio/imageio-ffmpeg |

## Pretrained model

* `yolov8n.pt` — official COCO-pretrained YOLOv8n checkpoint published by Ultralytics
  (GitHub release assets of https://github.com/ultralytics/assets), AGPL-3.0. It is downloaded
  automatically and is **not** redistributed in this repository (`models/` is git-ignored). Its SHA-256
  is recorded in `outputs/metrics/baseline.json` and `outputs/training/training_summary.json`.
* The COCO dataset used by Ultralytics to pretrain it: annotations © COCO Consortium, CC BY 4.0;
  images from Flickr under their individual licences (https://cocodataset.org/#termsofuse).
  Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014.

## Dataset: VisDrone2019-DET

* Created by the AISKYEYE team, Lab of Machine Learning and Data Mining, Tianjin University, China.
  Official repository: https://github.com/VisDrone/VisDrone-Dataset ; documentation used for the download
  links and format: https://docs.ultralytics.com/datasets/detect/visdrone/ ; mirror named by the instructor:
  https://www.kaggle.com/datasets/banuprasadb/visdrone-dataset/data
* Cite: P. Zhu, L. Wen, D. Du, X. Bian, H. Fan, Q. Hu, H. Ling, "Detection and Tracking Meet Drones
  Challenge", IEEE TPAMI 44(11):7380–7399, 2021.
* The dataset is provided for academic / non-commercial research. **No VisDrone images, archives or
  annotation files are redistributed in this repository.** Only a handful of derived visualisations
  (test images with boxes drawn on them, in `outputs/samples/`) are included because the assignment
  requires sample detections; they keep this attribution and are for non-commercial academic use only.
  File names in `outputs/manifests/` identify which official images were used so the split can be rebuilt.

## Reference repository (conceptual only)

* https://github.com/baturalpoz06/aerial-object-detection-yolov8 was named in the assignment prompt as a
  related example (YOLOv8n on VisDrone, resolution comparison). No explicit reuse licence was found for it.
  **No code, notebooks, weights, figures, results or text were copied from it**; this project is an
  independent implementation using the official Ultralytics API. Its experiment (two input resolutions)
  is different from this assignment's pretrained-vs-fine-tuned comparison.

## Demo video source

* See `outputs/demo/Demo_Video_info.json` (if present) and `STATUS.md` for the exact source of the frames
  shown in the demo video and any attribution it requires.
