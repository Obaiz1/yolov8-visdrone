"""Evaluate a model on the held-out VisDrone test-dev manifest with the shared protocol (see metrics.py).

Both models go through exactly this code path: same images, same original annotations, same imgsz,
batch=1, device, FP32, NMS IoU, max_det, confidence thresholds, class mapping rules and metrics.

  python src/evaluate.py --model baseline                      # original COCO-pretrained yolov8n.pt
  python src/evaluate.py --model fine_tuned                    # outputs/training/weights/best.pt
  python src/evaluate.py --model fine_tuned --supplemental-10class   # extra 10-class Ultralytics val (not comparable)
  python src/evaluate.py --compare                             # write performance_comparison.csv

--limit N evaluates only the first N test images and writes to outputs/smoke_test/ (never used as a result).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    COCO_TO_SHARED,
    MANIFESTS,
    METRICS,
    MODELS_DIR,
    OUTPUTS,
    SHARED_CLASSES,
    TRAINING_OUT,
    VISDRONE_TO_SHARED,
    environment_info,
    load_config,
    load_json,
    now_iso,
    read_manifest,
    rel,
    resolve_data_root,
    save_json,
    sha256_file,
    sha256_text,
)
from metrics import (  # noqa: E402
    build_class_map,
    build_coco_gt,
    coco_evaluate,
    coco_operating_point_counts,
    map_and_merge,
    operating_point,
    visdrone_gt_for_eval,
)

TEST_FOLDER = "VisDrone2019-DET-test-dev"
MODEL_SPECS = {
    "baseline": {"mapping": COCO_TO_SHARED, "default_weights": MODELS_DIR / "yolov8n.pt",
                 "description": "YOLOv8n, official COCO-pretrained checkpoint, no VisDrone training"},
    "fine_tuned": {"mapping": VISDRONE_TO_SHARED, "default_weights": TRAINING_OUT / "weights" / "best.pt",
                   "description": "YOLOv8n initialised from the same yolov8n.pt and fine-tuned on the VisDrone train subset; "
                                  "best.pt selected on the validation split"},
}


def get_pretrained(cfg: dict) -> Path:
    """Download the official yolov8n.pt (Ultralytics assets) into models/ once; return its path."""
    from ultralytics.utils.downloads import attempt_download_asset

    MODELS_DIR.mkdir(exist_ok=True)
    target = MODELS_DIR / cfg["model"]["pretrained"]
    if not target.exists():
        got = Path(attempt_download_asset(str(target)))
        if got.resolve() != target.resolve():
            got.replace(target)
    return target


def test_split_items(data_root: Path, manifest: list[str], min_side: int) -> list[dict]:
    raw = data_root / "raw"
    split_dir = next((p for p in [raw / TEST_FOLDER, *raw.rglob(TEST_FOLDER)] if (p / "images").is_dir()), None)
    if split_dir is None:
        raise FileNotFoundError(f"{TEST_FOLDER} not found under {raw}; run src/prepare_dataset.py first")
    items = []
    for i, name in enumerate(manifest, 1):
        img = split_dir / "images" / name
        with Image.open(img) as im:
            w, h = im.size
        g = visdrone_gt_for_eval(split_dir / "annotations" / f"{Path(name).stem}.txt", w, h, min_side)
        items.append({"image_id": i, "file_name": name, "path": img, "width": w, "height": h, **g})
    return items


def write_gz_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"))


def run_predictions(model, items: list[dict], class_map: dict, ecfg: dict) -> tuple[list, list]:
    """Inference with identical settings for both models. Returns (raw per-image predictions, speeds)."""
    raw, speeds = [], []
    t0 = time.time()
    for k, it in enumerate(items, 1):
        r = model.predict(
            source=str(it["path"]), imgsz=int(ecfg["imgsz"]), conf=float(ecfg["conf_for_ap"]), iou=float(ecfg["nms_iou"]),
            max_det=int(ecfg["max_det"]), classes=sorted(class_map), device=ecfg["device"],  # FP32 (default; 'half' deprecated)
            batch=1, augment=False, agnostic_nms=False, verbose=False,
        )[0]
        b = r.boxes
        raw.append({"image_id": it["image_id"], "file_name": it["file_name"],
                    "xyxy": np.round(b.xyxy.cpu().numpy(), 2).tolist(),
                    "conf": np.round(b.conf.cpu().numpy(), 5).tolist(),
                    "cls": b.cls.cpu().numpy().astype(int).tolist()})
        speeds.append(dict(r.speed))
        if k % 200 == 0 or k == len(items):
            print(f"  predicted {k}/{len(items)} images ({time.time() - t0:.0f}s)", flush=True)
    return raw, speeds


def summarise_speeds(speeds: list[dict]) -> dict:
    out = {}
    for key in ("preprocess", "inference", "postprocess"):
        v = np.array([s[key] for s in speeds], float)
        out[key] = {"mean_ms": float(v.mean()), "median_ms": float(np.median(v))}
    return out


def evaluate_model(which: str, weights: Path, cfg: dict, data_root: Path, limit: int | None) -> dict:
    from ultralytics import YOLO

    ecfg = cfg["evaluation"]
    manifest_path = MANIFESTS / "test.txt"
    manifest = read_manifest(manifest_path)
    manifest_sha = sha256_text("".join(m + "\n" for m in manifest))
    recorded = load_json(MANIFESTS / "manifest_hashes.json")["manifests"]["test"]["sha256"]
    if manifest_sha != recorded:
        raise RuntimeError("test manifest changed since prepare_dataset.py - refusing to evaluate")
    smoke = limit is not None
    if smoke:
        manifest = manifest[:limit]
    out_dir = OUTPUTS / "smoke_test" if smoke else METRICS
    pred_dir = out_dir / "predictions"

    print(f"[{now_iso()}] {which}: loading {rel(weights)}", flush=True)
    model = YOLO(str(weights))  # fresh instance; never trained here
    names = dict(model.names)
    class_map = build_class_map(names, MODEL_SPECS[which]["mapping"])
    print(f"  model classes: {len(names)}; mapped to shared taxonomy: "
          f"{ {names[k]: SHARED_CLASSES[v - 1] for k, v in class_map.items()} }", flush=True)
    items = test_split_items(data_root, manifest, int(cfg["data"]["min_box_side_px"]))
    gt_items = {it["image_id"]: it for it in items}
    coco_gt = build_coco_gt(items)
    gt_path = pred_dir / "test_gt_shared_coco.json.gz"
    if not gt_path.exists() or smoke:
        write_gz_json(coco_gt, gt_path)

    raw, speeds = run_predictions(model, items, class_map, ecfg)
    shared_dets, coco_dets, merged_removed = {}, [], 0
    for p in raw:
        b, s, c, removed = map_and_merge(p["xyxy"], p["conf"], p["cls"], class_map, float(ecfg["shared_nms_iou"]))
        merged_removed += removed
        shared_dets[p["image_id"]] = (b, s, c)
        coco_dets += [{"image_id": p["image_id"], "category_id": int(ci),
                       "bbox": [round(float(x1), 2), round(float(y1), 2), round(float(x2 - x1), 2), round(float(y2 - y1), 2)],
                       "score": round(float(si), 5)} for (x1, y1, x2, y2), si, ci in zip(b, s, c)]
    write_gz_json({"model": which, "class_names": names, "note": "native model classes, inference restricted to classes "
                   "that map to the shared taxonomy; xyxy in original image pixels", "images": raw},
                  pred_dir / f"{which}_raw_predictions.json.gz")
    write_gz_json(coco_dets, pred_dir / f"{which}_shared_coco_results.json.gz")

    crowded_files = set(read_manifest(MANIFESTS / "test_crowded.txt"))
    crowded_ids = [it["image_id"] for it in items if it["file_name"] in crowded_files]
    other_ids = [it["image_id"] for it in items if it["file_name"] not in crowded_files]
    max_det = int(ecfg["max_det"])

    t = time.time()
    ap_all, E = coco_evaluate(coco_gt, coco_dets, max_det=max_det, return_eval=True)
    print(f"  COCOeval (all images) done in {time.time() - t:.0f}s: mAP50={ap_all['mAP50']:.4f} mAP50-95={ap_all['mAP50_95']:.4f}", flush=True)
    cross = coco_operating_point_counts(E, float(ecfg["operating_conf"]))
    del E
    ap_crowded = coco_evaluate(coco_gt, coco_dets, img_ids=crowded_ids, max_det=max_det) if crowded_ids else None
    ap_other = coco_evaluate(coco_gt, coco_dets, img_ids=other_ids, max_det=max_det) if other_ids else None

    op_args = (float(ecfg["operating_conf"]), float(ecfg["operating_iou"]), float(ecfg["ignore_ioa"]), float(ecfg["small_area_px"]))
    op_all = operating_point(gt_items, shared_dets, *op_args)
    op_crowded = operating_point(gt_items, shared_dets, *op_args, image_ids=crowded_ids) if crowded_ids else None
    op_other = operating_point(gt_items, shared_dets, *op_args, image_ids=other_ids) if other_ids else None
    agree = (cross["TP"], cross["FP"]) == (op_all["TP"], op_all["FP"])
    print(f"  operating point: P={op_all['precision']:.4f} R={op_all['recall']:.4f} TP={op_all['TP']} FP={op_all['FP']} "
          f"FN={op_all['FN']} | COCOeval cross-check {'OK' if agree else 'MISMATCH'} ({cross})", flush=True)

    # per-image counts and confidence lists for the figures
    pred_dir.mkdir(parents=True, exist_ok=True)
    with open(pred_dir / f"{which}_per_image_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "file_name", "crowded", "GT", "TP", "FP", "FN", "ignored"])
        for it in items:
            c = op_all["per_image"][it["image_id"]]
            w.writerow([it["image_id"], it["file_name"], int(it["file_name"] in crowded_files), c["GT"], c["TP"], c["FP"], c["FN"], c["ignored"]])
    with open(pred_dir / f"{which}_operating_point_confidences.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["outcome", "confidence"])
        w.writerows([["TP", round(x, 5)] for x in op_all["tp_confidences"]] + [["FP", round(x, 5)] for x in op_all["fp_confidences"]])

    def strip(op):
        return None if op is None else {k: v for k, v in op.items() if k not in ("per_image", "tp_confidences", "fp_confidences")}

    n_gt_ignore = int(sum(len(it["ignore_boxes"]) for it in items))
    result = {
        "model": which,
        "description": MODEL_SPECS[which]["description"],
        "evaluated_at": now_iso(),
        "smoke_test": smoke,
        "weights": {"path": rel(weights), "sha256": sha256_file(weights), "num_classes": len(names)},
        "class_mapping_used": {names[k]: SHARED_CLASSES[v - 1] for k, v in class_map.items()},
        "test_set": {"manifest": rel(manifest_path), "manifest_sha256": manifest_sha, "images": len(items),
                     "official_split": TEST_FOLDER, "evaluated_gt_objects": int(sum(len(it["boxes"]) for it in items)),
                     "ignore_boxes": n_gt_ignore, "crowded_images": len(crowded_ids)},
        "protocol": {**{k: ecfg[k] for k in ("imgsz", "batch", "device", "half", "conf_for_ap", "nms_iou", "max_det",
                                             "shared_nms_iou", "operating_conf", "operating_iou", "ignore_ioa", "small_area_px")},
                     "classes_filter_at_inference": sorted(class_map),
                     "ap_evaluator": "pycocotools COCOeval (bbox), IoU 0.50:0.05:0.95, 101-pt interpolation, macro over classes with GT",
                     "precision_recall": "micro-averaged at conf>=operating_conf, IoU>=operating_iou, greedy by confidence",
                     "ignore_rule": "excluded classes, 'others', ignored regions and score-0 boxes are iscrowd ignore boxes "
                                    "for every shared class (detections inside them are not counted)"},
        "shared_nms_removed_boxes": merged_removed,
        "detections_conf_ge_ap_threshold": len(coco_dets),
        "metrics": {
            "precision": op_all["precision"], "recall": op_all["recall"], "f1": op_all["f1"],
            "mAP50": ap_all["mAP50"], "mAP50_95": ap_all["mAP50_95"], "mAP75": ap_all["mAP75"],
            "AP_small": ap_all["AP_small"], "AP50_small": ap_all["AP50_small"],
            "AP_medium": ap_all["AP_medium"], "AP_large": ap_all["AP_large"],
            "small_object_recall": op_all["small_object_recall"],
            "TP": op_all["TP"], "FP": op_all["FP"], "FN": op_all["FN"],
        },
        "coco_eval_all": ap_all,
        "operating_point_all": strip(op_all),
        "crowded_scenes": {"coco_eval": ap_crowded, "operating_point": strip(op_crowded)},
        "non_crowded_scenes": {"coco_eval": ap_other, "operating_point": strip(op_other)},
        "cross_check_vs_cocoeval_matches": {"agree": agree, "cocoeval_counts": cross},
        "speed_during_evaluation_ms": summarise_speeds(speeds),
        "speed_note": "Timings recorded during the accuracy run (conf=0.001, so post-processing is heavier). "
                      "Use outputs/metrics/speed_benchmark.json for the reported inference time / FPS.",
        "environment": environment_info(),
    }
    save_json(result, out_dir / f"{which}.json")
    print(f"  saved {rel(out_dir / f'{which}.json')}", flush=True)
    return result


def supplemental_10class(weights: Path, cfg: dict, data_root: Path) -> None:
    """Fine-tuned model on all 10 VisDrone classes with Ultralytics' validator (labels without ignore handling).
    NOT comparable with the 6-class shared-taxonomy numbers or with the baseline."""
    from ultralytics import YOLO

    ecfg = cfg["evaluation"]
    data_yaml = data_root / "yolo" / "data.yaml"
    model = YOLO(str(weights))
    res = model.val(data=str(data_yaml), split="test", imgsz=int(ecfg["imgsz"]), batch=16, conf=float(ecfg["conf_for_ap"]),
                    iou=float(ecfg["nms_iou"]), max_det=int(ecfg["max_det"]), device=ecfg["device"], plots=True,
                    project=str(OUTPUTS / "ultralytics_runs"), name="fine_tuned_10class_test", exist_ok=True, verbose=True)
    names = dict(model.names)
    per_class = {names[int(c)]: {"AP50_95": float(res.box.maps[int(c)])} for c in range(len(names))}
    out = {
        "warning": "Supplemental 10-class evaluation of the fine-tuned model only (Ultralytics validator, YOLO labels: ignored "
                   "regions/'others' simply removed, no ignore handling, batch=16 rectangular batches). NOT comparable with the "
                   "6-class shared-taxonomy comparison or with the COCO baseline.",
        "evaluated_at": now_iso(),
        "weights_sha256": sha256_file(weights),
        "test_manifest": rel(MANIFESTS / "test.txt"),
        "precision_mean": float(res.box.mp), "recall_mean": float(res.box.mr),
        "mAP50": float(res.box.map50), "mAP50_95": float(res.box.map),
        "per_class_AP50_95": per_class,
        "ultralytics_speed_ms": dict(res.speed),
    }
    save_json(out, METRICS / "fine_tuned_10class_supplemental.json")
    print(json.dumps({k: out[k] for k in ("precision_mean", "recall_mean", "mAP50", "mAP50_95")}, indent=1))


def compare() -> None:
    b, f = load_json(METRICS / "baseline.json"), load_json(METRICS / "fine_tuned.json")
    assert b["test_set"]["manifest_sha256"] == f["test_set"]["manifest_sha256"], "models were evaluated on different test sets"
    assert b["protocol"]["imgsz"] == f["protocol"]["imgsz"] and b["protocol"]["max_det"] == f["protocol"]["max_det"]
    speed = load_json(METRICS / "speed_benchmark.json") if (METRICS / "speed_benchmark.json").exists() else None
    rows = [
        ("Precision (conf>=0.25, IoU>=0.5)", "precision"), ("Recall (conf>=0.25, IoU>=0.5)", "recall"),
        ("mAP@0.5", "mAP50"), ("mAP@0.5:0.95", "mAP50_95"),
    ]
    out = [["metric", "baseline_yolov8n_coco", "fine_tuned_yolov8n_visdrone", "difference_ft_minus_base"]]
    for label, key in rows:
        bv, fv = b["metrics"][key], f["metrics"][key]
        out.append([label, f"{bv:.4f}", f"{fv:.4f}", f"{fv - bv:+.4f}"])
    if speed:
        for label, key in [("Inference time (ms/image, model forward only)", "inference_mean_ms"), ("FPS (1000 / inference ms)", "fps_inference")]:
            bv, fv = speed["models"]["baseline"][key], speed["models"]["fine_tuned"][key]
            out.append([label, f"{bv:.2f}", f"{fv:.2f}", f"{fv - bv:+.2f}"])
    else:
        out.append(["Inference time (ms/image)", "PENDING (run src/benchmark_speed.py)", "", ""])
    extra = [("AP_small (area<32^2) mAP@0.5:0.95", "AP_small"), ("AP50_small", "AP50_small"),
             ("Small-object recall (conf>=0.25)", "small_object_recall"), ("F1 (conf>=0.25)", "f1"),
             ("True positives", "TP"), ("False positives", "FP"), ("False negatives", "FN")]
    for label, key in extra:
        bv, fv = b["metrics"][key], f["metrics"][key]
        fmt = "{:.0f}" if key in ("TP", "FP", "FN") else "{:.4f}"
        out.append([label, fmt.format(bv), fmt.format(fv), ("{:+.0f}" if key in ("TP", "FP", "FN") else "{:+.4f}").format(fv - bv)])
    for scene in ("crowded_scenes", "non_crowded_scenes"):
        for label, key, src in [("mAP@0.5", "mAP50", "coco_eval"), ("Precision", "precision", "operating_point"),
                                ("Recall", "recall", "operating_point")]:
            bv, fv = b[scene][src][key], f[scene][src][key]
            out.append([f"{scene.replace('_', ' ')}: {label}", f"{bv:.4f}", f"{fv:.4f}", f"{fv - bv:+.4f}"])
    with open(METRICS / "performance_comparison.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(out)
    with open(METRICS / "per_class_comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["class", "GT_objects", "base_AP50", "ft_AP50", "base_AP50_95", "ft_AP50_95", "base_precision", "ft_precision",
                    "base_recall", "ft_recall"])
        for c in SHARED_CLASSES:
            bc, fc = b["coco_eval_all"]["per_class"][c], f["coco_eval_all"]["per_class"][c]
            bo, fo = b["operating_point_all"]["per_class"][c], f["operating_point_all"]["per_class"][c]

            def fm(x):
                return "N/A" if x is None else f"{x:.4f}"
            w.writerow([c, bo["GT"], fm(bc["AP50"]), fm(fc["AP50"]), fm(bc["AP50_95"]), fm(fc["AP50_95"]),
                        fm(bo["precision"]), fm(fo["precision"]), fm(bo["recall"]), fm(fo["recall"])])
    print("\n".join(" | ".join(r) for r in out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=list(MODEL_SPECS))
    ap.add_argument("--weights", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None, help="smoke test on the first N test images only")
    ap.add_argument("--supplemental-10class", action="store_true")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.compare:
        compare()
        return
    if not args.model:
        ap.error("--model is required")
    data_root = resolve_data_root(args.data_root, cfg)
    if args.weights:
        weights = Path(args.weights)
    elif args.model == "baseline":
        weights = get_pretrained(cfg)
    else:
        weights = MODEL_SPECS[args.model]["default_weights"]
    if not weights.exists():
        raise FileNotFoundError(f"{weights} not found (train first: python src/train.py)")
    if args.supplemental_10class:
        supplemental_10class(weights, cfg, data_root)
    else:
        evaluate_model(args.model, weights, cfg, data_root, args.limit)


if __name__ == "__main__":
    main()
