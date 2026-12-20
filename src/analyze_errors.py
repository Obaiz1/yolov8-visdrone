"""Error analysis at the fixed operating point (confidence >= 0.25, IoU >= 0.5): what kind of mistakes does each model make?

Uses only the saved evaluation files (outputs/metrics/predictions/*.json.gz), the same matcher (metrics.match_image) and the
same thresholds as evaluate.py, and first checks that it reproduces the TP / FP / FN totals in outputs/metrics/<model>.json.

Every false positive (FP) is put into exactly one group, checked in this order:
  duplicate          IoU >= 0.5 with a same-class object that a higher-scoring box already matched
  wrong_class        IoU >= 0.5 with an object of another shared class (box in the right place, wrong label)
  poor_localisation  0.1 <= IoU < 0.5 with an object of the same class (right object, box too loose/tight/shifted)
  wrong_class_poor_box  0.1 <= IoU < 0.5 with an object of another class only
  background         IoU < 0.1 with every annotated object (empty background, or an object nobody annotated)
Every missed object (FN) is grouped by its size in the original image: small (< 32x32 px), medium (< 96x96 px), large.

  python src/analyze_errors.py             # both models -> outputs/metrics/error_analysis.json and .csv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import METRICS, PREDICTIONS, SHARED_CLASSES, load_config, load_json, now_iso, save_json  # noqa: E402
from metrics import box_iou, match_image  # noqa: E402

FP_GROUPS = ["duplicate", "wrong_class", "poor_localisation", "wrong_class_poor_box", "background"]
SIZE_GROUPS = ["small", "medium", "large"]
LOC_MIN_IOU = 0.1


def _gz(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def load_gt() -> dict:
    """{image_id: {boxes xyxy, classes, ignore_boxes}} from the saved COCO-format ground truth (ignore boxes de-duplicated)."""
    gt = _gz(PREDICTIONS / "test_gt_shared_coco.json.gz")
    items = {im["id"]: {"boxes": [], "classes": [], "ignore": set()} for im in gt["images"]}
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        if a["iscrowd"]:
            items[a["image_id"]]["ignore"].add((x, y, x + w, y + h))  # one ignore box was stored once per category
        else:
            items[a["image_id"]]["boxes"].append([x, y, x + w, y + h])
            items[a["image_id"]]["classes"].append(a["category_id"])
    return {i: {"boxes": np.array(d["boxes"], float).reshape(-1, 4), "classes": np.array(d["classes"], int),
                "ignore_boxes": np.array(sorted(d["ignore"]), float).reshape(-1, 4)} for i, d in items.items()}


def load_dets(which: str) -> dict:
    out: dict[int, list] = {}
    for d in _gz(PREDICTIONS / f"{which}_shared_coco_results.json.gz"):
        x, y, w, h = d["bbox"]
        out.setdefault(d["image_id"], []).append([x, y, x + w, y + h, d["score"], d["category_id"]])
    return {k: np.array(v, float) for k, v in out.items()}


def classify_fp(det_box, det_class: int, gt_boxes, gt_classes, iou_thr: float = 0.5, loc_min: float = LOC_MIN_IOU):
    """Group of one false positive (see the module docstring). Returns (group, true class id of the confused object or None)."""
    gt_boxes = np.asarray(gt_boxes, float).reshape(-1, 4)
    gt_classes = np.asarray(gt_classes, int)
    if not len(gt_boxes):
        return "background", None
    iou = box_iou(np.asarray(det_box, float).reshape(1, 4), gt_boxes)[0]
    same = gt_classes == int(det_class)
    iou_same = iou[same].max() if same.any() else 0.0
    iou_other = iou[~same].max() if (~same).any() else 0.0
    if iou_same >= iou_thr:  # the same-class object was already matched by a higher-scoring box
        return "duplicate", None
    if iou_other >= iou_thr:
        return "wrong_class", int(gt_classes[~same][np.argmax(iou[~same])])
    if iou_same >= loc_min:
        return "poor_localisation", None
    if iou_other >= loc_min:
        return "wrong_class_poor_box", None
    return "background", None


def size_group(area: np.ndarray, small: float, medium: float = 9216.0) -> np.ndarray:
    return np.where(area < small, 0, np.where(area < medium, 1, 2))


def analyse(which: str, gt: dict, ecfg: dict) -> dict:
    conf_thr, iou_thr, ioa_thr = float(ecfg["operating_conf"]), float(ecfg["operating_iou"]), float(ecfg["ignore_ioa"])
    small = float(ecfg["small_area_px"])
    dets = load_dets(which)
    K = len(SHARED_CLASSES)
    tp = fp = 0
    fp_groups = dict.fromkeys(FP_GROUPS, 0)
    fp_by_class = np.zeros(K, int)
    group_class = {g: np.zeros(K, int) for g in FP_GROUPS}  # FP group x predicted class
    confusion = np.zeros((K, K), int)  # wrong_class FPs: [predicted class, true class]
    gt_by_size, hit_by_size = np.zeros(3, int), np.zeros(3, int)
    for i, g in gt.items():
        arr = dets.get(i, np.zeros((0, 6)))
        arr = arr[arr[:, 4] >= conf_thr]
        st, gm = match_image(g["boxes"], g["classes"], g["ignore_boxes"], arr[:, :4], arr[:, 4], arr[:, 5].astype(int), iou_thr, ioa_thr)
        tp += int((st == 1).sum())
        fp += int((st == 0).sum())
        area = (g["boxes"][:, 2] - g["boxes"][:, 0]) * (g["boxes"][:, 3] - g["boxes"][:, 1])
        sg = size_group(area, small)
        for s in range(3):
            gt_by_size[s] += int((sg == s).sum())
            hit_by_size[s] += int(((sg == s) & gm).sum())
        for d in np.flatnonzero(st == 0):
            c = int(arr[d, 5])
            fp_by_class[c - 1] += 1
            group, true_c = classify_fp(arr[d, :4], c, g["boxes"], g["classes"], iou_thr)
            fp_groups[group] += 1
            group_class[group][c - 1] += 1
            if true_c is not None:
                confusion[c - 1, true_c - 1] += 1
    n_gt = int(gt_by_size.sum())
    fn = n_gt - int(hit_by_size.sum())
    ref = load_json(METRICS / f"{which}.json")["metrics"]
    if (tp, fp, fn) != (ref["TP"], ref["FP"], ref["FN"]):
        raise AssertionError(f"{which}: error analysis TP/FP/FN {(tp, fp, fn)} != evaluation {(ref['TP'], ref['FP'], ref['FN'])}")
    miss = gt_by_size - hit_by_size
    top_conf = sorted(((int(confusion[p, t]), SHARED_CLASSES[p], SHARED_CLASSES[t]) for p in range(K) for t in range(K) if confusion[p, t]),
                      reverse=True)
    return {
        "TP": tp, "FP": fp, "FN": fn, "GT": n_gt, "reproduces_evaluation_counts": True,
        "fp_groups": fp_groups, "fp_group_fraction": {k: (v / fp if fp else None) for k, v in fp_groups.items()},
        "fp_by_predicted_class": {SHARED_CLASSES[k]: int(fp_by_class[k]) for k in range(K)},
        "fp_groups_by_predicted_class": {g: {SHARED_CLASSES[k]: int(v[k]) for k in range(K)} for g, v in group_class.items()},
        "wrong_class_pairs_predicted_vs_true": [{"predicted": p, "true": t, "count": n} for n, p, t in top_conf],
        "gt_by_size": dict(zip(SIZE_GROUPS, gt_by_size.tolist())),
        "found_by_size": dict(zip(SIZE_GROUPS, hit_by_size.tolist())),
        "missed_by_size": dict(zip(SIZE_GROUPS, miss.tolist())),
        "recall_by_size": {s: (float(h / n) if n else None) for s, h, n in zip(SIZE_GROUPS, hit_by_size, gt_by_size)},
        "missed_fraction_by_size": {s: (float(m / fn) if fn else None) for s, m in zip(SIZE_GROUPS, miss)},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["baseline", "fine_tuned"], choices=["baseline", "fine_tuned"])
    args = ap.parse_args()
    cfg = load_config()
    ecfg = cfg["evaluation"]
    gt = load_gt()
    out = {"created_at": now_iso(),
           "protocol": {"confidence": ecfg["operating_conf"], "match_iou": ecfg["operating_iou"], "ignore_ioa": ecfg["ignore_ioa"],
                        "localisation_min_iou": LOC_MIN_IOU, "size_groups_px": "small < 32x32, medium < 96x96, large >= 96x96",
                        "fp_group_order": FP_GROUPS},
           "models": {}}
    path = METRICS / "error_analysis.json"
    if path.exists():  # keep results of a model that is not re-analysed in this run
        out["models"].update(load_json(path).get("models", {}))
    for m in args.models:
        out["models"][m] = r = analyse(m, gt, ecfg)
        print(f"{m}: TP {r['TP']} FP {r['FP']} FN {r['FN']} (matches evaluation) | FP groups {r['fp_groups']} | "
              f"recall by size { {k: round(v, 4) for k, v in r['recall_by_size'].items() if v is not None} }", flush=True)
    save_json(out, path)
    with open(METRICS / "error_analysis.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "analysis", "group", "count", "fraction"])
        for m, r in out["models"].items():
            for k in FP_GROUPS:
                w.writerow([m, "false_positive_type", k, r["fp_groups"][k], r["fp_group_fraction"][k]])
            for s in SIZE_GROUPS:
                w.writerow([m, "missed_objects_by_size", s, r["missed_by_size"][s], r["missed_fraction_by_size"][s]])
            for s in SIZE_GROUPS:
                w.writerow([m, "recall_by_size", s, r["found_by_size"][s], r["recall_by_size"][s]])
    print("saved", path.relative_to(METRICS.parent.parent).as_posix(), "and error_analysis.csv")


if __name__ == "__main__":
    main()
