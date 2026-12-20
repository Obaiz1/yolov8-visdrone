"""Shared evaluator used for BOTH models: same ground truth, same matching rules, same metrics.

Protocol (fixed before any model was evaluated):
  * Shared taxonomy: person, bicycle, car, truck, bus, motorcycle. Model classes are mapped BY NAME
    (COCO person -> person; VisDrone pedestrian + people -> person; VisDrone motor -> motorcycle ...).
  * Ground truth comes from the ORIGINAL VisDrone annotation files:
      - category 1-10 with score 1 whose class is in the shared taxonomy -> evaluated object;
      - van / tricycle / awning-tricycle (no COCO class), 'others' (11), ignored regions (0) and
        score-0 boxes -> IGNORE boxes. A detection lying mostly inside an ignore box (intersection
        over detection area >= threshold) is neither a true nor a false positive. This is the COCO
        'iscrowd' rule; it is applied class-agnostically and identically to both models.
  * AP: pycocotools COCOeval, IoU 0.50:0.05:0.95, 101-point interpolation, maxDets=500 per image,
    macro average over the shared classes that have ground truth (classes without GT -> N/A).
  * Precision / Recall / F1 / FP / FN at a predeclared operating point (conf >= 0.25, IoU >= 0.5),
    greedy matching by descending confidence (same rule as COCOeval), micro-averaged over all
    classes and images (macro values are reported as a supplement).
  * Small objects: GT area < 32x32 = 1024 px^2 in original image coordinates.
"""
from __future__ import annotations

import contextlib
import copy
import io
from pathlib import Path

import numpy as np

from common import SHARED_CLASSES, SHARED_ID, VISDRONE_ID_TO_NAME, VISDRONE_TO_SHARED

AREA_RANGES = [[0.0, 1e10], [0.0, 1024.0 - 1e-6], [1024.0, 9216.0], [9216.0, 1e10]]  # all/small/medium/large


# ---------------------------------------------------------------------------
# Class mapping (by name, verified at runtime against model.names)
# ---------------------------------------------------------------------------
def build_class_map(model_names: dict | list, name_to_shared: dict) -> dict[int, int]:
    """Return {model class index: shared category id}. Raises if an expected class name is missing."""
    names = dict(enumerate(model_names)) if isinstance(model_names, (list, tuple)) else dict(model_names)
    by_name = {str(v).strip().lower(): int(k) for k, v in names.items()}
    missing = [n for n in name_to_shared if n.lower() not in by_name]
    if missing:
        raise ValueError(f"model has no class named {missing}; names = {sorted(by_name)}")
    return {by_name[n.lower()]: SHARED_ID[s] for n, s in name_to_shared.items()}


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between xyxy boxes a (N,4) and b (M,4) -> (N,M)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def box_ioa(dets: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """Intersection over DETECTION area (fraction of each detection inside each region) -> (N,M)."""
    d = np.asarray(dets, dtype=np.float64).reshape(-1, 4)
    r = np.asarray(regions, dtype=np.float64).reshape(-1, 4)
    if len(d) == 0 or len(r) == 0:
        return np.zeros((len(d), len(r)))
    iw = np.clip(np.minimum(d[:, None, 2], r[None, :, 2]) - np.maximum(d[:, None, 0], r[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(d[:, None, 3], r[None, :, 3]) - np.maximum(d[:, None, 1], r[None, :, 1]), 0, None)
    area_d = np.maximum((d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1]), 1e-12)
    return iw * ih / area_d[:, None]


def nms_class_aware(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_thr: float) -> np.ndarray:
    """Greedy NMS within each class. Returns kept indices sorted by descending score."""
    boxes, scores, classes = np.asarray(boxes, float).reshape(-1, 4), np.asarray(scores, float), np.asarray(classes)
    keep = []
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        while len(idx):
            i = idx[0]
            keep.append(i)
            if len(idx) == 1:
                break
            ious = box_iou(boxes[i:i + 1], boxes[idx[1:]])[0]
            idx = idx[1:][ious <= iou_thr]
    keep = np.array(keep, dtype=int)
    return keep[np.argsort(-scores[keep], kind="stable")] if len(keep) else keep


def map_and_merge(boxes, scores, model_classes, class_map: dict[int, int], shared_nms_iou: float):
    """Map model classes to shared ids, drop unmapped classes, then class-aware NMS in the shared space
    (removes e.g. a 'pedestrian' and a 'people' box on the same person). Same function for both models."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    scores = np.asarray(scores, float)
    model_classes = np.asarray(model_classes, int)
    shared = np.array([class_map.get(int(c), 0) for c in model_classes], dtype=int)
    m = shared > 0
    boxes, scores, shared = boxes[m], scores[m], shared[m]
    keep = nms_class_aware(boxes, scores, shared, shared_nms_iou)
    return boxes[keep], scores[keep], shared[keep], int(m.sum() - len(keep))


# ---------------------------------------------------------------------------
# Ground truth from the original VisDrone annotation file
# ---------------------------------------------------------------------------
def visdrone_gt_for_eval(ann_path: str | Path, width: int, height: int, min_side: int = 1) -> dict:
    """Evaluated objects (shared classes) and ignore boxes for one image, from the untouched annotation file."""
    valid, ignore = [], []
    text = Path(ann_path).read_text(encoding="utf-8", errors="replace").strip()
    for line in text.splitlines():
        parts = [p for p in line.strip().rstrip(",").split(",") if p.strip() != ""]
        if len(parts) < 8:
            continue
        x, y, w, h, score, cat = (int(float(p)) for p in parts[:6])
        x1, y1, x2, y2 = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
        if (x2 - x1) < min_side or (y2 - y1) < min_side:
            continue
        name = VISDRONE_ID_TO_NAME.get(cat, "unknown")
        if cat == 0:
            ignore.append([x1, y1, x2, y2, "ignored-region"])
        elif cat == 11:
            ignore.append([x1, y1, x2, y2, "others"])
        elif score == 0:
            ignore.append([x1, y1, x2, y2, f"score0:{name}"])
        elif name in VISDRONE_TO_SHARED:
            valid.append([x1, y1, x2, y2, SHARED_ID[VISDRONE_TO_SHARED[name]], cat])
        else:
            ignore.append([x1, y1, x2, y2, f"excluded:{name}"])
    return {
        "boxes": np.array([v[:4] for v in valid], float).reshape(-1, 4),
        "classes": np.array([v[4] for v in valid], int),
        "visdrone_cat": np.array([v[5] for v in valid], int),
        "ignore_boxes": np.array([v[:4] for v in ignore], float).reshape(-1, 4),
        "ignore_reasons": [v[4] for v in ignore],
    }


def build_coco_gt(items: list[dict]) -> dict:
    """COCO-format GT. items: dicts with image_id, file_name, width, height and the visdrone_gt_for_eval fields.
    Each ignore box is added once per shared category with iscrowd=1 (class-agnostic ignore in COCOeval)."""
    images, anns, ann_id = [], [], 1
    for it in items:
        images.append({"id": int(it["image_id"]), "file_name": it["file_name"], "width": int(it["width"]), "height": int(it["height"])})
        for (x1, y1, x2, y2), c in zip(it["boxes"], it["classes"]):
            anns.append({"id": ann_id, "image_id": int(it["image_id"]), "category_id": int(c),
                         "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                         "area": float((x2 - x1) * (y2 - y1)), "iscrowd": 0})
            ann_id += 1
        for (x1, y1, x2, y2), reason in zip(it["ignore_boxes"], it["ignore_reasons"]):
            for cid in SHARED_ID.values():
                anns.append({"id": ann_id, "image_id": int(it["image_id"]), "category_id": cid,
                             "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                             "area": float((x2 - x1) * (y2 - y1)), "iscrowd": 1, "ignore_reason": reason})
                ann_id += 1
    cats = [{"id": SHARED_ID[n], "name": n} for n in SHARED_CLASSES]
    return {"info": {"description": "VisDrone2019-DET test-dev mapped to the shared 6-class taxonomy"},
            "images": images, "annotations": anns, "categories": cats}


# ---------------------------------------------------------------------------
# AP with pycocotools
# ---------------------------------------------------------------------------
def _nanmean_valid(x: np.ndarray) -> float | None:
    x = x[x > -1]
    return float(x.mean()) if x.size else None


def coco_evaluate(gt: dict, dets: list[dict], img_ids: list[int] | None = None, max_det: int = 500, return_eval: bool = False):
    """Run COCOeval (bbox). dets: [{image_id, category_id, bbox[x,y,w,h], score}]. Returns a metrics dict."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = copy.deepcopy(gt)
        coco_gt.createIndex()
        ids = set(img_ids) if img_ids is not None else None
        use = [dict(d) for d in dets if ids is None or d["image_id"] in ids]
        if not use:
            res = {"mAP50_95": 0.0, "mAP50": 0.0, "note": "no detections"}
            return (res, None) if return_eval else res
        coco_dt = coco_gt.loadRes(use)
        E = COCOeval(coco_gt, coco_dt, "bbox")
        E.params.maxDets = [1, 100, int(max_det)]
        E.params.areaRng = AREA_RANGES
        if img_ids is not None:
            E.params.imgIds = sorted(img_ids)
        E.evaluate()
        E.accumulate()
    P = E.eval["precision"]  # [T, R, K, A, M]
    Rc = E.eval["recall"]  # [T, K, A, M]
    cat_ids = E.params.catIds
    res = {
        "mAP50_95": _nanmean_valid(P[:, :, :, 0, -1]),
        "mAP50": _nanmean_valid(P[0, :, :, 0, -1]),
        "mAP75": _nanmean_valid(P[5, :, :, 0, -1]),
        "AP_small": _nanmean_valid(P[:, :, :, 1, -1]),
        "AP50_small": _nanmean_valid(P[0, :, :, 1, -1]),
        "AP_medium": _nanmean_valid(P[:, :, :, 2, -1]),
        "AP_large": _nanmean_valid(P[:, :, :, 3, -1]),
        "AR_maxdet": _nanmean_valid(Rc[:, :, 0, -1]),
        "AR50_maxdet": _nanmean_valid(Rc[0, :, 0, -1]),
        "AR_small_maxdet": _nanmean_valid(Rc[:, :, 1, -1]),
        "per_class": {},
        "images_evaluated": len(E.params.imgIds),
        "detections_evaluated": len(use),
        "max_dets": int(max_det),
    }
    for k, cid in enumerate(cat_ids):
        name = SHARED_CLASSES[cid - 1]
        res["per_class"][name] = {
            "AP50_95": _nanmean_valid(P[:, :, k, 0, -1]),
            "AP50": _nanmean_valid(P[0, :, k, 0, -1]),
            "AP_small": _nanmean_valid(P[:, :, k, 1, -1]),
        }
    return (res, E) if return_eval else res


def coco_operating_point_counts(E, conf_thr: float) -> dict:
    """Cross-check: TP/FP counts at IoU 0.5 for detections with score >= conf_thr, taken from COCOeval's own
    matching (evalImgs, area 'all', largest maxDet). Should equal the counts of match_image()."""
    tp = fp = 0
    n_gt = 0
    for e in E.evalImgs:
        if e is None or e["aRng"] != E.params.areaRng[0] or e["maxDet"] != E.params.maxDets[-1]:
            continue
        scores = np.array(e["dtScores"])
        sel = scores >= conf_thr
        matched = np.array(e["dtMatches"])[0] > 0 if len(scores) else np.zeros(0, bool)
        ign = np.array(e["dtIgnore"])[0].astype(bool) if len(scores) else np.zeros(0, bool)
        tp += int((sel & matched & ~ign).sum())
        fp += int((sel & ~matched & ~ign).sum())
        n_gt += int((~np.array(e["gtIgnore"]).astype(bool)).sum()) if len(e["gtIgnore"]) else 0
    return {"TP": tp, "FP": fp, "GT": n_gt}


# ---------------------------------------------------------------------------
# Operating-point matching (Precision / Recall / FP / FN)
# ---------------------------------------------------------------------------
def match_image(gt_boxes, gt_classes, ignore_boxes, det_boxes, det_scores, det_classes,
                iou_thr: float = 0.5, ioa_thr: float = 0.5):
    """Greedy matching in descending confidence (COCO rule).
    A detection is a TP if it overlaps an unmatched GT of the same class with IoU >= iou_thr (best IoU wins);
    otherwise it is IGNORED if >= ioa_thr of its area lies inside an ignore box; otherwise it is a FP.
    Returns (det_status: 1 TP / 0 FP / -1 ignored, gt_matched: bool array)."""
    gt_boxes = np.asarray(gt_boxes, float).reshape(-1, 4)
    gt_classes = np.asarray(gt_classes, int)
    det_boxes = np.asarray(det_boxes, float).reshape(-1, 4)
    det_scores = np.asarray(det_scores, float)
    det_classes = np.asarray(det_classes, int)
    status = np.zeros(len(det_boxes), int)
    gt_matched = np.zeros(len(gt_boxes), bool)
    if len(det_boxes) == 0:
        return status, gt_matched
    ious = box_iou(det_boxes, gt_boxes)
    ioas = box_ioa(det_boxes, ignore_boxes)
    for d in np.argsort(-det_scores, kind="stable"):
        cand = (gt_classes == det_classes[d]) & ~gt_matched
        if cand.any():
            iou = np.where(cand, ious[d], -1.0)
            g = int(np.argmax(iou))
            if iou[g] >= iou_thr:
                gt_matched[g] = True
                status[d] = 1
                continue
        status[d] = -1 if (ioas.shape[1] and ioas[d].max() >= ioa_thr) else 0
    return status, gt_matched


def operating_point(gt_items: dict, dets: dict, conf_thr: float, iou_thr: float, ioa_thr: float,
                    small_area: float, image_ids: list[int] | None = None) -> dict:
    """Micro/macro Precision, Recall, F1 plus TP/FP/FN, small-object recall and confidence lists.
    gt_items: {image_id: gt dict}; dets: {image_id: (boxes xyxy, scores, shared classes)}."""
    ids = sorted(gt_items) if image_ids is None else sorted(image_ids)
    K = len(SHARED_CLASSES)
    tp, fp, fn = np.zeros(K, int), np.zeros(K, int), np.zeros(K, int)
    small_gt = small_hit = 0
    tp_conf, fp_conf, per_image = [], [], {}
    for i in ids:
        g = gt_items[i]
        b, s, c = dets.get(i, (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)))
        keep = np.asarray(s) >= conf_thr
        b, s, c = np.asarray(b).reshape(-1, 4)[keep], np.asarray(s)[keep], np.asarray(c)[keep]
        st, gm = match_image(g["boxes"], g["classes"], g["ignore_boxes"], b, s, c, iou_thr, ioa_thr)
        for k in range(K):
            cid = k + 1
            tp[k] += int(((st == 1) & (c == cid)).sum())
            fp[k] += int(((st == 0) & (c == cid)).sum())
            fn[k] += int(((~gm) & (g["classes"] == cid)).sum())
        areas = (g["boxes"][:, 2] - g["boxes"][:, 0]) * (g["boxes"][:, 3] - g["boxes"][:, 1]) if len(g["boxes"]) else np.zeros(0)
        small = areas < small_area
        small_gt += int(small.sum())
        small_hit += int((small & gm).sum())
        tp_conf += s[st == 1].tolist()
        fp_conf += s[st == 0].tolist()
        per_image[i] = {"TP": int((st == 1).sum()), "FP": int((st == 0).sum()), "FN": int((~gm).sum()),
                        "ignored": int((st == -1).sum()), "GT": int(len(gm))}

    def ratio(a, b):
        return float(a / b) if b > 0 else None

    TP, FP, FN = int(tp.sum()), int(fp.sum()), int(fn.sum())
    P, R = ratio(TP, TP + FP), ratio(TP, TP + FN)
    per_class = {}
    for k, name in enumerate(SHARED_CLASSES):
        p_k, r_k = ratio(tp[k], tp[k] + fp[k]), ratio(tp[k], tp[k] + fn[k])
        f_k = (2 * p_k * r_k / (p_k + r_k)) if (p_k is not None and r_k is not None and p_k + r_k > 0) else None
        per_class[name] = {"TP": int(tp[k]), "FP": int(fp[k]), "FN": int(fn[k]), "GT": int(tp[k] + fn[k]),
                           "precision": p_k, "recall": r_k, "f1": f_k}
    valid_p = [v["precision"] for v in per_class.values() if v["precision"] is not None and v["GT"] > 0]
    valid_r = [v["recall"] for v in per_class.values() if v["recall"] is not None]
    return {
        "conf_threshold": conf_thr, "iou_threshold": iou_thr, "ignore_ioa_threshold": ioa_thr,
        "images": len(ids),
        "TP": TP, "FP": FP, "FN": FN, "GT": TP + FN,
        "precision": P, "recall": R,
        "f1": (2 * P * R / (P + R)) if (P is not None and R is not None and P + R > 0) else None,
        "macro_precision": float(np.mean(valid_p)) if valid_p else None,
        "macro_recall": float(np.mean(valid_r)) if valid_r else None,
        "small_objects_GT": small_gt, "small_objects_detected": small_hit,
        "small_object_recall": ratio(small_hit, small_gt),
        "per_class": per_class,
        "tp_confidences": tp_conf, "fp_confidences": fp_conf,
        "per_image": per_image,
    }
