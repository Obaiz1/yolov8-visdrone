"""Hand-constructed checks of the shared evaluator (run: python -m pytest -q tests)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import COCO_TO_SHARED, SHARED_ID, VISDRONE_TO_SHARED, VISDRONE_TRAIN_NAMES  # noqa: E402
from metrics import (  # noqa: E402
    box_ioa,
    box_iou,
    build_class_map,
    build_coco_gt,
    coco_evaluate,
    coco_operating_point_counts,
    map_and_merge,
    match_image,
    operating_point,
)

CAR, PERSON, TRUCK = SHARED_ID["car"], SHARED_ID["person"], SHARED_ID["truck"]


def gt_item(image_id, boxes, classes, ignore=(), reasons=None, w=1000, h=1000):
    ign = np.array(ignore, float).reshape(-1, 4)
    return {"image_id": image_id, "file_name": f"{image_id}.jpg", "width": w, "height": h,
            "boxes": np.array(boxes, float).reshape(-1, 4), "classes": np.array(classes, int),
            "ignore_boxes": ign, "ignore_reasons": reasons or ["excluded:van"] * len(ign)}


def coco_dets(image_id, boxes, scores, classes):
    return [{"image_id": image_id, "category_id": int(c), "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": float(s)}
            for b, s, c in zip(boxes, scores, classes)]


# ---------------- geometry ----------------
def test_iou_and_ioa_values():
    a = np.array([[0, 0, 10, 10]])
    assert box_iou(a, a)[0, 0] == pytest.approx(1.0)
    assert box_iou(a, np.array([[5, 0, 15, 10]]))[0, 0] == pytest.approx(50 / 150)
    assert box_iou(a, np.array([[20, 20, 30, 30]]))[0, 0] == 0.0
    # detection fully inside a large ignore region -> IoA = 1 although IoU is small
    assert box_ioa(a, np.array([[0, 0, 100, 100]]))[0, 0] == pytest.approx(1.0)
    assert box_iou(a, np.array([[0, 0, 100, 100]]))[0, 0] == pytest.approx(0.01)


# ---------------- operating-point matcher ----------------
def test_perfect_detection():
    st, gm = match_image([[0, 0, 10, 10]], [CAR], np.zeros((0, 4)), [[0, 0, 10, 10]], [0.9], [CAR])
    assert st.tolist() == [1] and gm.tolist() == [True]


def test_missing_detection_is_false_negative():
    st, gm = match_image([[0, 0, 10, 10], [50, 50, 60, 60]], [CAR, CAR], np.zeros((0, 4)), [[0, 0, 10, 10]], [0.9], [CAR])
    assert st.tolist() == [1] and gm.tolist() == [True, False]


def test_duplicate_detection_is_false_positive():
    st, _ = match_image([[0, 0, 10, 10]], [CAR], np.zeros((0, 4)), [[0, 0, 10, 10], [0, 0, 10, 11]], [0.8, 0.9], [CAR, CAR])
    # the higher-scoring box (index 1) is matched first; the other becomes the duplicate FP
    assert st.tolist() == [0, 1]


def test_wrong_class_is_fp_and_fn():
    st, gm = match_image([[0, 0, 10, 10]], [CAR], np.zeros((0, 4)), [[0, 0, 10, 10]], [0.9], [TRUCK])
    assert st.tolist() == [0] and gm.tolist() == [False]


def test_detection_on_ignored_region_is_ignored():
    # e.g. a 'car' detection on a van (excluded class) or inside a VisDrone ignored region
    st, _ = match_image(np.zeros((0, 4)), [], [[100, 100, 300, 300]], [[120, 120, 160, 160]], [0.9], [CAR])
    assert st.tolist() == [-1]
    # ... but a detection only slightly overlapping the region is still a false positive
    st, _ = match_image(np.zeros((0, 4)), [], [[100, 100, 300, 300]], [[290, 290, 330, 330]], [0.9], [CAR])
    assert st.tolist() == [0]


def test_valid_gt_has_priority_over_ignore_region():
    st, gm = match_image([[120, 120, 160, 160]], [CAR], [[100, 100, 300, 300]], [[120, 120, 160, 160]], [0.9], [CAR])
    assert st.tolist() == [1] and gm.tolist() == [True]


def test_iou_threshold_boundary():
    # IoU exactly 0.5 counts as a match (>=), like COCOeval
    st, _ = match_image([[0, 0, 10, 10]], [CAR], np.zeros((0, 4)), [[0, 0, 10, 5]], [0.9], [CAR], iou_thr=0.5)
    assert st.tolist() == [1]


# ---------------- class mapping ----------------
def test_name_based_class_maps():
    coco_names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane", 5: "bus", 6: "train", 7: "truck"}
    m = build_class_map(coco_names, COCO_TO_SHARED)
    assert m == {0: PERSON, 1: SHARED_ID["bicycle"], 2: CAR, 3: SHARED_ID["motorcycle"], 5: SHARED_ID["bus"], 7: TRUCK}
    v = build_class_map(dict(enumerate(VISDRONE_TRAIN_NAMES)), VISDRONE_TO_SHARED)
    assert v[0] == PERSON and v[1] == PERSON  # pedestrian and people both -> person
    assert v[9] == SHARED_ID["motorcycle"] and 4 not in v and 6 not in v and 7 not in v  # van/tricycle/awning excluded
    with pytest.raises(ValueError):
        build_class_map({0: "pedestrian"}, COCO_TO_SHARED)


def test_merged_person_mapping_removes_cross_class_duplicate():
    vis_map = build_class_map(dict(enumerate(VISDRONE_TRAIN_NAMES)), VISDRONE_TO_SHARED)
    boxes = [[0, 0, 10, 20], [0, 0, 10, 21], [50, 50, 60, 60]]
    scores = [0.8, 0.4, 0.7]
    classes = [0, 1, 4]  # pedestrian, people (same person), van (excluded)
    b, s, c, removed = map_and_merge(boxes, scores, classes, vis_map, 0.7)
    assert c.tolist() == [PERSON] and s.tolist() == [0.8] and removed == 1


# ---------------- COCOeval wrapper + cross-check ----------------
def test_cocoeval_perfect_and_ignore_handling():
    items = [gt_item(1, [[0, 0, 40, 40], [100, 100, 140, 140]], [CAR, PERSON], ignore=[[500, 500, 700, 700]])]
    gt = build_coco_gt(items)
    perfect = coco_dets(1, [[0, 0, 40, 40], [100, 100, 140, 140]], [0.9, 0.8], [CAR, PERSON])
    res = coco_evaluate(gt, perfect)
    assert res["mAP50"] == pytest.approx(1.0) and res["mAP50_95"] == pytest.approx(1.0)
    # an extra high-confidence 'car' inside the ignore region must not reduce AP
    with_ignored = perfect + coco_dets(1, [[520, 520, 560, 560]], [0.95], [CAR])
    assert coco_evaluate(gt, with_ignored)["mAP50"] == pytest.approx(1.0)
    # the same box outside any ignore region is a FP ranked first -> AP for car drops to 0.5
    with_fp = perfect + coco_dets(1, [[300, 300, 340, 340]], [0.95], [CAR])
    r = coco_evaluate(gt, with_fp)
    assert r["per_class"]["car"]["AP50"] == pytest.approx(0.5, abs=0.02)
    assert r["per_class"]["person"]["AP50"] == pytest.approx(1.0)
    assert r["per_class"]["bus"]["AP50"] is None  # class without GT -> N/A, not 0


def test_cocoeval_small_objects_and_missing():
    items = [gt_item(1, [[0, 0, 20, 20], [100, 100, 200, 200]], [CAR, CAR])]  # 400 px^2 (small) + 10000 px^2 (large)
    gt = build_coco_gt(items)
    res = coco_evaluate(gt, coco_dets(1, [[100, 100, 200, 200]], [0.9], [CAR]))  # small car missed
    assert res["AP_small"] == pytest.approx(0.0)
    assert res["AP_large"] == pytest.approx(1.0)
    assert res["mAP50"] == pytest.approx(0.5, abs=0.02)


def test_matcher_agrees_with_cocoeval_on_random_scenes():
    rng = np.random.default_rng(0)
    items, dets_coco, dets_map, gt_map = [], [], {}, {}
    for i in range(1, 31):
        n = rng.integers(0, 15)
        xy = rng.uniform(0, 900, (n, 2))
        wh = rng.uniform(4, 80, (n, 2))
        boxes = np.hstack([xy, xy + wh])
        cls = rng.integers(1, 4, n)
        ign = [[rng.uniform(0, 500), rng.uniform(0, 500)] for _ in range(rng.integers(0, 3))]
        ign = [[x, y, x + 200, y + 150] for x, y in ign]
        it = gt_item(i, boxes, cls, ignore=ign)
        items.append(it)
        gt_map[i] = it
        # detections: jittered copies of GT, random boxes, duplicates, some wrong classes
        m = rng.integers(0, 20)
        src = boxes[rng.integers(0, max(n, 1), m)] if n else rng.uniform(0, 900, (m, 4))
        jit = src + rng.normal(0, 4, src.shape)
        jit[:, 2:] = np.maximum(jit[:, 2:], jit[:, :2] + 2)
        dc = np.where(rng.random(m) < 0.8, cls[rng.integers(0, max(n, 1), m)] if n else 1, rng.integers(1, 4, m))
        sc = rng.random(m)
        dets_coco += coco_dets(i, jit, sc, dc)
        dets_map[i] = (jit, sc, dc)
    gt = build_coco_gt(items)
    _, E = coco_evaluate(gt, dets_coco, return_eval=True)
    ref = coco_operating_point_counts(E, 0.25)
    ours = operating_point(gt_map, dets_map, 0.25, 0.5, 0.5, 1024)
    assert (ours["TP"], ours["FP"]) == (ref["TP"], ref["FP"])
    assert ours["GT"] == ref["GT"]
