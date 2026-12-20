"""Hand-made scene for the false-positive groups of src/analyze_errors.py."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analyze_errors import classify_fp, size_group  # noqa: E402
from metrics import match_image  # noqa: E402

PERSON, BICYCLE, CAR, TRUCK = 1, 2, 3, 4


def test_every_false_positive_group():
    gt_boxes = np.array([[0, 0, 10, 10], [20, 0, 30, 10]], float)  # a person and a car
    gt_classes = np.array([PERSON, CAR])
    dets = np.array([
        [0, 0, 10, 10],       # person on the person               -> TP
        [0, 0, 10, 9],        # second person box (IoU 0.9)        -> duplicate
        [20, 0, 30, 10],      # bicycle on the car                 -> wrong class
        [20, 0, 24, 10],      # car box covering 40% of the car     -> poor localisation (the car itself stays missed)
        [100, 100, 110, 110], # person far from everything         -> background
        [0, 0, 4, 10],        # truck on 40% of the person         -> wrong class + poor box
    ], float)
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    classes = np.array([PERSON, PERSON, BICYCLE, CAR, PERSON, TRUCK])
    status, gt_matched = match_image(gt_boxes, gt_classes, np.zeros((0, 4)), dets, scores, classes, 0.5, 0.5)
    assert status.tolist() == [1, 0, 0, 0, 0, 0]
    assert gt_matched.tolist() == [True, False]
    groups = [classify_fp(dets[i], classes[i], gt_boxes, gt_classes) for i in range(1, 6)]
    assert groups == [("duplicate", None), ("wrong_class", CAR), ("poor_localisation", None),
                      ("background", None), ("wrong_class_poor_box", None)]


def test_no_ground_truth_is_background():
    assert classify_fp([0, 0, 5, 5], CAR, np.zeros((0, 4)), np.zeros(0, int)) == ("background", None)


def test_size_groups_use_coco_limits():
    area = np.array([31 * 31, 32 * 32 - 1, 32 * 32, 96 * 96 - 1, 96 * 96])
    assert size_group(area, 1024.0).tolist() == [0, 0, 1, 1, 2]
