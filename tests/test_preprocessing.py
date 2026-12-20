"""Checks of the VisDrone -> YOLO conversion and the deterministic subset rules (run: python -m pytest -q tests)."""
import random
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metrics import visdrone_gt_for_eval  # noqa: E402
from prepare_dataset import (  # noqa: E402
    categorise,
    choose_subset,
    choose_visual_samples,
    make_record,
    parse_annotation,
    write_yolo_split,
)

# x, y, w, h, score, category, truncation, occlusion
ANN = """684,8,273,116,0,0,0,0
406,119,265,70,1,4,0,0
-5,10,40,20,1,1,1,2
990,500,40,30,1,5,0,1
100,100,0,10,1,4,0,0
200,200,30,30,1,11,0,0
300,300,10,10,0,2,0,0
50,60,12,25,1,2,0,0,
"""


@pytest.fixture()
def split_dir(tmp_path):
    d = tmp_path / "VisDrone2019-DET-test-dev"
    (d / "images").mkdir(parents=True)
    (d / "annotations").mkdir()
    Image.new("RGB", (1000, 600), (90, 90, 90)).save(d / "images" / "img1.jpg")
    (d / "annotations" / "img1.txt").write_text(ANN, encoding="utf-8")
    return d


def test_parse_and_categorise(split_dir):
    rows, problems = parse_annotation(split_dir / "annotations" / "img1.txt")
    assert len(rows) == 8 and not problems  # trailing comma on the last line is tolerated
    kinds = [categorise(r) for r in rows]
    assert kinds == ["ignored_region", "valid", "valid", "valid", "valid", "others", "score0", "valid"]


def test_clipping_and_degenerate_boxes(split_dir):
    rows, _ = parse_annotation(split_dir / "annotations" / "img1.txt")
    rec = make_record(rows, 1000, 600, min_side=1)
    boxes = {tuple(o["bbox"]) for o in rec["objects"]}
    assert (0, 10, 35, 30) in boxes  # x=-5 clipped to 0
    assert (990, 500, 1000, 530) in boxes  # right edge clipped to the image width
    assert rec["n_invalid"] == 1  # zero-width box dropped
    assert rec["n_clipped"] == 2


def test_yolo_labels_and_idempotency(split_dir, tmp_path):
    rows, _ = parse_annotation(split_dir / "annotations" / "img1.txt")
    rec = make_record(rows, 1000, 600, 1)
    rec.update({"file": "img1.jpg", "path": split_dir / "images" / "img1.jpg"})
    yolo = tmp_path / "yolo"
    info1 = write_yolo_split({"img1": rec}, ["img1"], "test", yolo)
    first = (yolo / "labels" / "test" / "img1.txt").read_text()
    info2 = write_yolo_split({"img1": rec}, ["img1"], "test", yolo)  # re-run: identical output
    assert first == (yolo / "labels" / "test" / "img1.txt").read_text()
    assert info1["labels_written"] == info2["labels_written"] == 4  # car, pedestrian, van, people
    lines = [ln.split() for ln in first.strip().splitlines()]
    cls = sorted(int(ln[0]) for ln in lines)
    assert cls == [0, 1, 3, 4]  # pedestrian(1)->0, people(2)->1, car(4)->3, van(5)->4
    car = next(ln for ln in lines if ln[0] == "3")
    xc, yc, w, h = map(float, car[1:])
    assert xc == pytest.approx((406 + 265 / 2) / 1000, abs=1e-6) and yc == pytest.approx((119 + 35) / 600, abs=1e-6)
    assert w == pytest.approx(0.265, abs=1e-6) and h == pytest.approx(70 / 600, abs=1e-6)
    for ln in lines:
        assert all(0.0 <= float(v) <= 1.0 for v in ln[1:])
    assert (yolo / "test.txt").read_text().strip() == "./images/test/img1.jpg"
    # the original annotation file is untouched
    assert (split_dir / "annotations" / "img1.txt").read_text(encoding="utf-8") == ANN


def test_eval_gt_separates_valid_and_ignore(split_dir):
    g = visdrone_gt_for_eval(split_dir / "annotations" / "img1.txt", 1000, 600)
    # valid shared-class objects: car, pedestrian->person, people->person
    assert sorted(g["classes"].tolist()) == [1, 1, 3]
    reasons = sorted(g["ignore_reasons"])
    assert reasons == ["excluded:van", "ignored-region", "others", "score0:people"]


def test_subset_is_deterministic_and_disjoint():
    stems = [f"{i:07d}" for i in range(500)]
    a = choose_subset(stems, 100, random.Random(42))
    b = choose_subset(list(reversed(stems)), 100, random.Random(42))
    assert a == b and len(set(a)) == 100  # independent of listing order
    assert choose_subset(stems, None, random.Random(42)) == sorted(stems)


def test_visual_samples_from_annotation_counts_only():
    recs = {f"s{i}": {"file": f"s{i}.jpg", "objects": [{"kind": "valid"}] * i} for i in range(30)}
    picks = choose_visual_samples(recs, sorted(recs), 6, seed=42)
    assert len(picks) == 6 and len({p["image"] for p in picks}) == 6
    assert [p["density_group"] for p in picks] == ["sparse"] * 2 + ["medium"] * 2 + ["crowded"] * 2
    assert picks == choose_visual_samples(recs, sorted(recs), 6, seed=42)
    assert np.mean([p["annotated_objects"] for p in picks[-2:]]) > np.mean([p["annotated_objects"] for p in picks[:2]])
