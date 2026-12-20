"""Download (optional), verify, subset and convert VisDrone2019-DET to YOLO format.

Steps (idempotent - re-running rebuilds the same outputs from the untouched raw files):
  1. (--download) fetch the official archives documented by Ultralytics, with resume support.
     Manual fallback: put VisDrone2019-DET-{train,val,test-dev}.zip in <data_root>/zips/, or extract
     the official folders anywhere under <data_root>/raw/ yourself (e.g. from the Kaggle mirror).
     Slow connection: src/fetch_subset_remote.py extracts only the needed training files from the
     official archive (CRC32-verified); this script then makes exactly the same selection.
  2. Extract archives into <data_root>/raw/ (original annotation files are never modified).
  3. List image/annotation pairs, verify the selected images decode, record CRC32/MD5 fingerprints.
  4. Check the official splits do not overlap (file names, sequence ids, identical image content).
  5. Pick deterministic subsets (seeded) and save the manifests.
  6. Convert the selected images' boxes to YOLO labels (class = official category id - 1).
  7. Save data.yaml, dataset statistics, preprocessing log, visual-sample ids and speed-benchmark ids.

Usage:
  python src/prepare_dataset.py --download
  python src/prepare_dataset.py --data-root D:/data/VisDrone
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import zipfile
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    MANIFESTS,
    OUTPUTS,
    PROJECT_ROOT,
    SHARED_CLASSES,
    VISDRONE_EXCLUDED,
    VISDRONE_ID_TO_NAME,
    VISDRONE_TO_SHARED,
    VISDRONE_TRAIN_NAMES,
    load_config,
    now_iso,
    rel,
    resolve_data_root,
    save_json,
    sha256_file,
    sha256_text,
)

OFFICIAL_SPLITS = {"train": "VisDrone2019-DET-train", "val": "VisDrone2019-DET-val", "test": "VisDrone2019-DET-test-dev"}
ZIP_KEYS = {"train": "train", "val": "val", "test": "test-dev"}
LOG: list[str] = []
_PRIVATE_PATHS: list[tuple[str, str]] = []  # absolute paths replaced by placeholders in the saved log


def log(msg: str) -> None:
    for real, placeholder in _PRIVATE_PATHS:  # no personal absolute paths on screen (notebook outputs) or in the saved log
        msg = msg.replace(real, placeholder).replace(real.replace("\\", "/"), placeholder)
    print(msg, flush=True)
    LOG.append(msg)


# ---------------------------------------------------------------------------
# 1-2. Download and extraction
# ---------------------------------------------------------------------------
def download_file(url: str, dest: Path, expected: int | None) -> None:
    """Single-stream download with HTTP range resume (re-run to continue after an interruption)."""
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    have = dest.stat().st_size if dest.exists() else 0
    if expected and have == expected:
        return
    headers = {"Range": f"bytes={have}-"} if have else {}
    log(f"  downloading {url} -> {dest.name} (resume from {have:,} bytes)")
    with requests.get(url, headers=headers, stream=True, timeout=(15, 60)) as r:
        r.raise_for_status()
        with open(dest, "ab" if r.status_code == 206 else "wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
    size = dest.stat().st_size
    if expected and size != expected:
        raise RuntimeError(f"{dest.name}: size {size:,} != expected {expected:,}. Re-run to resume.")


def find_split_dir(raw: Path, folder: str) -> Path | None:
    if not raw.exists():
        return None
    for cand in [raw / folder, *raw.rglob(folder)]:
        if (cand / "images").is_dir() and (cand / "annotations").is_dir():
            return cand
    return None


def extract(zip_path: Path, raw: Path, folder: str) -> Path:
    log(f"  extracting {zip_path.name} ...")
    with zipfile.ZipFile(zip_path) as z:
        bad = z.testzip()  # CRC check of every member
        if bad:
            raise RuntimeError(f"corrupt member in {zip_path.name}: {bad}")
        members = [m for m in z.namelist() if "__MACOSX" not in m and not m.endswith(".DS_Store")]
        z.extractall(raw, members=members)
    split_dir = find_split_dir(raw, folder)
    if split_dir is None:
        raise RuntimeError(f"{folder}/images + annotations not found after extracting {zip_path.name}")
    marker = split_dir / ".partial_subset.json"
    if marker.exists():  # a previous partial extraction is now complete
        marker.rename(split_dir / ".partial_subset_superseded.json")
    (split_dir / ".extracted_ok").write_text(now_iso(), encoding="utf-8")
    return split_dir


def ensure_split(split: str, root: Path, cfg: dict, download: bool) -> Path:
    folder, key = OFFICIAL_SPLITS[split], ZIP_KEYS[split]
    raw, zp = root / "raw", root / "zips" / f"{OFFICIAL_SPLITS[split]}.zip"
    expected = int(cfg["data"]["expected_zip_bytes"][key])
    d = find_split_dir(raw, folder)
    if d is not None and (d / ".extracted_ok").exists():
        return d
    full_zip = zp.exists() and zp.stat().st_size == expected
    if not full_zip and download:
        download_file(cfg["data"]["download_urls"][key], zp, expected)
        full_zip = True
    if full_zip:
        return extract(zp, raw, folder)
    if d is not None and (d / ".partial_subset.json").exists():
        log(f"  {folder}: using partial extraction from the official archive (.partial_subset.json)")
        return d
    if d is not None:  # manually extracted folder (manual fallback)
        log(f"  {folder}: using manually extracted folder")
        return d
    raise FileNotFoundError(
        f"{folder} not found. Run with --download, run src/fetch_subset_remote.py (train only), or place "
        f"{zp.name} in {zp.parent} / extract it under {raw}."
    )


# ---------------------------------------------------------------------------
# 3. Listing, annotation parsing and verification
# ---------------------------------------------------------------------------
def list_pairs(split_dir: Path) -> tuple[dict, bool, dict]:
    """Image/annotation pairs available in the official split. Returns (pairs, partial, problems)."""
    marker = split_dir / ".partial_subset.json"
    if marker.exists():
        data = json.loads(marker.read_text(encoding="utf-8"))
        return data["pairs"], True, {"images_without_annotation": [], "annotations_without_image": []}
    imgs = {p.stem: p for p in (split_dir / "images").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    anns = {p.stem for p in (split_dir / "annotations").glob("*.txt")}
    pairs = {s: {"image": imgs[s].name, "crc32": None, "bytes": imgs[s].stat().st_size} for s in sorted(set(imgs) & anns)}
    problems = {"images_without_annotation": sorted(set(imgs) - anns), "annotations_without_image": sorted(anns - set(imgs))}
    return pairs, False, problems


def parse_annotation(path: Path) -> tuple[list[list[int]], list[str]]:
    """Rows [x, y, w, h, score, category, truncation, occlusion] plus a list of parsing problems."""
    rows, problems = [], []
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    for i, line in enumerate(text.splitlines(), 1):
        parts = [p for p in line.strip().rstrip(",").split(",") if p.strip() != ""]
        if len(parts) < 8:
            problems.append(f"{path.name}:{i} has {len(parts)} fields")
            continue
        try:
            rows.append([int(float(p)) for p in parts[:8]])
        except ValueError:
            problems.append(f"{path.name}:{i} non-numeric")
    return rows, problems


def categorise(row: list[int]) -> str:
    """'valid' = foreground object (category 1-10) with score 1. Everything else is never a training target."""
    score, cat = row[4], row[5]
    if cat == 0:
        return "ignored_region"
    if cat == 11:
        return "others"
    if score == 0:
        return "score0"
    if 1 <= cat <= 10:
        return "valid"
    return "unknown"


def make_record(rows: list[list[int]], w_img: int | None, h_img: int | None, min_side: int) -> dict:
    """Clip boxes to the image (when its size is known) and drop degenerate boxes."""
    objs, n_clipped, n_invalid = [], 0, 0
    for r in rows:
        x1, y1, x2, y2 = r[0], r[1], r[0] + r[2], r[1] + r[3]
        if w_img is not None:
            c = (max(0, x1), max(0, y1), min(w_img, x2), min(h_img, y2))
            n_clipped += c != (x1, y1, x2, y2)
            x1, y1, x2, y2 = c
        if (x2 - x1) < min_side or (y2 - y1) < min_side:
            n_invalid += 1
            continue
        objs.append({"bbox": [x1, y1, x2, y2], "cat": r[5], "score": r[4], "trunc": r[6], "occ": r[7],
                     "kind": categorise(r), "area_orig": (x2 - x1) * (y2 - y1)})
    return {"objects": objs, "n_clipped": n_clipped, "n_invalid": n_invalid, "width": w_img, "height": h_img}


def load_split(split: str, split_dir: Path, min_side: int) -> dict:
    pairs, partial, problems = list_pairs(split_dir)
    ann_rows, bad_lines = {}, []
    for s in pairs:
        rows, probs = parse_annotation(split_dir / "annotations" / f"{s}.txt")
        ann_rows[s] = rows
        bad_lines += probs
    if problems["images_without_annotation"]:
        log(f"  [{split}] {len(problems['images_without_annotation'])} images without annotation file (not used)")
    if problems["annotations_without_image"]:
        log(f"  [{split}] {len(problems['annotations_without_image'])} annotation files without image (not used)")
    if bad_lines:
        log(f"  [{split}] {len(bad_lines)} malformed annotation lines skipped, e.g. {bad_lines[:3]}")
    log(f"  [{split}] image/annotation pairs: {len(pairs)}{' (partial extraction: index from official archive)' if partial else ''}")
    return {"dir": split_dir, "pairs": pairs, "partial": partial, "rows": ann_rows, "problems": problems,
            "malformed_lines": bad_lines, "annotation_only": {s: make_record(ann_rows[s], None, None, min_side) for s in pairs}}


def image_records(sp: dict, stems: list[str], min_side: int) -> tuple[dict, list[str]]:
    """Open + fully decode the selected images; clip boxes with the real image size; MD5 fingerprint."""
    import cv2

    recs, bad = {}, []
    for s in stems:
        p = sp["dir"] / "images" / sp["pairs"][s]["image"]
        try:
            with Image.open(p) as im:
                im.verify()
            img = cv2.imread(str(p))
            if img is None:
                raise ValueError("cv2 could not decode")
            h, w = img.shape[:2]
        except Exception as e:  # noqa: BLE001
            bad.append(f"{p.name}: {type(e).__name__} {e}")
            continue
        rec = make_record(sp["rows"][s], w, h, min_side)
        data = p.read_bytes()
        rec.update({"file": p.name, "path": p, "md5": hashlib.md5(data).hexdigest(), "crc32": zlib.crc32(data)})
        recs[s] = rec
    return recs, bad


def content_fingerprints(sp: dict) -> set[tuple[int, int]]:
    """(CRC32, size) of every image in the split: from the archive index, or computed from the files."""
    out = set()
    for s, info in sp["pairs"].items():
        crc, size = info.get("crc32"), info.get("bytes")
        if crc is None:
            data = (sp["dir"] / "images" / info["image"]).read_bytes()
            crc, size = zlib.crc32(data), len(data)
        out.add((int(crc), int(size)))
    return out


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def split_stats(records: dict, stems: list[str], small_area: int) -> dict:
    kinds, cats, trunc, occ = Counter(), Counter(), Counter(), Counter()
    shared, small_shared, small_valid = Counter(), Counter(), 0
    per_image_valid, sizes = [], Counter()
    clipped = invalid = empty = 0
    for s in stems:
        r = records[s]
        if r.get("width"):
            sizes[f"{r['width']}x{r['height']}"] += 1
        clipped += r["n_clipped"]
        invalid += r["n_invalid"]
        n_valid = 0
        for o in r["objects"]:
            kinds[o["kind"]] += 1
            if o["kind"] != "valid":
                continue
            n_valid += 1
            name = VISDRONE_ID_TO_NAME[o["cat"]]
            cats[name] += 1
            trunc[o["trunc"]] += 1
            occ[o["occ"]] += 1
            small = o["area_orig"] < small_area
            small_valid += small
            if name in VISDRONE_TO_SHARED:
                shared[VISDRONE_TO_SHARED[name]] += 1
                small_shared[VISDRONE_TO_SHARED[name]] += small
        per_image_valid.append(n_valid)
        empty += n_valid == 0
    arr = np.array(per_image_valid or [0])
    out = {
        "images": len(stems),
        "images_without_valid_objects": int(empty),
        "valid_objects_total": int(sum(cats.values())),
        "valid_objects_by_class": {n: cats.get(n, 0) for n in VISDRONE_TRAIN_NAMES},
        "annotation_rows_by_kind": dict(sorted(kinds.items())),
        "boxes_dropped_degenerate": int(invalid),
        "truncation_counts_valid": {str(k): v for k, v in sorted(trunc.items())},
        "occlusion_counts_valid": {str(k): v for k, v in sorted(occ.items())},
        "small_objects_valid": int(small_valid),
        "small_object_fraction_valid": round(float(small_valid / max(1, sum(cats.values()))), 4),
        "shared_class_objects": {c: shared.get(c, 0) for c in SHARED_CLASSES},
        "shared_class_small_objects": {c: small_shared.get(c, 0) for c in SHARED_CLASSES},
        "objects_per_image": {"mean": round(float(arr.mean()), 2), "median": float(np.median(arr)), "max": int(arr.max()),
                              "q25": float(np.quantile(arr, 0.25)), "q75": float(np.quantile(arr, 0.75))},
    }
    if sizes:
        out["boxes_clipped_to_image"] = int(clipped)
        out["image_sizes_top5"] = dict(sizes.most_common(5))
    return out


# ---------------------------------------------------------------------------
# 6. YOLO conversion
# ---------------------------------------------------------------------------
def link_or_copy(src: Path, dst: Path) -> str:
    try:
        os.link(src, dst)  # hard link: no extra disk space, original untouched
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def write_yolo_split(records: dict, stems: list[str], split: str, yolo_root: Path) -> dict:
    img_dir, lbl_dir = yolo_root / "images" / split, yolo_root / "labels" / split
    for d in (img_dir, lbl_dir):
        if d.exists():  # rebuild so a changed subset never leaves stale files behind
            shutil.rmtree(d)
        d.mkdir(parents=True)
    methods, n_labels, n_empty = Counter(), 0, 0
    for s in stems:
        r = records[s]
        methods[link_or_copy(r["path"], img_dir / r["file"])] += 1
        w, h = r["width"], r["height"]
        lines = []
        for o in r["objects"]:
            if o["kind"] != "valid":
                continue  # ignored regions, 'others' and score-0 boxes are not training targets
            x1, y1, x2, y2 = o["bbox"]
            lines.append(f"{o['cat'] - 1} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        (lbl_dir / f"{Path(r['file']).stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        n_labels += len(lines)
        n_empty += not lines
    (yolo_root / f"{split}.txt").write_text("".join(f"./images/{split}/{records[s]['file']}\n" for s in stems), encoding="utf-8")
    for cache in (yolo_root / "labels").glob(f"{split}*.cache"):
        cache.unlink()  # stale Ultralytics label cache
    return {"images": len(stems), "labels_written": n_labels, "images_with_no_labels": n_empty, "image_transfer": dict(methods)}


def write_data_yaml(yolo_root: Path) -> Path:
    names = {i: n for i, n in enumerate(VISDRONE_TRAIN_NAMES)}
    p = yolo_root / "data.yaml"
    with open(p, "w", encoding="utf-8") as f:
        f.write("# Generated by src/prepare_dataset.py - machine specific (absolute path), not committed.\n")
        yaml.safe_dump({"path": yolo_root.as_posix(), "train": "train.txt", "val": "val.txt", "test": "test.txt",
                        "names": names}, f, sort_keys=False)
    with open(PROJECT_ROOT / "config" / "data.yaml", "w", encoding="utf-8") as f:
        f.write(
            "# VisDrone2019-DET in YOLO format: 10 classes (YOLO id = official VisDrone category id - 1).\n"
            "# Portable copy. src/prepare_dataset.py writes the runtime file <data_root>/yolo/data.yaml with an\n"
            "# absolute 'path'; train.py and evaluate.py use that runtime file automatically.\n"
            "# train/val/test .txt files list the images of outputs/manifests/{train,val,test}.txt.\n"
        )
        yaml.safe_dump({"path": "datasets/VisDrone/yolo", "train": "train.txt", "val": "val.txt", "test": "test.txt",
                        "names": names}, f, sort_keys=False)
    return p


# ---------------------------------------------------------------------------
def choose_subset(stems: list[str], n: int | None, rng: random.Random) -> list[str]:
    stems = sorted(stems)
    if n is None or n >= len(stems):
        return stems
    return sorted(rng.sample(stems, n))


def choose_visual_samples(records: dict, test_stems: list[str], k: int, seed: int) -> list[dict]:
    """Choose sample images from annotation counts ONLY (before running any model):
    equal numbers from the sparse, medium and crowded thirds of the test set."""
    counts = sorted((sum(o["kind"] == "valid" for o in records[s]["objects"]), s) for s in test_stems)
    thirds = np.array_split(np.arange(len(counts)), 3)
    per_group = [k // 3 + (1 if i < k % 3 else 0) for i in range(3)]
    rng = random.Random(seed)
    picks = []
    for label, idx, m in zip(["sparse", "medium", "crowded"], thirds, per_group):
        for j in sorted(rng.sample([int(i) for i in idx], m)):
            picks.append({"image": records[counts[j][1]]["file"], "annotated_objects": counts[j][0], "density_group": label})
    return picks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--download", action="store_true", help="download missing official archives")
    ap.add_argument("--verify-only", action="store_true",
                    help="re-check selection/manifests and statistics without rewriting the YOLO folders "
                         "(safe while training is running)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    dcfg, ecfg = cfg["data"], cfg["evaluation"]
    min_side, small_area = int(dcfg["min_box_side_px"]), int(ecfg["small_area_px"])
    root = resolve_data_root(args.data_root, cfg)
    yolo_root = root / "yolo"
    _PRIVATE_PATHS.append((str(root), "<DATA_ROOT>"))
    log(f"[{now_iso()}] prepare_dataset: data root = {root}")

    splits = {s: load_split(s, ensure_split(s, root, cfg, args.download), min_side) for s in OFFICIAL_SPLITS}

    archives = {}
    for folder in OFFICIAL_SPLITS.values():
        zp = root / "zips" / f"{folder}.zip"
        key = ZIP_KEYS[[k for k, v in OFFICIAL_SPLITS.items() if v == folder][0]]
        if zp.exists() and zp.stat().st_size == int(dcfg["expected_zip_bytes"][key]):
            archives[zp.name] = {"bytes": zp.stat().st_size, "sha256": sha256_file(zp), "source": dcfg["download_urls"][key]}
        else:
            archives[f"{folder}.zip"] = {"source": dcfg["download_urls"][key],
                                         "note": "partial range extraction (CRC32-verified)" if splits[[k for k, v in OFFICIAL_SPLITS.items() if v == folder][0]]["partial"] else "not present locally"}

    # ---- leakage checks between the OFFICIAL splits (subsets are drawn inside each split) ----
    names = {s: {v["image"] for v in sp["pairs"].values()} for s, sp in splits.items()}
    seqs = {s: {Path(n).stem.split("_")[0] for n in names[s]} for s in splits}
    fps = {s: content_fingerprints(sp) for s, sp in splits.items()}
    overlap = {f"{a}-{b}": {"same_file_name": len(names[a] & names[b]),
                            "identical_content_crc32_size": len(fps[a] & fps[b]),
                            "shared_sequence_ids": len(seqs[a] & seqs[b])}
               for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
    log(f"Official split overlap check: {overlap}")

    # ---- deterministic subsets: one RNG, drawn in the order train, val, test ----
    rng = random.Random(seed)
    chosen = {}
    for split in ["train", "val", "test"]:
        n = dcfg["subset"].get(split)
        chosen[split] = choose_subset(list(splits[split]["pairs"].keys()), n, rng)
        log(f"  subset {split}: {len(chosen[split])} of {len(splits[split]['pairs'])} image/annotation pairs")
    tr = splits["train"]
    if tr["partial"]:
        marker = json.loads((tr["dir"] / ".partial_subset.json").read_text(encoding="utf-8"))
        if marker["selected"] != chosen["train"]:
            raise RuntimeError("partial extraction holds a different training subset - re-run fetch_subset_remote.py")
        log("  partial extraction matches the seeded training selection exactly")

    log("Decoding and fingerprinting the selected images ...")
    recs = {}
    for split in chosen:
        recs[split], bad = image_records(splits[split], chosen[split], min_side)
        if bad:
            raise RuntimeError(f"{split}: selected images could not be decoded: {bad[:5]}")
    log("  all selected images decode correctly")
    md5s = {s: {r["md5"] for r in recs[s].values()} for s in recs}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not (set(chosen[a]) & set(chosen[b])), f"manifest overlap {a}/{b}"
        assert not (md5s[a] & md5s[b]), f"identical image content in selected {a}/{b}"

    MANIFESTS.mkdir(parents=True, exist_ok=True)
    manifest_info = {}
    for split in chosen:
        text = "".join(recs[split][s]["file"] + "\n" for s in chosen[split])
        mp = MANIFESTS / f"{split}.txt"
        if args.verify_only and mp.exists() and mp.read_text(encoding="utf-8") != text:
            raise RuntimeError(f"{mp.name} differs from the recomputed selection")
        mp.write_text(text, encoding="utf-8")
        manifest_info[split] = {"file": rel(mp), "images": len(chosen[split]), "sha256": sha256_text(text),
                                "official_split": OFFICIAL_SPLITS[split]}
    with open(MANIFESTS / "image_md5.csv", "w", encoding="utf-8") as f:
        f.write("split,file,md5\n")
        for split in chosen:
            for s in chosen[split]:
                f.write(f"{split},{recs[split][s]['file']},{recs[split][s]['md5']}\n")

    if args.verify_only:
        conversion = "skipped (--verify-only)"
    else:
        log("Writing YOLO labels ...")
        conversion = {s: write_yolo_split(recs[s], chosen[s], s, yolo_root) for s in chosen}
        log(f"  conversion: {conversion}")
        log(f"  runtime data.yaml: {write_data_yaml(yolo_root)}")

    # ---- evaluation choices that depend ONLY on annotations, fixed before any model is run ----
    test_rec = recs["test"]
    counts = np.array([sum(o["kind"] == "valid" for o in test_rec[s]["objects"]) for s in chosen["test"]])
    crowd_thr = float(np.quantile(counts, float(ecfg["crowded_quantile"])))
    crowded = [test_rec[s]["file"] for s, c in zip(chosen["test"], counts) if c >= crowd_thr]
    visual = choose_visual_samples(test_rec, chosen["test"], int(ecfg["num_visual_samples"]), seed)
    speed_ids = sorted(random.Random(seed + 1).sample(chosen["test"], min(int(ecfg["speed_images"]), len(chosen["test"]))))
    (MANIFESTS / "speed_benchmark.txt").write_text("".join(test_rec[s]["file"] + "\n" for s in speed_ids), encoding="utf-8")
    (MANIFESTS / "test_crowded.txt").write_text("".join(f + "\n" for f in crowded), encoding="utf-8")
    save_json({"selected_before_running_any_model": True,
               "rule": "equal picks from the sparse/medium/crowded thirds of the test set by annotated object count (seeded)",
               "seed": seed, "samples": visual}, MANIFESTS / "visual_samples.json")

    stats = {
        "generated_at": now_iso(),
        "dataset": "VisDrone2019-DET (official train / val / test-dev splits)",
        "seed": seed,
        "subset_policy": {k: ("all" if v is None else v) for k, v in dcfg["subset"].items()},
        "archives": archives,
        "official_split_pairs": {s: len(sp["pairs"]) for s, sp in splits.items()},
        "official_split_problems": {s: {**{k: len(v) for k, v in sp["problems"].items()},
                                        "malformed_annotation_lines": len(sp["malformed_lines"])} for s, sp in splits.items()},
        "official_split_overlap": overlap,
        "manifests": manifest_info,
        "selected": {s: split_stats(recs[s], chosen[s], small_area) for s in chosen},
        "full_official_annotation_counts": {s: split_stats(sp["annotation_only"], sorted(sp["pairs"]), small_area)
                                            for s, sp in splits.items()},
        "yolo_conversion": conversion,
        "class_names_yolo": VISDRONE_TRAIN_NAMES,
        "shared_eval_classes": SHARED_CLASSES,
        "excluded_from_shared_eval": VISDRONE_EXCLUDED + ["others", "ignored-region", "score-0 boxes"],
        "small_object_definition": f"valid GT box area < {small_area} px^2 (32x32) in original image coordinates",
        "crowded_scene_definition": {
            "rule": f"test images whose annotated object count (valid category 1-10 boxes) is >= the "
                    f"{ecfg['crowded_quantile']} quantile of the test set",
            "threshold_objects": crowd_thr, "num_crowded_images": len(crowded), "file": rel(MANIFESTS / "test_crowded.txt")},
        "speed_benchmark_images": {"count": len(speed_ids), "file": rel(MANIFESTS / "speed_benchmark.txt")},
        "notes": [
            "Full-split counts use the raw annotation boxes; selected-subset counts use boxes clipped to the image.",
            "Training labels contain only 'valid' boxes; ignored regions (category 0), 'others' (11) and score-0 boxes are excluded.",
        ],
    }
    save_json(stats, OUTPUTS / "dataset_stats.json")
    save_json({"seed": seed, "manifests": manifest_info}, MANIFESTS / "manifest_hashes.json")
    log(f"Crowded threshold (test, q{ecfg['crowded_quantile']}): >= {crowd_thr:.0f} objects -> {len(crowded)} images")
    log(f"Visual samples: {[v['image'] for v in visual]}")
    (OUTPUTS / "logs").mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "logs" / ("preprocessing_verify_log.txt" if args.verify_only else "preprocessing_log.txt")).write_text(
        "\n".join(LOG) + "\n", encoding="utf-8")
    log("Done.")


if __name__ == "__main__":
    main()
