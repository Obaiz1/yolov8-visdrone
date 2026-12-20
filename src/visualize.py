"""Figures and sample comparisons, generated ONLY from saved experiment outputs (no typed-in numbers).

  python src/visualize.py --figures        # bar charts, speed, confidence, loss curves (+ CSV data next to each)
  python src/visualize.py --samples        # GT | baseline | fine-tuned panels for the pre-selected test images
  python src/visualize.py --all            # both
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
from common import (  # noqa: E402
    FIGURES,
    MANIFESTS,
    METRICS,
    PREDICTIONS,
    SAMPLES,
    SHARED_CLASSES,
    TRAINING_OUT,
    load_config,
    load_json,
    read_manifest,
    resolve_data_root,
    save_json,
)
from metrics import match_image, visdrone_gt_for_eval  # noqa: E402

MODEL_LABEL = {"baseline": "Baseline (COCO-pretrained YOLOv8n)", "fine_tuned": "Fine-tuned (VisDrone YOLOv8n)"}
MODEL_COLOR = {"baseline": "#7f7f7f", "fine_tuned": "#1f77b4"}
# BGR colours per shared class for drawing
CLASS_BGR = {1: (60, 200, 60), 2: (255, 160, 0), 3: (0, 90, 255), 4: (200, 0, 200), 5: (0, 215, 255), 6: (255, 60, 60)}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
    return plt


def _write_csv(path: Path, header: list, rows: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _bar_pair(ax, labels, base_vals, ft_vals, fmt="{:.3f}"):
    x = np.arange(len(labels))
    wdt = 0.38
    for off, vals, key in [(-wdt / 2, base_vals, "baseline"), (wdt / 2, ft_vals, "fine_tuned")]:
        v = [np.nan if a is None else a for a in vals]
        bars = ax.bar(x + off, v, wdt, label=MODEL_LABEL[key], color=MODEL_COLOR[key])
        for b_, val in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, (0 if val is None else val), "N/A" if val is None else fmt.format(val),
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)


# ---------------------------------------------------------------------------
def fig_performance(b: dict, f: dict) -> None:
    plt = _plt()
    main = [("Precision\n(conf≥0.25)", "precision"), ("Recall\n(conf≥0.25)", "recall"), ("mAP@0.5", "mAP50"), ("mAP@0.5:0.95", "mAP50_95")]
    small = [("AP_small\n(0.5:0.95)", "AP_small"), ("AP50_small", "AP50_small"), ("Small-object\nrecall", "small_object_recall")]
    crowd = [("Crowded\nmAP@0.5", ("crowded_scenes", "coco_eval", "mAP50")), ("Crowded\nrecall", ("crowded_scenes", "operating_point", "recall")),
             ("Other\nmAP@0.5", ("non_crowded_scenes", "coco_eval", "mAP50")), ("Other\nrecall", ("non_crowded_scenes", "operating_point", "recall"))]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [4, 3, 4]})
    rows = []
    for ax, group, title in [(axes[0], main, "Main metrics (6 shared classes, test-dev)"),
                             (axes[1], small, "Small objects (< 32×32 px)"),
                             (axes[2], crowd, "Crowded (top quartile) vs other scenes")]:
        bv, fv = [], []
        for label, key in group:
            if isinstance(key, tuple):
                bx, fx = b[key[0]][key[1]][key[2]], f[key[0]][key[1]][key[2]]
            else:
                bx, fx = b["metrics"][key], f["metrics"][key]
            bv.append(bx)
            fv.append(fx)
            rows.append([label.replace("\n", " "), bx, fx])
        _bar_pair(ax, [g[0] for g in group], bv, fv)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, max([v for v in bv + fv if v is not None] + [0.1]) * 1.22)
    axes[0].set_ylabel("score")
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)
    fig.suptitle("Baseline vs fine-tuned YOLOv8n on the same VisDrone test-dev images (shared-class protocol)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "performance_comparison.png", dpi=150)
    plt.close(fig)
    _write_csv(FIGURES / "performance_comparison_data.csv", ["metric", "baseline", "fine_tuned"], rows)


def fig_per_class(b: dict, f: dict) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    rows = []
    for ax, key, title in [(axes[0], "AP50", "Per-class AP@0.5"), (axes[1], "AP50_95", "Per-class AP@0.5:0.95")]:
        bv = [b["coco_eval_all"]["per_class"][c][key] for c in SHARED_CLASSES]
        fv = [f["coco_eval_all"]["per_class"][c][key] for c in SHARED_CLASSES]
        _bar_pair(ax, SHARED_CLASSES, bv, fv, fmt="{:.2f}")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, max([v for v in bv + fv if v is not None] + [0.1]) * 1.2)
        rows += [[c, key, x, y] for c, x, y in zip(SHARED_CLASSES, bv, fv)]
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "per_class_ap.png", dpi=150)
    plt.close(fig)
    _write_csv(FIGURES / "per_class_ap_data.csv", ["class", "metric", "baseline", "fine_tuned"], rows)


def fig_speed(speed: dict) -> None:
    plt = _plt()
    m = speed["models"]
    keys = ["baseline", "fine_tuned"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(2)
    inf = [m[k]["inference_ms"]["mean"] for k in keys]
    p95 = [m[k]["inference_ms"]["p95"] for k in keys]
    e2e = [m[k]["end_to_end_ms"]["mean"] for k in keys]
    axes[0].bar(x - 0.2, inf, 0.4, color=[MODEL_COLOR[k] for k in keys], label="model inference (forward)")
    axes[0].bar(x + 0.2, e2e, 0.4, color=[MODEL_COLOR[k] for k in keys], alpha=0.45, hatch="//", label="end-to-end (pre+inf+NMS)")
    for i in range(2):
        axes[0].text(x[i] - 0.2, inf[i], f"{inf[i]:.1f}\n(p95 {p95[i]:.0f})", ha="center", va="bottom", fontsize=8)
        axes[0].text(x[i] + 0.2, e2e[i], f"{e2e[i]:.1f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_ylabel("milliseconds per image (lower is better)")
    axes[0].set_title("Latency (batch 1, 640 px, same CPU)", fontsize=10)
    fps_i = [m[k]["fps_inference"] for k in keys]
    fps_e = [m[k]["fps_end_to_end"] for k in keys]
    axes[1].bar(x - 0.2, fps_i, 0.4, color=[MODEL_COLOR[k] for k in keys], label="inference-only FPS")
    axes[1].bar(x + 0.2, fps_e, 0.4, color=[MODEL_COLOR[k] for k in keys], alpha=0.45, hatch="//", label="end-to-end FPS")
    for i in range(2):
        axes[1].text(x[i] - 0.2, fps_i[i], f"{fps_i[i]:.1f}", ha="center", va="bottom", fontsize=8)
        axes[1].text(x[i] + 0.2, fps_e[i], f"{fps_e[i]:.1f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_ylabel("frames per second (higher is better)")
    axes[1].set_title("Throughput = 1000 / mean latency", fontsize=10)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABEL[k].replace(" (", "\n(") for k in keys], fontsize=8)
        ax.legend(fontsize=8, frameon=False)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    fig.tight_layout()
    fig.savefig(FIGURES / "speed_comparison.png", dpi=150)
    plt.close(fig)
    _write_csv(FIGURES / "speed_comparison_data.csv",
               ["model", "inference_mean_ms", "inference_p50_ms", "inference_p95_ms", "fps_inference", "end_to_end_mean_ms", "fps_end_to_end"],
               [[k, m[k]["inference_ms"]["mean"], m[k]["inference_ms"]["median"], m[k]["inference_ms"]["p95"], m[k]["fps_inference"],
                 m[k]["end_to_end_ms"]["mean"], m[k]["fps_end_to_end"]] for k in keys])


def _read_conf(which: str) -> dict:
    out = {"TP": [], "FP": []}
    with open(PREDICTIONS / f"{which}_operating_point_confidences.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["outcome"]].append(float(row["confidence"]))
    return {k: np.array(v) for k, v in out.items()}


def fig_confidence() -> None:
    plt = _plt()
    data = {k: _read_conf(k) for k in ("baseline", "fine_tuned")}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    bins = np.linspace(0.25, 1.0, 31)
    rows = []
    for ax, outcome in [(axes[0], "TP"), (axes[1], "FP")]:
        for k in data:
            v = data[k][outcome]
            ax.hist(v, bins=bins, histtype="step", linewidth=2, color=MODEL_COLOR[k], label=f"{MODEL_LABEL[k]} (n={len(v)})")
        ax.set_xlabel("confidence score")
        ax.set_ylabel("number of detections")
        ax.set_title(f"{'True' if outcome == 'TP' else 'False'} positives (conf ≥ 0.25, IoU ≥ 0.5, shared classes)", fontsize=10)
        ax.legend(fontsize=8, frameon=False)
    stats_lbl, pos = [], []
    for i, k in enumerate(data):
        for j, outcome in enumerate(["TP", "FP"]):
            v = data[k][outcome]
            rows.append([k, outcome, len(v), float(v.mean()) if len(v) else None, float(np.median(v)) if len(v) else None])
            stats_lbl.append(f"{'Base' if k == 'baseline' else 'FT'} {outcome}")
            pos.append(i * 2 + j)
    vals = [data[k][o] if len(data[k][o]) else np.array([np.nan]) for k in data for o in ("TP", "FP")]
    bp = axes[2].boxplot(vals, positions=pos, widths=0.6, showfliers=False, patch_artist=True)
    for patch, k in zip(bp["boxes"], ["baseline", "baseline", "fine_tuned", "fine_tuned"]):
        patch.set_facecolor(MODEL_COLOR[k])
        patch.set_alpha(0.6)
    axes[2].set_xticks(pos)
    axes[2].set_xticklabels(stats_lbl)
    axes[2].set_ylabel("confidence score")
    axes[2].set_title("Confidence distribution (median, IQR)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "confidence_comparison.png", dpi=150)
    plt.close(fig)
    _write_csv(FIGURES / "confidence_summary.csv", ["model", "outcome", "count", "mean_confidence", "median_confidence"], rows)


def fig_losses() -> None:
    plt = _plt()
    path = TRAINING_OUT / "results.csv"
    with open(path, encoding="utf-8") as f:
        rows = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    ep = [int(r["epoch"]) for r in rows]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, loss in zip(axes[:3], ["box_loss", "cls_loss", "dfl_loss"]):
        ax.plot(ep, [r[f"train/{loss}"] for r in rows], "o-", label="train", color="#1f77b4")
        ax.plot(ep, [r[f"val/{loss}"] for r in rows], "s--", label="validation", color="#d62728")
        ax.set_title(loss.replace("_", " "), fontsize=10)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=8, frameon=False)
    m50 = [r["metrics/mAP50(B)"] for r in rows]
    m5095 = [r["metrics/mAP50-95(B)"] for r in rows]
    best = int(np.argmax(m5095))
    axes[3].plot(ep, m50, "o-", label="val mAP@0.5 (10 classes)")
    axes[3].plot(ep, m5095, "s-", label="val mAP@0.5:0.95 (10 classes)")
    axes[3].axvline(ep[best], color="k", linestyle=":", label=f"best.pt (epoch {ep[best]})")
    axes[3].set_title("Validation metrics", fontsize=10)
    axes[3].set_xlabel("epoch")
    axes[3].legend(fontsize=7, frameon=False)
    fig.suptitle("Training vs validation losses from outputs/training/results.csv (real training log)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "training_validation_loss.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Sample panels
# ---------------------------------------------------------------------------
def _load_shared_preds(which: str) -> dict:
    with gzip.open(PREDICTIONS / f"{which}_shared_coco_results.json.gz", "rt", encoding="utf-8") as f:
        dets = json.load(f)
    out = {}
    for d in dets:
        x, y, w, h = d["bbox"]
        out.setdefault(d["image_id"], []).append([x, y, x + w, y + h, d["score"], d["category_id"]])
    return out


def _draw(img, boxes, classes, labels, thickness=2, font=0.45):
    import cv2

    for (x1, y1, x2, y2), c, lab in zip(boxes, classes, labels):
        col = CLASS_BGR.get(int(c), (255, 255, 255))
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(img, p1, p2, col, thickness)
        if lab:
            (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, font, 1)
            ty = max(th + 2, p1[1] - 2)
            cv2.rectangle(img, (p1[0], ty - th - 2), (p1[0] + tw + 2, ty + 1), col, -1)
            cv2.putText(img, lab, (p1[0] + 1, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, font, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def _title_bar(img, text, sub=""):
    import cv2

    h = 70
    bar = np.full((h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    if sub:
        cv2.putText(bar, sub, (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 60), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def _ignore_overlay(img, ign):
    import cv2

    over = img.copy()
    for x1, y1, x2, y2 in ign:
        cv2.rectangle(over, (int(x1), int(y1)), (int(x2), int(y2)), (128, 128, 128), -1)
    return cv2.addWeighted(over, 0.35, img, 0.65, 0)


def make_samples(cfg: dict, data_root: Path, all_class: bool = True) -> None:
    import cv2

    ecfg = cfg["evaluation"]
    conf_thr = float(ecfg["operating_conf"])
    manifest = read_manifest(MANIFESTS / "test.txt")
    id_of = {n: i for i, n in enumerate(manifest, 1)}
    samples = load_json(MANIFESTS / "visual_samples.json")["samples"]
    test_dir = next(p for p in [data_root / "raw" / "VisDrone2019-DET-test-dev", *(data_root / "raw").rglob("VisDrone2019-DET-test-dev")]
                    if (p / "images").is_dir())
    preds = {k: _load_shared_preds(k) for k in ("baseline", "fine_tuned")}
    for sub in ("ground_truth", "baseline", "fine_tuned", "comparisons"):
        (SAMPLES / sub).mkdir(parents=True, exist_ok=True)
    summary = []
    models = {}
    if all_class:
        from ultralytics import YOLO

        from evaluate import get_pretrained

        models = {"baseline": YOLO(str(get_pretrained(cfg))), "fine_tuned": YOLO(str(TRAINING_OUT / "weights" / "best.pt"))}
    for s in samples:
        name = s["image"]
        img_id = id_of[name]
        img = cv2.imread(str(test_dir / "images" / name))
        h, w = img.shape[:2]
        gt = visdrone_gt_for_eval(test_dir / "annotations" / f"{Path(name).stem}.txt", w, h, int(cfg["data"]["min_box_side_px"]))
        stem = Path(name).stem
        gt_img = _draw(_ignore_overlay(img.copy(), gt["ignore_boxes"]), gt["boxes"], gt["classes"],
                       [SHARED_CLASSES[c - 1] for c in gt["classes"]])
        gt_img = _title_bar(gt_img, "Ground truth (shared classes)", f"{len(gt['boxes'])} objects; grey = ignored/excluded regions")
        cv2.imwrite(str(SAMPLES / "ground_truth" / f"{stem}_gt.jpg"), gt_img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        panels, row = [gt_img], {"image": name, "density_group": s["density_group"], "gt_objects": int(len(gt["boxes"]))}
        for k in ("baseline", "fine_tuned"):
            arr = np.array(preds[k].get(img_id, []), float).reshape(-1, 6)
            arr = arr[arr[:, 4] >= conf_thr]
            st, gm = match_image(gt["boxes"], gt["classes"], gt["ignore_boxes"], arr[:, :4], arr[:, 4], arr[:, 5].astype(int),
                                 float(ecfg["operating_iou"]), float(ecfg["ignore_ioa"]))
            labels = [f"{SHARED_CLASSES[int(c) - 1]} {sc:.2f}" for sc, c in zip(arr[:, 4], arr[:, 5])]
            p = _draw(img.copy(), arr[:, :4], arr[:, 5], labels)
            tp, fp, fn = int((st == 1).sum()), int((st == 0).sum()), int((~gm).sum())
            mean_conf = float(arr[st == 1, 4].mean()) if tp else None
            p = _title_bar(p, MODEL_LABEL[k], f"conf>=0.25: {len(arr)} boxes | TP {tp}  FP {fp}  FN {fn} | "
                                              f"mean TP conf {'-' if mean_conf is None else f'{mean_conf:.2f}'}")
            cv2.imwrite(str(SAMPLES / k / f"{stem}_{k}.jpg"), p, [cv2.IMWRITE_JPEG_QUALITY, 88])
            panels.append(p)
            row[k] = {"detections": int(len(arr)), "TP": tp, "FP": fp, "FN": fn, "ignored": int((st == -1).sum()),
                      "mean_confidence_all": float(arr[:, 4].mean()) if len(arr) else None, "mean_confidence_TP": mean_conf}
            if k in models:  # optional: native (all-class) predictions, clearly labelled
                r = models[k].predict(str(test_dir / "images" / name), imgsz=int(ecfg["imgsz"]), conf=conf_thr, iou=float(ecfg["nms_iou"]),
                                      max_det=int(ecfg["max_det"]), device=ecfg["device"], verbose=False)[0]
                nb = r.boxes
                cls_ids = nb.cls.cpu().numpy().astype(int)
                lab = [f"{r.names[c]} {v:.2f}" for c, v in zip(cls_ids, nb.conf.cpu().numpy())]
                q = _draw(img.copy(), nb.xyxy.cpu().numpy(), np.zeros(len(cls_ids)), lab, font=0.4)
                q = _title_bar(q, f"{MODEL_LABEL[k]} - ALL native classes (not the comparison protocol)", f"conf>=0.25: {len(cls_ids)} boxes")
                cv2.imwrite(str(SAMPLES / k / f"{stem}_{k}_allclass.jpg"), q, [cv2.IMWRITE_JPEG_QUALITY, 85])
        target_w = 1100
        rs = [cv2.resize(p, (target_w, int(p.shape[0] * target_w / p.shape[1])), interpolation=cv2.INTER_AREA) for p in panels]
        hmax = max(p.shape[0] for p in rs)
        rs = [np.vstack([p, np.full((hmax - p.shape[0], target_w, 3), 255, np.uint8)]) for p in rs]
        comp = np.hstack([np.hstack([p, np.full((hmax, 8, 3), 255, np.uint8)]) for p in rs])
        cv2.imwrite(str(SAMPLES / "comparisons" / f"{stem}_comparison.jpg"), comp, [cv2.IMWRITE_JPEG_QUALITY, 88])
        summary.append(row)
        print(f"  {name}: GT {row['gt_objects']} | base TP/FP/FN {row['baseline']['TP']}/{row['baseline']['FP']}/{row['baseline']['FN']} "
              f"| ft {row['fine_tuned']['TP']}/{row['fine_tuned']['FP']}/{row['fine_tuned']['FN']}", flush=True)
    save_json({"display_threshold": conf_thr, "protocol": "shared classes, same matching rule as the metrics", "samples": summary},
              SAMPLES / "samples_summary.json")
    _write_csv(SAMPLES / "samples_confidence_comparison.csv",
               ["image", "density_group", "gt_objects", "base_detections", "base_TP", "base_FP", "base_FN", "base_mean_conf_TP",
                "ft_detections", "ft_TP", "ft_FP", "ft_FN", "ft_mean_conf_TP"],
               [[r["image"], r["density_group"], r["gt_objects"], r["baseline"]["detections"], r["baseline"]["TP"], r["baseline"]["FP"],
                 r["baseline"]["FN"], r["baseline"]["mean_confidence_TP"], r["fine_tuned"]["detections"], r["fine_tuned"]["TP"],
                 r["fine_tuned"]["FP"], r["fine_tuned"]["FN"], r["fine_tuned"]["mean_confidence_TP"]] for r in summary])


def _montage(rows: list, out: Path, title: str | None) -> None:
    """Grid: one row per sample image, columns GT | baseline | fine-tuned (title bars of the full-size panels removed)."""
    import cv2

    plt = _plt()
    fig, axes = plt.subplots(len(rows), 3, figsize=(9, 1.9 * len(rows) + (0.35 if title else 0.15)), squeeze=False)
    for r, s in enumerate(rows):
        stem = Path(s["image"]).stem
        for c, (sub, suf, head) in enumerate([("ground_truth", "gt", "Ground truth"), ("baseline", "baseline", "Baseline (COCO YOLOv8n)"),
                                              ("fine_tuned", "fine_tuned", "Fine-tuned (VisDrone YOLOv8n)")]):
            img = cv2.imread(str(SAMPLES / sub / f"{stem}_{suf}.jpg"))[70:, :, ::-1]  # drop the title bar, BGR->RGB
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(head, fontsize=11.5, fontweight="bold")
            if c == 0:
                ax.set_xlabel(f"{s['image'].replace('.jpg', '')} ({s['density_group']}): {s['gt_objects']} objects", fontsize=9)
            else:
                k = "baseline" if c == 1 else "fine_tuned"
                mc = s[k]["mean_confidence_TP"]
                ax.set_xlabel(f"TP {s[k]['TP']}  FP {s[k]['FP']}  FN {s[k]['FN']} | mean TP conf "
                              f"{'-' if mc is None else f'{mc:.2f}'}", fontsize=9)
    if title:
        fig.suptitle(title, fontsize=10, y=0.998)
    fig.tight_layout(h_pad=0.3, w_pad=0.25)
    fig.savefig(out, dpi=150, pil_kwargs={"quality": 88})
    plt.close(fig)


def fig_samples_montage() -> None:
    """Compact grids of the sample comparisons (full-size panels stay in outputs/samples/): one figure with every sample
    (README) and two halves for the report, so that a page break can fall between them."""
    summ = load_json(SAMPLES / "samples_summary.json")["samples"]
    title = "Same test images, same display threshold (conf ≥ 0.25), shared classes; grey = ignored/excluded regions"
    _montage(summ, FIGURES / "sample_comparisons_montage.jpg", title)
    half = (len(summ) + 1) // 2
    _montage(summ[:half], FIGURES / "sample_comparisons_montage_part1.jpg", None)
    _montage(summ[half:], FIGURES / "sample_comparisons_montage_part2.jpg", None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--samples", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--no-allclass", action="store_true", help="skip the optional native all-class sample panels")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    FIGURES.mkdir(parents=True, exist_ok=True)
    if args.figures or args.all:
        b, f = load_json(METRICS / "baseline.json"), load_json(METRICS / "fine_tuned.json")
        fig_performance(b, f)
        fig_per_class(b, f)
        fig_confidence()
        if (TRAINING_OUT / "results.csv").exists():
            fig_losses()
        if (METRICS / "speed_benchmark.json").exists():
            fig_speed(load_json(METRICS / "speed_benchmark.json"))
        if (SAMPLES / "samples_summary.json").exists() and not (args.samples or args.all):
            fig_samples_montage()  # rebuilt from the saved sample panels
        print("figures written to outputs/figures/")
    if args.samples or args.all:
        make_samples(cfg, resolve_data_root(args.data_root, cfg), all_class=not args.no_allclass)
        fig_samples_montage()


if __name__ == "__main__":
    main()
