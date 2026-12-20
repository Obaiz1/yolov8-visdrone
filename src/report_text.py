"""Report sentences that depend on the results (sections 4-6 of the technical report).

Every sentence is generated from the measured output files and its wording follows the numbers ("rose" or "fell",
"improved" or "did not improve"), so the text stays true whatever the results are. Called by build_report.py.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from common import PREDICTIONS, SHARED_CLASSES


def f3(x) -> str:
    return "N/A" if x is None else f"{x:.3f}"


def pct(x, digits: int = 1) -> str:
    return "N/A" if x is None else f"{100 * x:.{digits}f}%"


def moved(new, old, up="rose", down="fell", same="stayed about the same", tol=0.02) -> str:
    if new is None or old is None:
        return "could not be compared"
    if abs(new - old) <= tol * max(abs(old), abs(new), 1e-12):
        return same
    return up if new > old else down


def change(name: str, new, old) -> str:
    w = moved(new, old)
    return f"{name} {w} ({f3(old)} → {f3(new)})" if w == "stayed about the same" else f"{name} {w} from {f3(old)} to {f3(new)}"


def factor(new, old) -> str:
    """'3.1x higher', '12% higher', '35% lower' or 'about the same'."""
    if new is None or old is None or old == 0:
        return "N/A"
    r = new / old
    if abs(r - 1) <= 0.02:
        return "about the same"
    if r >= 1.5:
        return f"{r:.1f}× higher"
    return f"{(r - 1) * 100:.0f}% higher" if r > 1 else f"{(1 - r) * 100:.0f}% lower"


def confidence_lists(which: str) -> tuple[np.ndarray, np.ndarray]:
    tp, fp = [], []
    with open(PREDICTIONS / f"{which}_operating_point_confidences.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            (tp if r["outcome"] == "TP" else fp).append(float(r["confidence"]))
    return np.array(tp), np.array(fp)


def stricter_threshold(which: str, n_gt: int, thr: float = 0.5) -> dict:
    """Precision/recall at a stricter threshold. Exact: with greedy matching in descending confidence a box's TP/FP status
    depends only on higher-scoring boxes, so removing lower-scoring boxes does not change it."""
    tp, fp = confidence_lists(which)
    k_tp, k_fp = int((tp >= thr).sum()), int((fp >= thr).sum())
    return {"thr": thr, "precision": k_tp / (k_tp + k_fp) if k_tp + k_fp else None, "recall": k_tp / n_gt,
            "tp_lost": int(len(tp) - k_tp), "fp_removed": int(len(fp) - k_fp), "tp_med": float(np.median(tp)) if len(tp) else None,
            "fp_med": float(np.median(fp)) if len(fp) else None, "n_tp": int(len(tp)), "n_fp": int(len(fp))}


def _conf_cmp(new, old) -> str:
    w = moved(new, old, "more", "less", "same")
    return "about as confident as" if w == "same" else f"{w} confident than"


def read_results_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(fh)]


def _pair_text(pairs: list[dict]) -> str | None:
    if not pairs:
        return None
    p = pairs[0]
    return f"a {p['true']} labelled '{p['predicted']}', {p['count']:,} boxes"


def narrative(d: dict) -> dict[str, str]:
    """d: b, f (metrics JSONs), tr (training summary), results (results.csv rows), ea (error analysis), samples (rows),
    speed (speed JSON or None), ds (dataset stats), sup (10-class supplemental JSON or None)."""
    B, F = d["b"], d["f"]
    b, f = B["metrics"], F["metrics"]
    eb, ef = d["ea"]["models"]["baseline"], d["ea"]["models"]["fine_tuned"]
    n_test = B["test_set"]["images"]
    out: dict[str, str] = {}

    # ---- section 4: results -------------------------------------------------------------------------------------------
    per = [(c, B["coco_eval_all"]["per_class"][c]["AP50"], F["coco_eval_all"]["per_class"][c]["AP50"]) for c in SHARED_CLASSES]
    valid = [t for t in per if t[1] is not None and t[2] is not None]
    better = [t for t in valid if t[2] > t[1]]
    worse = [t[0] for t in valid if t[2] < t[1]]
    top = max(better, key=lambda t: t[2] - t[1]) if better else None
    rb, rf = eb["recall_by_size"], ef["recall_by_size"]
    s = [f"**Summary.** On the same {n_test:,} test-dev images, {change('mAP@0.5', f['mAP50'], b['mAP50'])} "
         f"({factor(f['mAP50'], b['mAP50'])}) and {change('mAP@0.5:0.95', f['mAP50_95'], b['mAP50_95'])} after fine-tuning."]
    cls_txt = ("Per class, AP@0.5 is higher for " + (f"all {len(valid)} classes" if len(better) == len(valid) else
                                                     f"{len(better)} of the {len(valid)} classes"))
    if top:
        cls_txt += f", most for {top[0]} ({f3(top[1])} → {f3(top[2])})"
    cls_txt += f"; it is lower for {', '.join(worse)}." if worse else "."
    s.append(cls_txt)
    both_size = all(r["large"] is not None and r["small"] is not None and r["large"] > r["small"] for r in (rb, rf))
    s.append(("Both models find large objects far more easily than small ones: " if both_size else "By object size, ")
             + f"recall for small / medium / large objects is {pct(rb['small'])} / {pct(rb['medium'])} / {pct(rb['large'])} for the "
             f"baseline and {pct(rf['small'])} / {pct(rf['medium'])} / {pct(rf['large'])} for the fine-tuned model "
             f"(conf ≥ 0.25; `outputs/metrics/error_analysis.json`).")
    out["results_paragraph"] = " ".join(s)

    # ---- loss curves ----------------------------------------------------------------------------------------------------
    rows = d["results"]
    first, last, n_ep = rows[0], rows[-1], len(rows)
    tr_keys, va_keys = ["train/box_loss", "train/cls_loss", "train/dfl_loss"], ["val/box_loss", "val/cls_loss", "val/dfl_loss"]
    tr_down = all(last[k] < first[k] for k in tr_keys)
    va_down = all(last[k] < first[k] for k in va_keys)
    val_tot = [sum(r[k] for k in va_keys) for r in rows]
    vmin_ep = int(np.argmin(val_tot)) + 1
    maps = [r["metrics/mAP50-95(B)"] for r in rows]
    best_ep = int(np.argmax(maps)) + 1

    def trio(keys):
        return ", ".join(f"{k.split('/')[1].replace('_loss', '').replace('cls', 'classification').replace('dfl', 'DFL')} "
                         f"{first[k]:.3f} → {last[k]:.3f}" for k in keys)

    s = [f"The training losses {'fell steadily' if tr_down else 'did not all fall'} over the {n_ep} epochs ({trio(tr_keys)}), "
         f"and the validation losses {'fell as well' if va_down else 'did not all fall'} ({trio(va_keys)})."]
    if vmin_ep == n_ep or val_tot[-1] <= 1.01 * min(val_tot):
        s.append("The total validation loss was (close to) its lowest at the last epoch, so there is no sign of over-fitting yet.")
    else:
        s.append(f"The total validation loss was lowest at epoch {vmin_ep} and rose afterwards while the training loss kept falling, an "
                 f"early sign of over-fitting; `best.pt` is chosen by validation mAP, not by the last epoch.")
    s.append(f"Validation mAP@0.5:0.95 (ten VisDrone classes, not comparable with the six-class test numbers) went from {maps[0]:.3f} "
             f"after epoch 1 to {max(maps):.3f} at epoch {best_ep} of {n_ep}"
             + (" and was still rising at the end, so more epochs would very likely help." if best_ep == n_ep else "."))
    out["loss_paragraph"] = " ".join(s)

    # ---- confidence -----------------------------------------------------------------------------------------------------
    gt_n = eb["GT"]
    cb, cf = stricter_threshold("baseline", gt_n), stricter_threshold("fine_tuned", gt_n)
    d["_strict"] = (cb, cf)
    sep = all(c["tp_med"] is not None and c["fp_med"] is not None and c["tp_med"] > c["fp_med"] for c in (cb, cf))
    s = [("Correct boxes get higher scores than wrong ones in both models: " if sep else "Median confidences: ")
         + f"the median confidence of true / false positives is {f3(cb['tp_med'])} / {f3(cb['fp_med'])} for the baseline and "
         f"{f3(cf['tp_med'])} / {f3(cf['fp_med'])} for the fine-tuned model, but the two distributions overlap, so no threshold "
         f"separates them perfectly."]
    extra_tp = ef["TP"] - eb["TP"]
    extra_small = ef["found_by_size"]["small"] - eb["found_by_size"]["small"]
    if extra_tp > 0:
        s.append(f"The fine-tuned model has {extra_tp:,} more true positives than the baseline ({cf['n_tp']:,} vs {cb['n_tp']:,}); "
                 f"{extra_small:,} of them are small objects"
                 + (f", and its correct boxes are {_conf_cmp(cf['tp_med'], cb['tp_med'])} the baseline's (median {f3(cf['tp_med'])} "
                    f"vs {f3(cb['tp_med'])})." if cf["tp_med"] and cb["tp_med"] else "."))
    out["confidence_paragraph"] = " ".join(s)

    # ---- samples --------------------------------------------------------------------------------------------------------
    sm = d["samples"]
    groups: dict[str, int] = {}
    for r in sm:
        groups[r["density_group"]] = groups.get(r["density_group"], 0) + 1
    tot = {k: {m: sum(r[k][m] for r in sm) for m in ("TP", "FP", "FN")} for k in ("baseline", "fine_tuned")}
    more = sum(r["fine_tuned"]["TP"] > r["baseline"]["TP"] for r in sm)
    out["samples_paragraph"] = (
        f"In the {len(sm)} sample images ({', '.join(f'{v} {k}' for k, v in groups.items())}; chosen from annotation counts before "
        f"any model was run) the fine-tuned model has more correct detections than the baseline in {more} of {len(sm)} images. "
        f"Over all {len(sm)} images, true positives go from {tot['baseline']['TP']:,} to {tot['fine_tuned']['TP']:,}, missed objects from "
        f"{tot['baseline']['FN']:,} to {tot['fine_tuned']['FN']:,} and false positives from {tot['baseline']['FP']:,} to "
        f"{tot['fine_tuned']['FP']:,} (`outputs/samples/samples_summary.json`). Grey areas are ignored regions and excluded classes, "
        f"where a box counts neither as right nor as wrong.")
    busiest = max(sm, key=lambda r: r["gt_objects"])
    n_small_b = d.get("sample_small", {}).get(busiest["image"])
    if n_small_b is not None and busiest["gt_objects"] and busiest["fine_tuned"]["TP"] < 0.25 * busiest["gt_objects"]:
        out["samples_paragraph"] += (f" In the most crowded sample ({busiest['gt_objects']} objects, {pct(n_small_b / busiest['gt_objects'], 0)} of "
                                     f"them smaller than 32 × 32 px) even the fine-tuned model finds only {busiest['fine_tuned']['TP']}.")

    # ---- section 5: discussion -----------------------------------------------------------------------------------------
    ds = d["ds"]
    disc = []
    n_small, n_all = eb["gt_by_size"]["small"], eb["GT"]
    sizes = ds["selected"]["test"]["image_sizes_top5"]
    top_size, top_cnt = max(sizes.items(), key=lambda kv: kv[1])
    w0 = int(top_size.split("x")[0])
    scale = 640 / w0
    small_better = f["AP_small"] is not None and b["AP_small"] is not None and f["AP_small"] > b["AP_small"]
    t = (f"**Small objects.** {n_small:,} of the {n_all:,} evaluated test objects ({pct(n_small / n_all, 0)}) are smaller than 32 × 32 "
         f"pixels. Fine-tuning {'improved' if small_better else 'did not improve'} their detection: AP_small went from {f3(b['AP_small'])} to "
         f"{f3(f['AP_small'])} ({factor(f['AP_small'], b['AP_small'])}) and small-object recall from {f3(b['small_object_recall'])} to "
         f"{f3(f['small_object_recall'])} ({eb['found_by_size']['small']:,} → {ef['found_by_size']['small']:,} small objects found).")
    if small_better:
        t += (" The most likely reason is the change of domain: COCO photos show objects from the side and fairly large, VisDrone shows "
              "them from above and tiny, and fine-tuning teaches the network exactly this view.")
    t += (f" Small objects remain the main weakness: {pct(ef['missed_fraction_by_size']['small'], 0)} of the objects the fine-tuned model "
          f"misses are small. The most common test image size is {top_size.replace('x', ' × ')} ({top_cnt:,} of {n_test:,} images); it is "
          f"shrunk to 640 pixels wide (factor {scale:.2f}), so a 20-pixel person becomes about {20 * scale:.0f} pixels, roughly one cell of "
          f"YOLOv8's finest (stride-8) feature grid.")
    disc.append(t)

    p_move = moved(f["precision"], b["precision"])
    if f["recall"] > b["recall"] and p_move == "stayed about the same":
        trade = f"precision stayed about the same ({f3(b['precision'])} → {f3(f['precision'])}), so the higher recall cost almost no precision"
    elif f["recall"] > b["recall"] and f["precision"] < b["precision"]:
        trade = "it gives up some precision for a large gain in recall"
    elif f["recall"] > b["recall"]:
        trade = "so both recall and precision are higher"
    else:
        trade = "so fine-tuning did not increase recall"
    t = (f"**Precision vs recall.** The baseline is cautious: {pct(b['precision'], 0)} of its boxes at confidence ≥ 0.25 are correct, but it "
         f"finds only {pct(b['recall'])} of the objects. The fine-tuned model finds {pct(f['recall'])} of the objects with precision "
         f"{pct(f['precision'], 0)}; {trade}. F1, which balances the two, {moved(f['f1'], b['f1'])} from {f3(b['f1'])} to {f3(f['f1'])}. "
         f"The balance can be moved with the confidence threshold: at ≥ {cf['thr']} the fine-tuned model would have precision "
         f"{f3(cf['precision'])} and recall {f3(cf['recall'])} instead of {f3(f['precision'])} and {f3(f['recall'])} (it would lose "
         f"{cf['tp_lost']:,} correct boxes and drop {cf['fp_removed']:,} false ones; computed from the same matches). Part of the baseline's high precision comes from the protocol: its COCO-only classes "
         f"are switched off and its boxes on vans and tricycles are ignored.")
    disc.append(t)

    fg = ef["fp_groups"]
    nfp = max(ef["FP"], 1)
    pair_b, pair_f = _pair_text(eb["wrong_class_pairs_predicted_vs_true"]), _pair_text(ef["wrong_class_pairs_predicted_vs_true"])
    t = (f"**False positives.** At confidence ≥ 0.25 the baseline makes {b['FP']:,} false positives and the fine-tuned model {f['FP']:,}. "
         f"An error analysis with the same matching rule (`src/analyze_errors.py`) shows where the fine-tuned model's mistakes come from: "
         f"{pct(fg['background'] / nfp, 0)} are boxes on background with no annotated object nearby (some may be objects nobody "
         f"annotated), {pct(fg['poor_localisation'] / nfp, 0)} are poorly placed boxes on the right object (IoU 0.1–0.5, easy to get "
         f"for a 10-pixel object), {pct((fg['wrong_class'] + fg['wrong_class_poor_box']) / nfp, 0)} lie on an object of another class"
         + (f" (most often {pair_f})" if pair_f else "") + f" and {pct(fg['duplicate'] / nfp, 0)} are duplicates.")
    dup_cls = ef.get("fp_groups_by_predicted_class", {}).get("duplicate")
    if dup_cls and fg["duplicate"]:
        top_c, top_n = max(dup_cls.items(), key=lambda kv: kv[1])
        if top_n / fg["duplicate"] >= 0.5:
            t += (f" Most duplicates ({top_n:,} of {fg['duplicate']:,}) are a second '{top_c}' box on an object that was already found: "
                  f"NMS with IoU 0.7 keeps two boxes that overlap by less than 70%.")
    if pair_b:
        top_b = eb["wrong_class_pairs_predicted_vs_true"][0]
        vehicles = {"car", "truck", "bus"}
        t += (f" The baseline's most frequent confusion is a {top_b['true']} labelled '{top_b['predicted']}' "
              f"({top_b['count']:,} boxes)") + (
            ": seen from above, vehicle types are hard to tell apart for a model trained on ground-level photos."
            if {top_b["true"], top_b["predicted"]} <= vehicles else ".")
    disc.append(t)

    cb_ = B["crowded_scenes"]
    cf_, of_, ob_ = F["crowded_scenes"], F["non_crowded_scenes"], B["non_crowded_scenes"]
    sm_c = cb_["operating_point"]["small_objects_GT"] / cb_["operating_point"]["GT"]
    sm_o = ob_["operating_point"]["small_objects_GT"] / ob_["operating_point"]["GT"]
    rc, ro = cf_["coco_eval"]["mAP50"] / max(cb_["coco_eval"]["mAP50"], 1e-12), of_["coco_eval"]["mAP50"] / max(ob_["coco_eval"]["mAP50"], 1e-12)
    t = (f"**Crowded scenes.** In the {cb_['operating_point']['images']} most crowded test images (≥ {ds['crowded_scene_definition']['threshold_objects']:.0f} "
         f"objects each) {change('mAP@0.5', cf_['coco_eval']['mAP50'], cb_['coco_eval']['mAP50'])} and "
         f"{change('recall', cf_['operating_point']['recall'], cb_['operating_point']['recall'])}; in the other "
         f"{ob_['operating_point']['images']:,} images {change('mAP@0.5', of_['coco_eval']['mAP50'], ob_['coco_eval']['mAP50'])} and "
         f"{change('recall', of_['operating_point']['recall'], ob_['operating_point']['recall'])}.")
    if abs(rc - ro) > 0.05 * max(rc, ro):
        t += f" Fine-tuning helped crowded scenes {'more' if rc > ro else 'less'} than the others ({rc:.1f}× vs {ro:.1f}× mAP@0.5)."
    if cf_["operating_point"]["recall"] < of_["operating_point"]["recall"]:
        t += (f" Crowded images are harder mainly because their objects are smaller ({pct(sm_c, 0)} of their objects are small, against "
              f"{pct(sm_o, 0)} in the other images) and overlap, so neighbouring objects can be merged into one box.")
    else:
        t += (f" Crowded images contain more small objects ({pct(sm_c, 0)} against {pct(sm_o, 0)}), yet the fine-tuned model's recall is not "
              f"lower there than in the other images.")
    t += (f" The limit of 500 boxes per "
          f"image is above the largest number of objects in any test image ({ds['selected']['test']['objects_per_image']['max']}), so even the "
          f"most crowded image could in principle be fully detected.")
    disc.append(t)

    sp = d.get("speed")
    if sp:
        mb, mf = sp["models"]["baseline"], sp["models"]["fine_tuned"]
        same = moved(mf["inference_mean_ms"], mb["inference_mean_ms"], "slower", "faster", "about the same", tol=0.05)
        t = (f"**Speed.** Both models are YOLOv8n and differ only in the last layer (80 vs 10 classes), so the forward pass costs "
             f"{'about the same' if same == 'about the same' else ('more' if same == 'slower' else 'less') + ' for the fine-tuned model'}: "
             f"{mb['inference_mean_ms']:.1f} vs {mf['inference_mean_ms']:.1f} ms per image ({mb['fps_inference']:.1f} vs {mf['fps_inference']:.1f} FPS) "
             f"on this CPU, or {mb['end_to_end_mean_ms']:.1f} vs {mf['end_to_end_mean_ms']:.1f} ms including pre-processing and NMS.")
        if same == "about the same" and f["mAP50"] > b["mAP50"]:
            t += " Fine-tuning therefore improved accuracy without a speed cost."
        fps = mf["fps_inference"]
        use = ("is enough for a slow live demo but not for 30 FPS video" if fps < 15 else
               "is usable for a live demo but below 30 FPS video" if fps < 25 else "is close to real-time video")
        t += (f" About {fps:.0f} FPS on a laptop CPU {use}, and the usual ways to find more small objects (a 1280-pixel input has four "
              f"times as many pixels; a bigger model) would make it slower.")
        disc.append(t)

    tr = d["tr"]
    sup = d.get("sup")
    t = (f"**Limitations.** (1) Fine-tuning used {ds['selected']['train']['images']:,} of the "
         f"{ds['full_official_annotation_counts']['train']['images']:,} training images and {tr['epochs_completed']} epochs on a CPU, "
         f"with mosaic augmentation off, so the model is far from fully trained. (2) A 640-pixel input is small for {top_size.replace('x', ' × ')} "
         f"drone images. (3) Only six shared classes are compared; vans, tricycles and awning-tricycles are ignored for both models, so the "
         f"numbers are not comparable with official ten-class VisDrone results")
    if sup:
        t += (f" (the fine-tuned model's own ten-class test mAP@0.5 is {f3(sup['mAP50'])}, reported separately in "
              f"`outputs/metrics/fine_tuned_10class_supplemental.json`)")
    t += (f". (4) One training run with one seed, so there are no confidence intervals. (5) "
          f"{ds['official_split_overlap']['train-val']['shared_sequence_ids']} video sequences occur in both the official train and val "
          f"splits, so validation scores may be slightly optimistic (test-dev is not affected). (6) CPU timings depend on this laptop and "
          f"its background load.")
    disc.append(t)
    out["discussion"] = "\n\n".join(disc)

    # ---- section 6: conclusion -----------------------------------------------------------------------------------------
    r50 = f["mAP50"] / b["mAP50"] if b["mAP50"] else None
    verdict = ("clearly improved" if r50 and r50 >= 1.5 else "improved" if r50 and r50 > 1.02 else "did not clearly improve")
    t = (f"Fine-tuning the COCO-pretrained YOLOv8n on only {ds['selected']['train']['images']:,} VisDrone images for {tr['epochs_completed']} "
         f"CPU epochs {verdict} detection on the held-out test-dev set: mAP@0.5 {f3(b['mAP50'])} → {f3(f['mAP50'])}, mAP@0.5:0.95 "
         f"{f3(b['mAP50_95'])} → {f3(f['mAP50_95'])}, recall {f3(b['recall'])} → {f3(f['recall'])} and small-object AP "
         f"{f3(b['AP_small'])} → {f3(f['AP_small'])}, while precision {moved(f['precision'], b['precision'])} "
         f"({f3(b['precision'])} → {f3(f['precision'])})")
    if sp:
        t += (" and the speed stayed the same" if same == "about the same" else f" and the model became {same}")
    t += "."
    if verdict != "did not clearly improve":
        t += (" Adapting the detector to the drone viewpoint is therefore the most important step for small objects, even with little "
              "data and compute.")
    t += (" The absolute small-object scores are still low. The next steps would be training on the full training set on a GPU for "
          "more epochs with mosaic augmentation, a larger input (1024–1280 px) or image tiling (cutting each image into overlapping "
          "crops), and a larger model or an extra high-resolution (P2) detection head.")
    out["conclusion"] = t
    return out
