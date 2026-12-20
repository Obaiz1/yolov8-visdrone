"""Build the technical report (Markdown -> HTML -> PDF, optional DOCX) and the viva notes.

Every number in the report comes from the experiment output files: report/report_template.md contains
placeholders such as {{f_map50}} that are filled from outputs/*.json here. Unknown placeholders raise an error,
so a number can never be typed in by hand.

  python src/build_report.py              # report/Technical_Report.pdf (+ .docx when MS Word is available)
"""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGURES, METRICS, OUTPUTS, PROJECT_ROOT, SAMPLES, SHARED_CLASSES, TRAINING_OUT, load_json, now_iso  # noqa: E402

REPORT = PROJECT_ROOT / "report"
BUILD = REPORT / "_build"


def pct(x, digits=1):
    return "N/A" if x is None else f"{100 * x:.{digits}f}%"


def f3(x):
    return "N/A" if x is None else f"{x:.3f}"


def signed(x, digits=3):
    return "N/A" if x is None else f"{x:+.{digits}f}"


def rel_change(new, old):
    if new is None or old in (None, 0):
        return "N/A"
    return f"{(new - old) / old * 100:+.0f}%"


def times(new, old):
    if new is None or old in (None, 0):
        return "N/A"
    return f"{new / old:.1f}×"


def collect() -> dict:
    v: dict[str, str] = {}
    ds = load_json(OUTPUTS / "dataset_stats.json")
    b, f = load_json(METRICS / "baseline.json"), load_json(METRICS / "fine_tuned.json")
    tr = load_json(TRAINING_OUT / "training_summary.json")
    sel, full = ds["selected"], ds["full_official_annotation_counts"]
    v.update({
        "date": now_iso()[:10],
        "n_train": f"{sel['train']['images']:,}", "n_train_official": f"{full['train']['images']:,}",
        "n_val": f"{sel['val']['images']:,}", "n_test": f"{sel['test']['images']:,}",
        "train_objects": f"{sel['train']['valid_objects_total']:,}", "val_objects": f"{sel['val']['valid_objects_total']:,}",
        "test_objects": f"{sel['test']['valid_objects_total']:,}",
        "train_obj_per_img": f"{sel['train']['objects_per_image']['mean']:.1f}",
        "test_obj_per_img": f"{sel['test']['objects_per_image']['mean']:.1f}",
        "test_max_obj": str(sel["test"]["objects_per_image"]["max"]),
        "train_small_frac": pct(sel["train"]["small_object_fraction_valid"], 0),
        "test_small_frac": pct(sel["test"]["small_object_fraction_valid"], 0),
        "test_eval_objects": f"{b['test_set']['evaluated_gt_objects']:,}",
        "test_ignore_boxes": f"{b['test_set']['ignore_boxes']:,}",
        "crowd_thr": f"{ds['crowded_scene_definition']['threshold_objects']:.0f}",
        "n_crowded": str(ds["crowded_scene_definition"]["num_crowded_images"]),
        "train_val_shared_seq": str(ds["official_split_overlap"]["train-val"]["shared_sequence_ids"]),
        "train_ignored_regions": f"{sel['train']['annotation_rows_by_kind'].get('ignored_region', 0):,}",
        "train_others": f"{sel['train']['annotation_rows_by_kind'].get('others', 0):,}",
        "test_shared_small": f"{sum(sel['test']['shared_class_small_objects'].values()):,}",
    })
    top_size, top_n = max(sel["test"]["image_sizes_top5"].items(), key=lambda kv: kv[1])
    w0 = int(top_size.split("x")[0])
    v.update({"test_top_size": top_size.replace("x", " × "), "test_top_size_n": f"{top_n:,}", "resize_factor": f"{640 / w0:.2f}",
              "px20": f"{20 * 640 / w0:.0f}"})
    for split in ("train", "test"):
        for name, cnt in sel[split]["valid_objects_by_class"].items():
            v[f"{split}_n_{name.replace('-', '_')}"] = f"{cnt:,}"
    # training
    bv = tr["best_val_metrics"]
    v.update({
        "epochs_done": str(tr["epochs_completed"]), "epochs_req": str(tr["epochs_requested"]), "best_epoch": str(tr["best_epoch"]),
        "eff_batch": str(tr["effective_batch_size"]), "accum": str(tr["gradient_accumulation_steps"]),
        "best_val_map50": f3(bv.get("metrics/mAP50(B)")), "best_val_map5095": f3(bv.get("metrics/mAP50-95(B)")),
        "best_pt_sha": tr["best_pt"]["sha256"][:16], "pre_sha": tr["pretrained_checkpoint"]["sha256"][:16],
        "best_pt_mb": f"{tr['best_pt']['bytes'] / 1e6:.1f}",
        "best_pt_note": (f"\nThe absolute paths Ultralytics stores inside the checkpoint were replaced by placeholders; the tensors are "
                         f"unchanged\n(file sha256 before: {tr['best_pt']['sha256_before_path_redaction'][:16]}..., see "
                         f"outputs/training/training_summary.json).")
        if tr["best_pt"].get("sha256_before_path_redaction") not in (None, tr["best_pt"]["sha256"]) else "",
        "close_mosaic": str(tr["final_settings"].get("close_mosaic")), "mosaic_note": tr["mosaic_note"],
        "mosaic_text": (f"off for the whole run (close_mosaic = {tr['final_settings'].get('close_mosaic')} ≥ {tr['epochs_requested']} epochs)"
                        if int(tr["final_settings"].get("close_mosaic") or 0) >= int(tr["epochs_requested"])
                        else f"on, except the last {tr['final_settings'].get('close_mosaic')} epochs"),
        "lrf": str(tr["final_settings"].get("lrf")), "warmup": str(tr["final_settings"].get("warmup_epochs")),
        "wd": str(tr["final_settings"].get("weight_decay")),
    })
    timing = OUTPUTS / "logs" / "train_timing.txt"
    if timing.exists():
        lines = timing.read_text(encoding="utf-8-sig").split()
        try:
            from datetime import datetime

            s = datetime.fromisoformat(lines[lines.index("START") + 1])
            e = datetime.fromisoformat(lines[lines.index("END") + 1])
            v["train_minutes"] = f"{(e - s).total_seconds() / 60:.0f}"
        except Exception:  # noqa: BLE001
            v["train_minutes"] = str(tr["wall_time_minutes_this_session"])
    else:
        v["train_minutes"] = str(tr["wall_time_minutes_this_session"])
    env = tr["environment"]
    v.update({"cpu": env.get("processor", "CPU"), "py": env["python"], "torch": env["packages"]["torch"],
              "ultra": env["packages"]["ultralytics"], "os": env["platform"].split("-")[0] + " " + env["platform"].split("-")[1],
              "threads": str(env.get("torch_threads"))})
    # metrics
    for p, m in (("b", b), ("f", f)):
        mm = m["metrics"]
        v.update({
            f"{p}_p": f3(mm["precision"]), f"{p}_r": f3(mm["recall"]), f"{p}_f1": f3(mm["f1"]),
            f"{p}_map50": f3(mm["mAP50"]), f"{p}_map5095": f3(mm["mAP50_95"]), f"{p}_map75": f3(mm["mAP75"]),
            f"{p}_aps": f3(mm["AP_small"]), f"{p}_ap50s": f3(mm["AP50_small"]), f"{p}_apm": f3(mm["AP_medium"]),
            f"{p}_apl": f3(mm["AP_large"]), f"{p}_rs": f3(mm["small_object_recall"]),
            f"{p}_tp": f"{mm['TP']:,}", f"{p}_fp": f"{mm['FP']:,}", f"{p}_fn": f"{mm['FN']:,}",
            f"{p}_c_map50": f3(m["crowded_scenes"]["coco_eval"]["mAP50"]), f"{p}_c_p": f3(m["crowded_scenes"]["operating_point"]["precision"]),
            f"{p}_c_r": f3(m["crowded_scenes"]["operating_point"]["recall"]), f"{p}_c_fp": f"{m['crowded_scenes']['operating_point']['FP']:,}",
            f"{p}_o_map50": f3(m["non_crowded_scenes"]["coco_eval"]["mAP50"]), f"{p}_o_p": f3(m["non_crowded_scenes"]["operating_point"]["precision"]),
            f"{p}_o_r": f3(m["non_crowded_scenes"]["operating_point"]["recall"]),
            f"{p}_smallgt": f"{m['operating_point_all']['small_objects_GT']:,}", f"{p}_smallhit": f"{m['operating_point_all']['small_objects_detected']:,}",
            f"{p}_ndet": f"{m['detections_conf_ge_ap_threshold']:,}", f"{p}_merged": f"{m['shared_nms_removed_boxes']:,}",
            f"{p}_cross": "agree" if m["cross_check_vs_cocoeval_matches"]["agree"] else "DISAGREE",
        })
        for c in SHARED_CLASSES:
            pc = m["coco_eval_all"]["per_class"][c]
            op = m["operating_point_all"]["per_class"][c]
            v[f"{p}_ap50_{c}"] = f3(pc["AP50"])
            v[f"{p}_ap_{c}"] = f3(pc["AP50_95"])
            v[f"{p}_r_{c}"] = f3(op["recall"])
            v[f"{p}_p_{c}"] = f3(op["precision"])
            v[f"gt_{c}"] = f"{op['GT']:,}"
    bm, fm = b["metrics"], f["metrics"]
    for key, short in [("precision", "p"), ("recall", "r"), ("mAP50", "map50"), ("mAP50_95", "map5095"), ("AP_small", "aps"),
                       ("AP50_small", "ap50s"), ("small_object_recall", "rs"), ("f1", "f1")]:
        v[f"d_{short}"] = signed(None if bm[key] is None or fm[key] is None else fm[key] - bm[key])
        v[f"x_{short}"] = times(fm[key], bm[key])
    v["d_fp"] = f"{fm['FP'] - bm['FP']:+,}"
    v["d_tp"] = f"{fm['TP'] - bm['TP']:+,}"
    v["d_fn"] = f"{fm['FN'] - bm['FN']:+,}"
    v["x_c_map50"] = times(f["crowded_scenes"]["coco_eval"]["mAP50"], b["crowded_scenes"]["coco_eval"]["mAP50"])
    v["x_o_map50"] = times(f["non_crowded_scenes"]["coco_eval"]["mAP50"], b["non_crowded_scenes"]["coco_eval"]["mAP50"])
    sp_path = METRICS / "speed_benchmark.json"
    if sp_path.exists():
        sp = load_json(sp_path)
        for p, k in (("b", "baseline"), ("f", "fine_tuned")):
            s = sp["models"][k]
            v.update({f"{p}_ms": f"{s['inference_mean_ms']:.1f}", f"{p}_fps": f"{s['fps_inference']:.1f}",
                      f"{p}_p95": f"{s['inference_ms']['p95']:.1f}", f"{p}_e2e": f"{s['end_to_end_mean_ms']:.1f}",
                      f"{p}_fps_e2e": f"{s['fps_end_to_end']:.1f}", f"{p}_post": f"{s['postprocess_ms']['mean']:.1f}"})
        v["speed_imgs"] = str(sp["images"])
        v["speed_rounds"] = str(sp["rounds"])
        v["speed_threads"] = str(sp["torch_threads"])
    sup = METRICS / "fine_tuned_10class_supplemental.json"
    if sup.exists():
        s = load_json(sup)
        v.update({"f10_map50": f3(s["mAP50"]), "f10_map5095": f3(s["mAP50_95"]), "f10_p": f3(s["precision_mean"]), "f10_r": f3(s["recall_mean"])})
        for c, d in s["per_class_AP50_95"].items():
            v[f"f10_ap_{c.replace('-', '_')}"] = f3(d["AP50_95"])
    smp = SAMPLES / "samples_summary.json"
    if smp.exists():
        rows = load_json(smp)["samples"]
        v["n_samples"] = str(len(rows))
        v["sample_table"] = "\n".join(
            f"| {r['image']} | {r['density_group']} | {r['gt_objects']} | {r['baseline']['TP']}/{r['baseline']['FP']}/{r['baseline']['FN']} | "
            f"{f3(r['baseline']['mean_confidence_TP'])} | {r['fine_tuned']['TP']}/{r['fine_tuned']['FP']}/{r['fine_tuned']['FN']} | "
            f"{f3(r['fine_tuned']['mean_confidence_TP'])} |" for r in rows)
    conf = FIGURES / "confidence_summary.csv"
    if conf.exists():
        with open(conf, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                p = "b" if r["model"] == "baseline" else "f"
                v[f"{p}_conf_{r['outcome'].lower()}_mean"] = f3(float(r["mean_confidence"])) if r["mean_confidence"] else "N/A"
                v[f"{p}_conf_{r['outcome'].lower()}_med"] = f3(float(r["median_confidence"])) if r["median_confidence"] else "N/A"
                v[f"{p}_conf_{r['outcome'].lower()}_n"] = f"{int(r['count']):,}"
    repo = OUTPUTS / "repository.json"
    v["repo_url"] = load_json(repo)["verified_url"] if repo.exists() and load_json(repo).get("verified_url") else \
        "PENDING — repository not yet published (see STATUS.md)"
    v["repo_link"] = f'<a href="{v["repo_url"]}">{v["repo_url"]}</a>' if v["repo_url"].startswith("https://") else v["repo_url"]
    demo = OUTPUTS / "demo" / "Demo_Video_info.json"
    if demo.exists():
        d = load_json(demo)
        v["demo_text"] = (f"`outputs/demo/Demo_Video.mp4` — {d['verified_output']['duration_s']:.1f} s, source: {d['source']}; "
                          f"{d['frames_processed']} frames processed at {d['average_processed_fps']:.1f} FPS on average (mean model time "
                          f"{d['mean_model_inference_ms']:.0f} ms).")
    else:
        v["demo_text"] = "PENDING — the live demo must be recorded on the student's machine with `python src/demo.py --source 0 --duration 18` (see STATUS.md)."
    # result-dependent sentences (sections 4-6), generated from the same files
    from report_text import narrative, read_results_csv

    data = {"b": b, "f": f, "tr": tr, "ds": ds, "results": read_results_csv(TRAINING_OUT / "results.csv"),
            "ea": load_json(METRICS / "error_analysis.json"), "samples": load_json(SAMPLES / "samples_summary.json")["samples"],
            "speed": load_json(sp_path) if sp_path.exists() else None, "sup": load_json(sup) if sup.exists() else None}
    # small objects per sample image, from the same mapped ground truth that the metrics use
    import gzip

    from common import load_config

    small_px = float(load_config()["evaluation"]["small_area_px"])
    with gzip.open(METRICS / "predictions" / "test_gt_shared_coco.json.gz", "rt", encoding="utf-8") as fh:
        gt = json.load(fh)
    wanted = {r["image"] for r in data["samples"]}
    ids = {im["id"]: im["file_name"] for im in gt["images"] if im["file_name"] in wanted}
    data["sample_small"] = dict.fromkeys(ids.values(), 0)
    for ann in gt["annotations"]:
        if ann["image_id"] in ids and not ann["iscrowd"] and ann["area"] < small_px:
            data["sample_small"][ids[ann["image_id"]]] += 1
    v.update(narrative(data))
    cb, cf = data["_strict"]
    v.update({"b_p05": f3(cb["precision"]), "b_r05": f3(cb["recall"]), "f_p05": f3(cf["precision"]), "f_r05": f3(cf["recall"])})
    for p, k in (("b", "baseline"), ("f", "fine_tuned")):
        e = data["ea"]["models"][k]
        v.update({f"{p}_rec_small": pct(e["recall_by_size"]["small"]), f"{p}_rec_medium": pct(e["recall_by_size"]["medium"]),
                  f"{p}_rec_large": pct(e["recall_by_size"]["large"]),
                  f"{p}_fp_background": pct(e["fp_group_fraction"]["background"], 0),
                  f"{p}_fp_localisation": pct(e["fp_group_fraction"]["poor_localisation"], 0),
                  f"{p}_fp_wrongclass": pct((e["fp_groups"]["wrong_class"] + e["fp_groups"]["wrong_class_poor_box"]) / max(e["FP"], 1), 0),
                  f"{p}_fp_duplicate": pct(e["fp_group_fraction"]["duplicate"], 0)})
    return v


def render(template: str, values: dict) -> str:
    missing = sorted(set(re.findall(r"{{\s*([a-zA-Z0-9_]+)\s*}}", template)) - set(values))
    if missing:
        raise KeyError(f"template placeholders without a value: {missing}")
    return re.sub(r"{{\s*([a-zA-Z0-9_]+)\s*}}", lambda m: str(values[m.group(1)]), template)


CSS = """
@page { size: A4; margin: 14mm 15mm 14mm 15mm; }
body { font-family: 'Segoe UI', Calibri, Arial, sans-serif; font-size: 9.6pt; line-height: 1.33; color: #111; }
h1 { font-size: 15.5pt; margin: 0 0 2px 0; color: #0b2e59; }
h2 { font-size: 11.6pt; margin: 9px 0 3px 0; color: #0b2e59; border-bottom: 1px solid #c9d3e0; padding-bottom: 1px; }
h1, h2, h3 { break-after: avoid; page-break-after: avoid; }
h3 { font-size: 10.2pt; margin: 6px 0 2px 0; color: #0b2e59; }
p { margin: 3px 0 5px 0; text-align: justify; }
ul, ol { margin: 2px 0 5px 0; padding-left: 18px; }
li { margin: 1px 0; }
table { border-collapse: collapse; margin: 4px 0 6px 0; font-size: 8.6pt; width: 100%; page-break-inside: avoid; }
th, td { border: 1px solid #b9c3cf; padding: 2px 5px; text-align: left; vertical-align: top; }
th { background: #e8eef6; }
td.num, th.num { text-align: right; }
img { max-width: 100%; display: block; margin: 3px auto; }
figure { margin: 4px 0 6px 0; page-break-inside: avoid; }
figure.split { page-break-inside: auto; break-inside: auto; }
figure.split img { break-inside: avoid; page-break-inside: avoid; margin: 1px auto; }
figcaption { font-size: 8.4pt; color: #333; text-align: center; margin-top: 1px; }
.meta { font-size: 9.2pt; color: #333; margin-bottom: 6px; }
.small { font-size: 8.4pt; }
code { font-family: Consolas, monospace; font-size: 8.6pt; background: #f3f5f8; padding: 0 2px; }
.pb { page-break-before: always; }
"""


# Document properties of the PDF/DOCX (the title is taken from the report's first heading)
DOC_AUTHOR = "Obaiz Mehmood (F2023376067)"
DOC_SUBJECT = "AI 375 Computer Vision, Assignment 02, University of Management and Technology (UMT)"


def report_title(md_text: str) -> str:
    m = re.search(r"^# (.+)$", md_text, flags=re.M)
    return m.group(1).strip() if m else "Technical Report"


def md_to_html(md_text: str) -> str:
    import html

    import markdown

    body = markdown.markdown(md_text, extensions=["tables", "attr_list", "md_in_html", "sane_lists"])
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(report_title(md_text))}</title>"
            f"<style>{CSS}</style></head><body>{body}</body></html>")


def set_pdf_properties(pdf_path: Path, title: str) -> None:
    """Title/author/subject of the PDF (a browser only writes the title). Page content is copied unchanged."""
    from pypdf import PdfWriter

    w = PdfWriter(clone_from=str(pdf_path))
    w.add_metadata({"/Title": title, "/Author": DOC_AUTHOR, "/Subject": DOC_SUBJECT})
    tmp = pdf_path.with_name(pdf_path.stem + ".tmp.pdf")
    with open(tmp, "wb") as f:
        w.write(f)
    os.replace(tmp, pdf_path)


def set_docx_properties(docx_path: Path, title: str) -> None:
    """Word fills author/'last modified by' from the local Office profile; use the student identity of the submission."""
    import html
    import zipfile

    tmp = docx_path.with_name(docx_path.stem + ".tmp.docx")
    with zipfile.ZipFile(docx_path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "docProps/core.xml":
                xml = data.decode("utf-8")
                for tag, value in (("dc:title", title), ("dc:subject", DOC_SUBJECT), ("dc:creator", DOC_AUTHOR),
                                   ("cp:lastModifiedBy", DOC_AUTHOR)):
                    xml = re.sub(rf"<{tag}>.*?</{tag}>|<{tag}\s*/>", lambda m, t=tag, v=value: f"<{t}>{html.escape(v)}</{t}>", xml, flags=re.S)
                data = xml.encode("utf-8")
            zout.writestr(item, data)
    os.replace(tmp, docx_path)


def find_edge() -> str | None:
    for c in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              shutil.which("msedge"), shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chromium-browser")]:
        if c and Path(c).exists():
            return c
    return None


def html_to_pdf(html_path: Path, pdf_path: Path) -> None:
    exe = find_edge()
    if not exe:
        raise RuntimeError("Edge/Chrome not found - open report/_build/report.html in a browser and print to PDF")
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={profile}",
                        f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()], check=True, capture_output=True, timeout=180)
    if not pdf_path.exists():
        raise RuntimeError("PDF was not produced")


def pdf_pages(pdf_path: Path) -> int:
    from pypdf import PdfReader

    return len(PdfReader(str(pdf_path)).pages)


def html_to_docx(html_path: Path, docx_path: Path) -> bool:
    """Optional editable copy through Microsoft Word (Windows only). Pictures are embedded."""
    if os.name != "nt":
        return False
    ps = f"""
$ErrorActionPreference = 'Stop'
$w = New-Object -ComObject Word.Application; $w.Visible = $false
try {{
  $d = $w.Documents.Open('{html_path.resolve()}')
  foreach ($s in $d.InlineShapes) {{ if ($s.LinkFormat) {{ $s.LinkFormat.SavePictureWithDocument = $true; $s.LinkFormat.BreakLink() }} }}
  $d.SaveAs2('{docx_path.resolve()}', 16); $d.Close()
}} finally {{ $w.Quit() }}
"""
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, capture_output=True, timeout=240)
        return docx_path.exists()
    except Exception as e:  # noqa: BLE001
        print("DOCX export skipped:", type(e).__name__)
        return False


def main() -> None:
    values = collect()
    BUILD.mkdir(parents=True, exist_ok=True)
    md = render((REPORT / "report_template.md").read_text(encoding="utf-8"), values)
    (REPORT / "report_source.md").write_text(md, encoding="utf-8")
    # HTML in report/_build/ references the real figure files (paths relative to the HTML file)
    html_md = md.replace("](../outputs/", "](../../outputs/").replace('src="../outputs/', 'src="../../outputs/')
    html_path = BUILD / "report.html"
    missing_img = [src for src in re.findall(r'src="([^"]+)"', html_md) if not (BUILD / src).resolve().exists()]
    if missing_img:
        raise FileNotFoundError(f"report images not found: {missing_img}")
    html_path.write_text(md_to_html(html_md), encoding="utf-8")
    pdf = REPORT / "Technical_Report.pdf"
    html_to_pdf(html_path, pdf)
    set_pdf_properties(pdf, report_title(md))
    n = pdf_pages(pdf)
    print(f"Technical_Report.pdf: {n} pages", "(OK: 4-6)" if 4 <= n <= 6 else "(OUTSIDE 4-6 PAGES - adjust)")
    if html_to_docx(html_path, REPORT / "Technical_Report.docx"):
        set_docx_properties(REPORT / "Technical_Report.docx", report_title(md))
        print("Technical_Report.docx written (editable copy)")
    for tpl, out in [(REPORT / "viva_template.md", PROJECT_ROOT / "VIVA_PREPARATION.md"),
                     (REPORT / "readme_template.txt", PROJECT_ROOT / "README.txt"),
                     (REPORT / "readme_md_template.md", PROJECT_ROOT / "README.md")]:
        if tpl.exists():
            out.write_text(render(tpl.read_text(encoding="utf-8"), values), encoding="utf-8")
            print(f"{out.name} written from {tpl.name}")
    (BUILD / "values.json").write_text(json.dumps(values, indent=1), encoding="utf-8")
    (BUILD / "page_count.txt").write_text(str(n), encoding="utf-8")


if __name__ == "__main__":
    main()
