"""Verify every deliverable from the actual files, write SUBMISSION_CHECKLIST.md and build the submission ZIP.

A requirement is PASS only when the evidence file exists AND its content checks out. Missing evidence
is PENDING (not yet produced) or FAIL (produced but wrong). The ZIP is named *_DRAFT when anything
is not PASS.

  python src/verify_submission.py            # checks + checklist + ZIP
  python src/verify_submission.py --no-zip
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import re
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MANIFESTS, METRICS, OUTPUTS, PROJECT_ROOT, SAMPLES, TRAINING_OUT, VISDRONE_TRAIN_NAMES, load_json, now_iso, read_manifest, save_json, sha256_file, tensors_sha256  # noqa: E402

RESULTS: list[dict] = []


def check(item: str, marks: str, status: str, evidence: str, note: str = "") -> None:
    RESULTS.append({"item": item, "component": marks, "status": status, "evidence": evidence, "note": note})


def exists(p: Path) -> bool:
    return p.exists() and p.stat().st_size > 0


_TEXT_SUFFIXES = {".py", ".md", ".txt", ".yaml", ".yml", ".json", ".csv", ".ipynb", ".gitignore"}


def text_files():
    skip = {".git", "runs", "datasets", "models", "__pycache__", ".pytest_cache", "submission", "_build", "smoke_test", "ultralytics_runs"}
    for p in PROJECT_ROOT.rglob("*"):
        if p.is_file() and not (set(p.relative_to(PROJECT_ROOT).parts) & skip) and p.suffix.lower() in _TEXT_SUFFIXES:
            yield p


def binary_parts(p: Path):
    """Raw bytes of a binary file plus what is packed inside it: .gz content, zip members (.pt checkpoints, .docx) and
    deflated PDF streams, so the privacy scan also sees paths that Ultralytics or Word store inside binary files."""
    data = p.read_bytes()
    yield data
    if data[:2] == b"\x1f\x8b":
        yield gzip.decompress(data)
    elif data[:4] == b"PK\x03\x04":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for info in z.infolist():
                yield z.read(info)
    elif data[:5] == b"%PDF-":
        for m in re.finditer(rb"stream\r?\n", data):
            try:
                yield zlib.decompressobj().decompress(data[m.end(): data.find(b"endstream", m.end())])
            except zlib.error:
                pass


_NOT_DELIVERED = {".git", "runs", "datasets", "models", "__pycache__", ".pytest_cache", "submission", "_build", "smoke_test",
                  "ultralytics_runs", ".claude", ".ipynb_checkpoints", "venv", ".venv", "env"}
_NOT_DELIVERED_NAMES = {".env", "kaggle.json", "Thumbs.db", ".DS_Store"}


def deliverable_files() -> list[Path]:
    """The files of the repository: everything git would version (it honours .gitignore, so data, weights downloads, caches
    and secrets such as .env or kaggle.json never reach the ZIP). Without git, a fixed exclusion list is used instead."""
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, encoding="utf-8", check=True).stdout
        files = [PROJECT_ROOT / f for f in out.split("\0") if f]
    except (OSError, subprocess.CalledProcessError):
        files = [p for p in PROJECT_ROOT.rglob("*") if p.is_file()]
    return sorted({p for p in files if p.is_file() and not (set(p.relative_to(PROJECT_ROOT).parts) & _NOT_DELIVERED)
                   and p.name not in _NOT_DELIVERED_NAMES and not p.name.endswith((".zip", ".token", ".tmp", ".pyc"))})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()
    C1, C2, C3, C4, C5 = ("1 Implementation/training/evaluation (2)", "2 Design/preprocessing/reproducibility (2)",
                          "3 Evaluation/graphs/samples (2)", "4 Technical report (2)", "5 Submission completeness (2)")

    # ---------------- data & reproducibility ----------------
    ds_p = OUTPUTS / "dataset_stats.json"
    if exists(ds_p):
        ds = load_json(ds_p)
        hashes = load_json(MANIFESTS / "manifest_hashes.json")["manifests"]
        ok = all(exists(MANIFESTS / f"{s}.txt") for s in ("train", "val", "test"))
        overlap_ok = all(v["same_file_name"] == 0 and v["identical_content_crc32_size"] == 0 for v in ds["official_split_overlap"].values())
        check("Seeded manifests saved; splits disjoint (names + content)", C2, "PASS" if ok and overlap_ok else "FAIL",
              "outputs/manifests/*.txt, outputs/dataset_stats.json",
              f"train {hashes['train']['images']}, val {hashes['val']['images']}, test {hashes['test']['images']} images")
    else:
        check("Seeded manifests saved; splits disjoint", C2, "PENDING", "outputs/dataset_stats.json")
    for p, label in [(PROJECT_ROOT / "config" / "training_config.yaml", "Training configuration file"),
                     (PROJECT_ROOT / "config" / "data.yaml", "Dataset YAML"),
                     (OUTPUTS / "environment.json", "Environment capture (versions, hardware, seed)"),
                     (OUTPUTS / "logs" / "preprocessing_log.txt", "Preprocessing log")]:
        check(label, C2, "PASS" if exists(p) else "PENDING", str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"))

    # ---------------- training ----------------
    ts_p, best = TRAINING_OUT / "training_summary.json", TRAINING_OUT / "weights" / "best.pt"
    if exists(ts_p) and exists(best):
        ts = load_json(ts_p)
        bp = ts["best_pt"]
        sha_ok = sha256_file(best) == bp["sha256"]
        # same network as recorded (metadata-independent fingerprint) ...
        weights_ok = "tensors_sha256" not in bp or tensors_sha256(best) == bp["tensors_sha256"]
        # ... and the evaluated/benchmarked checkpoint is this file (or the same file before its stored paths were redacted)
        same_file = {bp["sha256"], bp.get("sha256_before_path_redaction")}
        used = [load_json(METRICS / "fine_tuned.json")["weights"]["sha256"]] if exists(METRICS / "fine_tuned.json") else []
        used += [load_json(METRICS / "speed_benchmark.json")["models"]["fine_tuned"]["weights_sha256"]] \
            if exists(METRICS / "speed_benchmark.json") else []
        sha_ok = sha_ok and weights_ok and all(u in same_file for u in used)
        try:
            from ultralytics import YOLO

            names = [YOLO(str(best)).names[i] for i in range(10)]
            load_ok = names == VISDRONE_TRAIN_NAMES
        except Exception as e:  # noqa: BLE001
            load_ok, names = False, str(e)
        rows = list(csv.DictReader(open(TRAINING_OUT / "results.csv", encoding="utf-8"))) if exists(TRAINING_OUT / "results.csv") else []
        check("Fine-tuned best.pt exists, loads in a fresh instance (10 VisDrone classes), hash matches", C5,
              "PASS" if (sha_ok and load_ok and not ts["smoke_test"]) else "FAIL", "outputs/training/weights/best.pt",
              f"best epoch {ts['best_epoch']}/{ts['epochs_completed']}, sha256 {ts['best_pt']['sha256'][:12]}…")
        check("Real training log (results.csv, args.yaml) with train/val losses", C1,
              "PASS" if len(rows) == ts["epochs_completed"] and exists(TRAINING_OUT / "args.yaml") else "FAIL",
              "outputs/training/results.csv, outputs/training/args.yaml, outputs/logs/train_log.txt", f"{len(rows)} epochs logged")
    else:
        check("Fine-tuned best.pt", C5, "PENDING", "outputs/training/weights/best.pt", "training not finished")
        check("Real training log", C1, "PENDING", "outputs/training/results.csv")

    # ---------------- evaluations ----------------
    bp, fp = METRICS / "baseline.json", METRICS / "fine_tuned.json"
    if exists(bp) and exists(fp):
        b, f = load_json(bp), load_json(fp)
        manifest = read_manifest(MANIFESTS / "test.txt")
        same = (b["test_set"]["manifest_sha256"] == f["test_set"]["manifest_sha256"] and b["test_set"]["images"] == f["test_set"]["images"]
                == len(manifest) and {k: v for k, v in b["protocol"].items() if k != "classes_filter_at_inference"}
                == {k: v for k, v in f["protocol"].items() if k != "classes_filter_at_inference"})
        not_smoke = not b["smoke_test"] and not f["smoke_test"]
        cross = b["cross_check_vs_cocoeval_matches"]["agree"] and f["cross_check_vs_cocoeval_matches"]["agree"]
        pre = PROJECT_ROOT / "models" / "yolov8n.pt"
        base_untouched = (exists(pre) and sha256_file(pre) == b["weights"]["sha256"]
                          and (not exists(ts_p) or load_json(ts_p)["pretrained_checkpoint"]["sha256"] == b["weights"]["sha256"]))
        check("Both models evaluated on the identical test manifest with the identical protocol", C1,
              "PASS" if same and not_smoke else "FAIL", "outputs/metrics/baseline.json, outputs/metrics/fine_tuned.json",
              f"{len(manifest)} test-dev images, manifest sha256 {b['test_set']['manifest_sha256'][:12]}…")
        check("Baseline = untouched original yolov8n.pt (same checkpoint used to initialise fine-tuning)", C1,
              "PASS" if base_untouched else "FAIL", "baseline.json weights.sha256 vs training_summary.json", b["weights"]["sha256"][:12] + "…")
        check("Precision/recall matcher agrees with COCOeval's own matching (both models)", C2, "PASS" if cross else "FAIL",
              "cross_check_vs_cocoeval_matches in both metric JSONs")
        comp = METRICS / "performance_comparison.csv"
        if exists(comp):
            rows = {r["metric"]: r for r in csv.DictReader(open(comp, encoding="utf-8"))}
            keys = {"Precision (conf>=0.25, IoU>=0.5)": "precision", "Recall (conf>=0.25, IoU>=0.5)": "recall", "mAP@0.5": "mAP50", "mAP@0.5:0.95": "mAP50_95"}
            agree = all(abs(float(rows[k]["baseline_yolov8n_coco"]) - b["metrics"][m]) < 6e-5 and
                        abs(float(rows[k]["fine_tuned_yolov8n_visdrone"]) - f["metrics"][m]) < 6e-5 for k, m in keys.items())
            sp = METRICS / "speed_benchmark.json"
            speed_ok = exists(sp) and any(r.startswith("Inference time") for r in rows) and "PENDING" not in json.dumps(rows)
            check("Comparison table with all six metrics (P, R, mAP50, mAP50-95, ms, FPS); values equal the JSON results", C3,
                  "PASS" if agree and speed_ok else ("PENDING" if agree else "FAIL"), "outputs/metrics/performance_comparison.csv")
        else:
            check("Comparison table", C3, "PENDING", "outputs/metrics/performance_comparison.csv")
        gd = OUTPUTS / "figures" / "performance_comparison_data.csv"
        if exists(gd):
            g = {r["metric"]: r for r in csv.DictReader(open(gd, encoding="utf-8"))}
            gkeys = {"Precision (conf≥0.25)": "precision", "Recall (conf≥0.25)": "recall", "mAP@0.5": "mAP50", "mAP@0.5:0.95": "mAP50_95",
                     "AP_small (0.5:0.95)": "AP_small"}
            g_ok = all(k in g and abs(float(g[k]["baseline"]) - b["metrics"][m]) < 1e-9 and abs(float(g[k]["fine_tuned"]) - f["metrics"][m]) < 1e-9
                       for k, m in gkeys.items())
            check("Performance graph values equal the metric JSONs", C3, "PASS" if g_ok else "FAIL", "outputs/figures/performance_comparison_data.csv")
        ea_p = METRICS / "error_analysis.json"
        if exists(ea_p):
            ea = load_json(ea_p)["models"]
            ea_ok = all(k in ea and ea[k]["reproduces_evaluation_counts"] and
                        (ea[k]["TP"], ea[k]["FP"], ea[k]["FN"]) == (m["metrics"]["TP"], m["metrics"]["FP"], m["metrics"]["FN"])
                        for k, m in (("baseline", b), ("fine_tuned", f)))
            check("False-positive / false-negative analysis with the same matching rule (both models)", C3, "PASS" if ea_ok else "FAIL",
                  "outputs/metrics/error_analysis.json")
        else:
            check("False-positive / false-negative analysis", C3, "PENDING", "outputs/metrics/error_analysis.json")
    else:
        check("Baseline and fine-tuned evaluations", C1, "PENDING", "outputs/metrics/*.json")

    # ---------------- figures & samples ----------------
    figs = ["performance_comparison", "speed_comparison", "confidence_comparison", "training_validation_loss"]
    miss = [x for x in figs if not exists(OUTPUTS / "figures" / f"{x}.png")]
    check("Graphs: performance, speed, confidence, train/val loss (from saved outputs)", C3, "PASS" if not miss else "PENDING",
          "outputs/figures/", "missing: " + ", ".join(miss) if miss else "")
    vs = load_json(MANIFESTS / "visual_samples.json")["samples"] if exists(MANIFESTS / "visual_samples.json") else []
    complete = [s for s in vs if all(exists(SAMPLES / d / f"{Path(s['image']).stem}_{suf}.jpg") for d, suf in
                                     [("ground_truth", "gt"), ("baseline", "baseline"), ("fine_tuned", "fine_tuned"), ("comparisons", "comparison")])]
    check(">= 5 same-image comparisons (GT | baseline | fine-tuned), images chosen before running models", C3,
          "PASS" if len({s['image'] for s in complete}) >= 5 else "PENDING", "outputs/samples/comparisons/", f"{len(complete)} complete sets")

    # ---------------- demo ----------------
    demo, info = OUTPUTS / "demo" / "Demo_Video.mp4", OUTPUTS / "demo" / "Demo_Video_info.json"
    if exists(demo) and exists(info):
        d = load_json(info)
        dur = d["verified_output"].get("duration_s") or 0
        live = d.get("source_type") in ("webcam", "stream")
        check("Demo video 15-20 s of real model output with boxes, labels, confidences, FPS", C5,
              "PASS" if 15 <= dur <= 20.5 else "FAIL", "outputs/demo/Demo_Video.mp4",
              f"{dur:.1f} s, source type: {d.get('source_type')}" + ("" if live else " (prerecorded video replayed in real time)"))
    else:
        check("Demo video 15-20 s (live webcam / camera stream)", C5, "PENDING", "outputs/demo/Demo_Video.mp4",
              "record locally: python src/demo.py --source 0 --duration 18")
    check("Real-time demo code (webcam / video / stream, FPS overlay, headless option)", C5,
          "PASS" if exists(PROJECT_ROOT / "src" / "demo.py") else "FAIL", "src/demo.py")

    # ---------------- report ----------------
    pdf = PROJECT_ROOT / "report" / "Technical_Report.pdf"
    repo = OUTPUTS / "repository.json"
    url = load_json(repo).get("verified_url") if exists(repo) else None
    if exists(pdf):
        from pypdf import PdfReader

        reader = PdfReader(str(pdf))
        n = len(reader.pages)
        txt = " ".join(p.extract_text() or "" for p in reader.pages)
        name_ok = "Obaiz Mehmood" in txt and "F2023376067" in txt
        check("Technical report PDF, 4-6 pages, student name/ID on first page", C4,
              "PASS" if 4 <= n <= 6 and name_ok else "FAIL", "report/Technical_Report.pdf", f"{n} pages")
        check("Verified GitHub link inside the report", C5, "PASS" if url and url in txt.replace("\n", "") else "PENDING",
              "report/Technical_Report.pdf", url or "repository not published yet")
        vals_p = PROJECT_ROOT / "report" / "_build" / "values.json"
        if exists(vals_p) and exists(bp) and exists(fp):
            vals = load_json(vals_p)
            flat = re.sub(r"\s+", "", txt)
            keys_r = ["b_p", "f_p", "b_r", "f_r", "b_map50", "f_map50", "b_map5095", "f_map5095"]
            fresh = all(vals[k] == f"{load_json(bp if k.startswith('b_') else fp)['metrics'][m]:.3f}"
                        for k, m in zip(keys_r, ["precision", "precision", "recall", "recall", "mAP50", "mAP50", "mAP50_95", "mAP50_95"]))
            in_pdf = all(vals[k] in flat for k in keys_r)
            check("Report numbers generated from the current result files and present in the PDF", C4,
                  "PASS" if fresh and in_pdf else "FAIL", "report/_build/values.json",
                  "" if fresh else "report is older than the metric files - rerun build_report.py")
    else:
        check("Technical report PDF", C4, "PENDING", "report/Technical_Report.pdf")

    # ---------------- README, notebook, code ----------------
    rt = PROJECT_ROOT / "README.txt"
    if exists(rt):
        t = rt.read_text(encoding="utf-8").lower()
        need = ["visdrone", "seed", "42", "pip install", "prepare_dataset.py", "train.py", "evaluate.py", "demo.py", "epochs", "learning rate"]
        miss = [k for k in need if k not in t]
        check("README.txt: dataset, preprocessing, environment, libraries, seed, reproduction commands", C5,
              "PASS" if not miss else "FAIL", "README.txt", "missing: " + ", ".join(miss) if miss else "")
    else:
        check("README.txt", C5, "PENDING", "README.txt")
    nbp = PROJECT_ROOT / "YOLOv8_VisDrone_Assignment.ipynb"
    if exists(nbp):
        nb = json.loads(nbp.read_text(encoding="utf-8"))
        codes = [c for c in nb["cells"] if c["cell_type"] == "code"]
        executed = all(c.get("execution_count") for c in codes) and all(c.get("outputs") for c in codes)
        errors = any(o.get("output_type") == "error" for c in codes for o in c.get("outputs", []))
        check("Notebook with numbered cells and retained genuine outputs", C5,
              "PASS" if executed and not errors else "PENDING", "YOLOv8_VisDrone_Assignment.ipynb",
              f"{sum(bool(c.get('execution_count')) for c in codes)}/{len(codes)} code cells executed" + (", has errors" if errors else ""))
    else:
        check("Notebook", C5, "PENDING", "YOLOv8_VisDrone_Assignment.ipynb")
    tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=PROJECT_ROOT, capture_output=True, text=True)
    last = (tests.stdout.strip().splitlines() or ["no output"])[-1]
    check("Unit tests (evaluator + preprocessing)", C2, "PASS" if tests.returncode == 0 else "FAIL", "tests/", last)

    # ---------------- hygiene ----------------
    secret_pat = re.compile(r"(gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|\"key\"\s*:\s*\"[0-9a-f]{32}\")")
    private_pat = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"']+", re.I)
    leaks, private = [], []
    for p in text_files():
        t = p.read_text(encoding="utf-8", errors="ignore")
        leaks += [p] if secret_pat.search(t) else []
        private += [p] if private_pat.search(t) else []
    secret_b, private_b = (re.compile(r.pattern.encode(), r.flags & re.I) for r in (secret_pat, private_pat))
    for p in deliverable_files():  # binary files too, including what is packed inside them (checkpoint metadata, DOCX, PDF)
        if p.suffix.lower() not in _TEXT_SUFFIXES:
            parts = list(binary_parts(p))
            leaks += [p] if any(secret_b.search(b) for b in parts) else []
            private += [p] if any(private_b.search(b) for b in parts) else []
    leaks, private = ([str(p.relative_to(PROJECT_ROOT)).replace("\\", "/") for p in found] for found in (leaks, private))
    scope = "all files, incl. inside .pt/.docx/.gz/.pdf"
    check("No secrets / tokens in project files", C5, "PASS" if not leaks else "FAIL", scope, ", ".join(leaks))
    check("No personal absolute machine paths in project files", C2, "PASS" if not private else "FAIL", scope, ", ".join(private[:6]))
    git_ok = (PROJECT_ROOT / ".git").exists()
    check("Local Git repository prepared", C5, "PASS" if git_ok else "PENDING", ".git/")
    check("Published GitHub repository (verified URL)", C5, "PASS" if url else "PENDING", "outputs/repository.json",
          url or "needs the student's authorisation to create/push the repository")

    # ---------------- write checklist, manifest and ZIP ----------------
    all_pass = all(r["status"] == "PASS" for r in RESULTS)
    lines = ["# Submission checklist (generated by `python src/verify_submission.py`)", "",
             f"Generated: {now_iso()}  ", "A requirement is **PASS** only if the evidence file exists and its content was verified by the script.", "",
             "| # | Requirement | Marks component | Status | Evidence | Note |", "|---|---|---|---|---|---|"]
    for i, r in enumerate(RESULTS, 1):
        lines.append(f"| {i} | {r['item']} | {r['component']} | **{r['status']}** | `{r['evidence']}` | {r['note']} |")
    pend = [r["item"] for r in RESULTS if r["status"] != "PASS"]
    lines += ["", "## Not yet PASS", ""] + ([f"- {p}" for p in pend] if pend else ["- none"])
    (PROJECT_ROOT / "SUBMISSION_CHECKLIST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(f"{r['status']:8s} {r['item']}" for r in RESULTS))

    deliver = deliverable_files()
    manifest = {"generated_at": now_iso(), "all_requirements_pass": all_pass,
                "pending_or_failed": pend,
                "files": {str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
                          for p in sorted(deliver) if p.name != "submission_manifest.json"}}
    save_json(manifest, OUTPUTS / "submission_manifest.json")
    if not args.no_zip:
        out_dir = PROJECT_ROOT / "submission"
        out_dir.mkdir(exist_ok=True)
        for old in out_dir.glob("*.zip"):
            old.unlink()
        name = "F2023376067_Obaiz_Mehmood_CV_Assignment02" + ("" if all_pass else "_DRAFT") + ".zip"
        zip_root = url.rstrip("/").rsplit("/", 1)[-1] if url else PROJECT_ROOT.name  # same folder name as a `git clone`
        with zipfile.ZipFile(out_dir / name, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(set(deliver) | {OUTPUTS / "submission_manifest.json"}):
                z.write(p, Path(zip_root) / p.relative_to(PROJECT_ROOT))
        print(f"\nZIP: submission/{name} ({(out_dir / name).stat().st_size / 1e6:.1f} MB)", "- DRAFT (items pending)" if not all_pass else "")


if __name__ == "__main__":
    main()
