"""Measure inference speed of BOTH models under identical conditions.

Same machine and process, same fixed list of test images (outputs/manifests/speed_benchmark.txt),
images decoded into memory BEFORE timing (no disk IO, no model loading in the timings), batch=1,
imgsz=640, FP32, same device, same NMS settings (conf=0.25, iou=0.7, max_det=500, no class filter).
Both models are warmed up first and measured in alternating rounds (A,B then B,A ...) to spread
any thermal/background effects evenly.

Reported:
  * inference latency = model forward pass only (Ultralytics' 'inference' timer), ms/image
  * FPS (inference) = 1000 / mean inference latency
  * end-to-end latency = preprocess + inference + postprocess (NMS), and its FPS, reported separately

  python src/benchmark_speed.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MANIFESTS, METRICS, TRAINING_OUT, environment_info, load_config, now_iso, read_manifest, rel, resolve_data_root, save_json, sha256_file  # noqa: E402
from evaluate import TEST_FOLDER, get_pretrained  # noqa: E402


def run_once(model, images, ecfg) -> list[dict]:
    out = []
    for img in images:
        r = model.predict(source=img, imgsz=int(ecfg["imgsz"]), conf=float(ecfg["operating_conf"]), iou=float(ecfg["nms_iou"]),
                          max_det=int(ecfg["max_det"]), device=ecfg["device"], batch=1, verbose=False)[0]  # FP32 default
        out.append(dict(r.speed))
    return out


def stats(v: np.ndarray) -> dict:
    return {"mean": float(v.mean()), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "std": float(v.std())}


def main() -> None:
    import cv2
    import torch
    from ultralytics import YOLO

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--fine-tuned-weights", default=str(TRAINING_OUT / "weights" / "best.pt"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    ecfg = cfg["evaluation"]
    root = resolve_data_root(args.data_root, cfg)
    img_dir = next(p for p in [root / "raw" / TEST_FOLDER, *(root / "raw").rglob(TEST_FOLDER)] if (p / "images").is_dir()) / "images"
    names = read_manifest(MANIFESTS / "speed_benchmark.txt")
    images = [cv2.imread(str(img_dir / n)) for n in names]  # decoded once, before any timing
    assert all(im is not None for im in images)
    weights = {"baseline": get_pretrained(cfg), "fine_tuned": Path(args.fine_tuned_weights)}
    models = {k: YOLO(str(v)) for k, v in weights.items()}

    warm = int(ecfg["speed_warmup"])
    for m in models.values():
        run_once(m, images[:warm], ecfg)
    rounds = int(ecfg["speed_rounds"])
    records = {k: [] for k in models}
    order = list(models)
    for r in range(rounds):
        for k in (order if r % 2 == 0 else order[::-1]):
            print(f"  round {r + 1}/{rounds}: {k}", flush=True)
            records[k] += run_once(models[k], images, ecfg)

    result = {"measured_at": now_iso(), "images": len(images), "image_list": rel(MANIFESTS / "speed_benchmark.txt"),
              "rounds": rounds, "warmup_images": warm, "torch_threads": torch.get_num_threads(),
              "settings": {"imgsz": ecfg["imgsz"], "batch": 1, "device": ecfg["device"], "half": ecfg["half"],
                           "conf": ecfg["operating_conf"], "iou": ecfg["nms_iou"], "max_det": ecfg["max_det"]},
              "definition": "inference = model forward pass only; end_to_end = preprocess + inference + postprocess(NMS); "
                            "image decoding and model loading excluded; FPS = 1000 / mean ms",
              "models": {}, "environment": environment_info()}
    for k, recs in records.items():
        inf = np.array([s["inference"] for s in recs])
        pre = np.array([s["preprocess"] for s in recs])
        post = np.array([s["postprocess"] for s in recs])
        e2e = pre + inf + post
        result["models"][k] = {
            "weights": rel(weights[k]), "weights_sha256": sha256_file(weights[k]), "measurements": len(recs),
            "inference_ms": stats(inf), "preprocess_ms": stats(pre), "postprocess_ms": stats(post), "end_to_end_ms": stats(e2e),
            "inference_mean_ms": float(inf.mean()), "fps_inference": float(1000 / inf.mean()),
            "end_to_end_mean_ms": float(e2e.mean()), "fps_end_to_end": float(1000 / e2e.mean()),
        }
        print(f"{k}: inference {inf.mean():.1f} ms (p50 {np.median(inf):.1f}, p95 {np.percentile(inf, 95):.1f}) -> "
              f"{1000 / inf.mean():.1f} FPS | end-to-end {e2e.mean():.1f} ms -> {1000 / e2e.mean():.1f} FPS", flush=True)
    save_json(result, METRICS / "speed_benchmark.json")


if __name__ == "__main__":
    main()
