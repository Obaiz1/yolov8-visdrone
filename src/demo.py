"""Real-time detection demo with the fine-tuned best.pt (boxes, class names, confidences, measured FPS).

  python src/demo.py --source 0 --duration 18                          # live webcam (camera index 0)
  python src/demo.py --source traffic.mp4 --duration 18 --source-label "..."   # video file, replayed at real-time pace
  python src/demo.py --source rtsp://user:pass@ip/stream --duration 18 # IP camera / stream URL
  add --headless on a machine without a display (no preview window)

How the recording stays honest:
  * every saved frame is a real frame that went through the model in this run;
  * the MP4 is written at a constant frame rate using the real wall-clock time of each processed frame
    (a frame is repeated until the next processed frame is ready), so the video lasts as long as the run;
  * for a video FILE, frames are skipped to keep up with real time (like a live stream), never slowed down;
  * the overlay states the source, so a prerecorded video is never presented as a live webcam.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUTPUTS, TRAINING_OUT, now_iso, rel, save_json, sha256_file  # noqa: E402

PALETTE = [(60, 200, 60), (40, 160, 40), (255, 160, 0), (0, 90, 255), (0, 170, 255), (200, 0, 200), (130, 0, 130),
           (255, 0, 120), (0, 215, 255), (255, 60, 60)]  # BGR per VisDrone class


def draw(frame, boxes, confs, clss, names):
    for (x1, y1, x2, y2), c, k in zip(boxes.astype(int), confs, clss.astype(int)):
        col = PALETTE[k % len(PALETTE)]
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        lab = f"{names[k]} {c:.2f}"
        (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 3, y1 - 3)
        cv2.rectangle(frame, (x1, ty - th - 3), (x1 + tw + 4, ty + 2), col, -1)
        cv2.putText(frame, lab, (x1 + 2, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def overlay(frame, lines):
    pad, lh = 10, 26
    h = pad * 2 + lh * len(lines)
    w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)[0][0] for t in lines) + 2 * pad
    roi = frame[0:h, 0:min(w, frame.shape[1])]
    frame[0:h, 0:roi.shape[1]] = (roi * 0.35).astype(np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(frame, t, (pad, pad + lh * (i + 1) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def ffmpeg_exe():
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return shutil.which("ffmpeg")


def probe(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    readable = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        readable += 1
    cap.release()
    info = {"frames_header": n, "frames_decoded": readable, "fps": fps, "width": w, "height": h,
            "duration_s": round(readable / fps, 3) if fps else None}
    exe = ffmpeg_exe()
    if exe:
        out = subprocess.run([exe, "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
        for line in out.splitlines():
            if "Video:" in line:
                info["codec_line"] = line.strip()
            if "Duration:" in line:
                info["container_duration"] = line.strip().split(",")[0].replace("Duration:", "").strip()
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera index (0), video file path, or stream URL")
    ap.add_argument("--weights", default=str(TRAINING_OUT / "weights" / "best.pt"))
    ap.add_argument("--duration", type=float, default=18.0, help="seconds to record (assignment: 15-20)")
    ap.add_argument("--output", default=str(OUTPUTS / "demo" / "Demo_Video.mp4"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=500)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-fps", type=float, default=15.0, help="constant frame rate of the saved MP4")
    ap.add_argument("--max-width", type=int, default=1280, help="frames wider than this are downscaled before saving")
    ap.add_argument("--source-label", default=None, help="text shown on the video describing the source")
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO

    src = int(args.source) if args.source.isdigit() else args.source
    is_file = isinstance(src, str) and Path(src).exists()
    label = args.source_label or (f"Live webcam (camera {src})" if isinstance(src, int) else
                                  f"Video file replayed at real-time pace: {Path(src).name}" if is_file else "Live video stream")
    model = YOLO(args.weights)
    names = model.names
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"could not open source {args.source!r}. For a webcam try --source 1; check camera permissions.")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.stem + "_raw_mp4v.mp4")
    writer, size = None, None
    preview = not args.headless
    # warm-up on the first frame (not recorded) so the first timing is not dominated by initialisation
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("source returned no frames")
    model.predict(frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou, max_det=args.max_det, device=args.device, verbose=False)

    stamps = deque(maxlen=20)
    inf_ms, n_proc, src_idx, ticks = [], 0, 1, 0
    last = None
    t_start = time.perf_counter()
    while True:
        now = time.perf_counter() - t_start
        if now >= args.duration:
            break
        if is_file:  # keep pace with real time: jump to the frame that a live stream would show now
            target = int(now * src_fps)
            while src_idx < target:
                if not cap.grab():
                    break
                src_idx += 1
        ok, frame = cap.read()
        src_idx += 1
        if not ok:
            print("source ended before the requested duration", flush=True)
            break
        r = model.predict(frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou, max_det=args.max_det, device=args.device, verbose=False)[0]
        inf_ms.append(r.speed["inference"])
        b = r.boxes
        frame = draw(frame, b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy(), names)
        t_done = time.perf_counter() - t_start
        stamps.append(t_done)
        fps = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0.0
        frame = overlay(frame, [f"YOLOv8n fine-tuned on VisDrone (best.pt) | conf>={args.conf}",
                                f"FPS {fps:.1f} (measured, end-to-end) | model {r.speed['inference']:.0f} ms | objects {len(b)}",
                                f"Source: {label}", f"t = {t_done:5.1f} s"])
        if frame.shape[1] > args.max_width:
            s = args.max_width / frame.shape[1]
            frame = cv2.resize(frame, (args.max_width, int(round(frame.shape[0] * s / 2) * 2)), interpolation=cv2.INTER_AREA)
        if writer is None:
            size = (frame.shape[1], frame.shape[0])
            writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), args.out_fps, size)
        # constant-frame-rate output from real timestamps: repeat the previous frame until this one exists
        while last is not None and ticks / args.out_fps < t_done:
            writer.write(last)
            ticks += 1
        last = frame
        n_proc += 1
        if preview:
            try:
                cv2.imshow("YOLOv8n VisDrone demo (q to stop)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            except cv2.error:
                preview = False
    end_t = time.perf_counter() - t_start  # real elapsed time of the run (the video covers exactly this span)
    while last is not None and ticks / args.out_fps < end_t:
        writer.write(last)
        ticks += 1
    cap.release()
    if writer is not None:
        writer.release()
    if preview:
        cv2.destroyAllWindows()
    if n_proc == 0:
        raise SystemExit("no frames processed")

    exe = ffmpeg_exe()
    if exe:  # H.264 for wide player compatibility (same frames, same timing)
        subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(tmp_path), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "23", "-movflags", "+faststart", str(out_path)], check=True)
        tmp_path.unlink()
    else:
        tmp_path.replace(out_path)
    info = {
        "recorded_at": now_iso(), "source": label, "source_argument": args.source if not is_file else Path(args.source).name,
        "source_type": "webcam" if isinstance(src, int) else ("video file replayed at real-time pace" if is_file else "stream"),
        "weights": rel(args.weights), "weights_sha256": sha256_file(args.weights),
        "requested_duration_s": args.duration, "wall_clock_s": round(end_t, 2),
        "frames_processed": n_proc, "average_processed_fps": round(n_proc / end_t, 2),
        "mean_model_inference_ms": round(float(np.mean(inf_ms)), 1), "output_fps": args.out_fps,
        "settings": {"imgsz": args.imgsz, "conf": args.conf, "iou": args.iou, "max_det": args.max_det, "device": args.device},
        "output": rel(out_path), "verified_output": probe(out_path),
    }
    save_json(info, out_path.with_name(out_path.stem + "_info.json"))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
