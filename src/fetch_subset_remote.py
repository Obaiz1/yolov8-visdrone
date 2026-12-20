"""Optional helper for slow connections: extract only the needed files from the OFFICIAL train archive.

The full VisDrone2019-DET-train.zip is 1.55 GB. When it downloads too slowly, this script reads the
archive's central directory with HTTP range requests, selects the training subset with exactly the
same seeded rule as prepare_dataset.py (sorted image/annotation pairs -> random.Random(seed).sample),
and downloads only those images plus ALL annotation files (needed for full-split statistics).
Every extracted file is checked against the CRC32 stored in the archive. Bytes already present in a
partially downloaded <data_root>/zips/VisDrone2019-DET-train.zip are reused.

The result is a partial folder <data_root>/raw/VisDrone2019-DET-train/ with a marker file
.partial_subset.json listing every image/annotation pair in the archive (with CRC32 + size), so
prepare_dataset.py makes the same selection and can still check overlaps with the other splits.

Usage: python src/fetch_subset_remote.py [--data-root PATH] [--workers 48]
"""
from __future__ import annotations

import argparse
import io
import json
import random
import struct
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, now_iso, resolve_data_root  # noqa: E402

FOLDER = "VisDrone2019-DET-train"


class RangeSource:
    """Absolute byte ranges of the remote archive; served from a local partial download when possible."""

    def __init__(self, url: str, size: int, local_prefix: Path | None):
        self.url, self.size = url, size
        self.local = local_prefix if local_prefix and local_prefix.exists() else None
        self.local_len = self.local.stat().st_size if self.local else 0

    def get(self, start: int, end: int, retries: int = 15) -> bytes:  # inclusive end
        if end < self.local_len:
            with open(self.local, "rb") as f:
                f.seek(start)
                return f.read(end - start + 1)
        last = None
        for attempt in range(retries):
            try:
                r = requests.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=(15, 40))
                if r.status_code != 206:
                    raise RuntimeError(f"HTTP {r.status_code}")
                if len(r.content) != end - start + 1:
                    raise RuntimeError(f"short read {len(r.content)}")
                return r.content
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(min(1 + attempt, 8))
        raise RuntimeError(f"range {start}-{end} failed: {last}")

    def get_parallel(self, start: int, end: int, chunk: int, workers: int) -> bytes:
        parts = [(a, min(a + chunk, end + 1) - 1) for a in range(start, end + 1, chunk)]
        with ThreadPoolExecutor(workers) as ex:
            data = list(ex.map(lambda p: self.get(*p), parts))
        return b"".join(data)


class TailFile(io.RawIOBase):
    """Seekable view of the archive in which only the tail [start, size) is held in memory."""

    def __init__(self, data: bytes, start: int, size: int):
        self.data, self.start, self.size, self.pos = data, start, size, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if self.pos < self.start:
            raise OSError("read outside fetched tail")
        a = self.pos - self.start
        b = len(self.data) if n is None or n < 0 else min(len(self.data), a + n)
        self.pos += b - a
        return self.data[a:b]


def central_directory(src: RangeSource, cache: Path, workers: int) -> list[zipfile.ZipInfo]:
    if cache.exists():
        meta = json.loads(cache.with_suffix(".json").read_text())
        data, start = cache.read_bytes(), meta["start"]
    else:
        tail_len = min(src.size, 65536 + 22)
        tail = src.get(src.size - tail_len, src.size - 1)
        i = tail.rfind(b"PK\x05\x06")
        if i < 0:
            raise RuntimeError("end-of-central-directory record not found")
        _, start = struct.unpack("<II", tail[i + 12:i + 20])
        data = src.get_parallel(start, src.size - 1, 128 * 1024, workers)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)
        cache.with_suffix(".json").write_text(json.dumps({"start": start, "size": src.size}))
    return zipfile.ZipFile(TailFile(data, start, src.size)).infolist()


def member_from_buffer(buf: bytes, buf_start: int, info: zipfile.ZipInfo) -> bytes | None:
    """Decode one member whose local header + data lie inside buf (None if not fully inside)."""
    o = info.header_offset - buf_start
    if o < 0 or o + 30 > len(buf) or buf[o:o + 4] != b"PK\x03\x04":
        return None
    n, e = struct.unpack("<HH", buf[o + 26:o + 30])
    a = o + 30 + n + e
    raw = buf[a:a + info.compress_size]
    if len(raw) < info.compress_size:
        return None
    content = raw if info.compress_type == zipfile.ZIP_STORED else zlib.decompressobj(-15).decompress(raw)
    if zlib.crc32(content) != info.CRC or len(content) != info.file_size:
        raise RuntimeError(f"CRC/size mismatch for {info.filename}")
    return content


def fetch_member(src: RangeSource, info: zipfile.ZipInfo) -> tuple[bytes, int]:
    end = min(src.size - 1, info.header_offset + 30 + len(info.filename.encode()) + 1024 + info.compress_size)
    buf = src.get(info.header_offset, end)
    content = member_from_buffer(buf, info.header_offset, info)
    if content is None:
        raise RuntimeError(f"could not decode {info.filename}")
    return content, len(buf) if end >= src.local_len else 0


def save(dest: Path, content: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(dest)


def already_ok(dest: Path, info: zipfile.ZipInfo) -> bool:
    return dest.exists() and dest.stat().st_size == info.file_size and zlib.crc32(dest.read_bytes()) == info.CRC


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed, n_train = int(cfg["seed"]), cfg["data"]["subset"]["train"]
    url, size = cfg["data"]["download_urls"]["train"], int(cfg["data"]["expected_zip_bytes"]["train"])
    root = resolve_data_root(args.data_root, cfg)
    out_dir = root / "raw" / FOLDER
    src = RangeSource(url, size, root / "zips" / f"{FOLDER}.zip")
    print(f"reusing {src.local_len:,} bytes already downloaded", flush=True)

    t0 = time.time()
    infos = central_directory(src, root / "zips" / f"{FOLDER}.central_directory.bin", args.workers)
    imgs = {Path(i.filename).stem: i for i in infos if "/images/" in i.filename and i.filename.lower().endswith((".jpg", ".jpeg", ".png"))}
    anns = {Path(i.filename).stem: i for i in infos if "/annotations/" in i.filename and i.filename.endswith(".txt")}
    pairs = sorted(set(imgs) & set(anns))
    print(f"archive index: {len(imgs)} images, {len(anns)} annotation files, {len(pairs)} pairs ({time.time() - t0:.0f}s)", flush=True)
    rng = random.Random(seed)  # same rule as prepare_dataset.choose_subset (train is drawn first)
    selected = pairs if (n_train is None or n_train >= len(pairs)) else sorted(rng.sample(pairs, n_train))
    print(f"selected {len(selected)} training images with seed {seed}", flush=True)

    # --- all annotation files: one contiguous block, fetched in parallel chunks ---
    todo = [anns[s] for s in pairs if not already_ok(out_dir / "annotations" / Path(anns[s].filename).name, anns[s])]
    if todo:
        lo = min(i.header_offset for i in todo)
        hi = max(i.header_offset + 30 + len(i.filename.encode()) + 1024 + i.compress_size for i in todo)
        hi = min(hi, size - 1)
        print(f"annotation block: {(hi - lo) / 1e6:.1f} MB ({len(todo)} files)", flush=True)
        block = src.get_parallel(lo, hi, 512 * 1024, args.workers)
        for info in todo:
            content = member_from_buffer(block, lo, info)
            if content is None:
                content, _ = fetch_member(src, info)
            save(out_dir / "annotations" / Path(info.filename).name, content)
    print(f"annotations done ({time.time() - t0:.0f}s)", flush=True)

    # --- selected images: one range request each ---
    jobs = [imgs[s] for s in selected if not already_ok(out_dir / "images" / Path(imgs[s].filename).name, imgs[s])]
    fetched, done = 0, 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch_member, src, info): info for info in jobs}
        for f in as_completed(futs):
            content, nbytes = f.result()
            save(out_dir / "images" / Path(futs[f].filename).name, content)
            fetched += nbytes
            done += 1
            if done % 100 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"  images {done}/{len(jobs)}, {fetched / 1e6:.1f} MB fetched, {fetched / 1e6 / el:.2f} MB/s", flush=True)
    marker = {
        "created_at": now_iso(), "source_url": url, "archive_bytes": size,
        "note": "Partial extraction: all annotation files + only the seeded training subset images; CRC32 verified.",
        "seed": seed, "subset_size": len(selected),
        "pairs": {s: {"image": Path(imgs[s].filename).name, "crc32": imgs[s].CRC, "bytes": imgs[s].file_size} for s in pairs},
        "selected": selected,
    }
    (out_dir / ".partial_subset.json").write_text(json.dumps(marker), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
