"""
Download datasets for the thesis project:
  - MovieLens ml-latest-small  -> data/movielens/
  - MovieLens ml-1m            -> data/movielens_1m/
  - Amazon Books 5-core sample -> data/amazon_books.jsonl  (first N reviews)

Usage:
  python scripts/download_all_datasets.py
  python scripts/download_all_datasets.py --books_rows 150000
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

ML_SMALL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
ML_1M = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
# 5-core Books reviews (JSON lines, gzip) — classic McAuley / SNAP mirror
BOOKS_GZ = (
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"
    "reviews_Books_5.json.gz"
)


def _download(url: str, timeout: int = 600) -> bytes:
    print(f"Downloading {url} ...")
    r = requests.get(url, timeout=timeout, stream=True)
    r.raise_for_status()
    chunks = []
    total = 0
    for chunk in r.iter_content(chunk_size=1 << 20):
        if chunk:
            chunks.append(chunk)
            total += len(chunk)
            if total % (20 << 20) < (1 << 20):
                print(f"  ... {total / 1e6:.0f} MB")
    data = b"".join(chunks)
    print(f"  downloaded {len(data) / 1e6:.1f} MB")
    return data


def download_movielens_small():
    out = DATA / "movielens"
    out.mkdir(parents=True, exist_ok=True)
    raw = _download(ML_SMALL, timeout=180)
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        for name in zf.namelist():
            if name.endswith(("ratings.csv", "movies.csv", "tags.csv", "links.csv")):
                target = out / Path(name).name
                target.write_bytes(zf.read(name))
                print(f"  wrote {target}")


def download_movielens_1m():
    out = DATA / "movielens_1m"
    out.mkdir(parents=True, exist_ok=True)
    raw = _download(ML_1M, timeout=300)
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        for name in zf.namelist():
            base = Path(name).name
            if base in {"ratings.dat", "movies.dat", "users.dat"}:
                target = out / base
                target.write_bytes(zf.read(name))
                print(f"  wrote {target}")


def download_amazon_books(max_rows: int = 150_000):
    """
    Stream-decompress Books_5 and keep first max_rows JSON records as JSONL.
    Full file is large; we only persist a thesis-sized subset.
    """
    out = DATA / "amazon_books.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Streaming Amazon Books (first {max_rows} reviews)...")
    print(f"  source: {BOOKS_GZ}")
    with requests.get(BOOKS_GZ, stream=True, timeout=600) as r:
        r.raise_for_status()
        # Stream gzip decode
        decompressor = gzip.GzipFile(fileobj=r.raw)
        n = 0
        with open(out, "w", encoding="utf-8") as fout:
            buf = ""
            while n < max_rows:
                block = decompressor.read(1 << 20)
                if not block:
                    break
                buf += block.decode("utf-8", errors="ignore")
                while "\n" in buf and n < max_rows:
                    line, buf = buf.split("\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    # keep only needed fields to shrink disk
                    rec = {
                        "reviewerID": obj.get("reviewerID"),
                        "asin": obj.get("asin"),
                        "overall": obj.get("overall"),
                        "reviewText": (obj.get("reviewText") or "")[:800],
                        "summary": obj.get("summary") or "",
                        "unixReviewTime": obj.get("unixReviewTime", 0),
                    }
                    if not rec["reviewerID"] or not rec["asin"] or rec["overall"] is None:
                        continue
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
                    if n % 20000 == 0:
                        print(f"  wrote {n} reviews...")
    print(f"Done. Saved {n} reviews → {out} ({out.stat().st_size / 1e6:.1f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip_small", action="store_true")
    parser.add_argument("--skip_1m", action="store_true")
    parser.add_argument("--skip_books", action="store_true")
    parser.add_argument("--books_rows", type=int, default=150_000)
    args = parser.parse_args()

    DATA.mkdir(parents=True, exist_ok=True)
    if not args.skip_small:
        download_movielens_small()
    if not args.skip_1m:
        download_movielens_1m()
    if not args.skip_books:
        try:
            download_amazon_books(args.books_rows)
        except Exception as e:
            print(f"[WARN] Amazon Books download failed: {e}")
            print("  You can place reviews manually at data/amazon_books.jsonl")
    print("\nAll download steps finished.")


if __name__ == "__main__":
    main()
