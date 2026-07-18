"""Download MovieLens ml-latest-small into ./data/movielens."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import requests

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "movielens"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} ...")
    r = requests.get(URL, timeout=120)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        for name in zf.namelist():
            if name.endswith(("ratings.csv", "movies.csv", "tags.csv", "links.csv")):
                target = OUT / Path(name).name
                with zf.open(name) as src, open(target, "wb") as dst:
                    dst.write(src.read())
                print(f"  wrote {target}")
    print("Done. For ml-1m, download manually from GroupLens and place .dat files here.")


if __name__ == "__main__":
    main()
