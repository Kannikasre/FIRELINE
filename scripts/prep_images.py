"""Decode the wildfire / nowildfire JPEG tiles once into data/processed/images_96.npz (uint8, 96x96)
with lon/lat parsed from file names, and log truncated files to reports/image_quality.json."""
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "wildfire datasets"


def load(job):
    s, c, _lab, f = job
    truncated = False
    try:
        with Image.open(B / s / c / f) as im:
            im.load()
            a = np.asarray(im.convert("RGB").resize((96, 96), Image.BILINEAR))
    except OSError:                       # truncated JPEG: decode what exists and report it
        truncated = True
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        with Image.open(B / s / c / f) as im:
            a = np.asarray(im.convert("RGB").resize((96, 96), Image.BILINEAR))
    return a, truncated


def main():
    jobs = [(s, c, lab, f) for s in ("train", "valid", "test") for c, lab in (("nowildfire", 0), ("wildfire", 1)) for f in sorted(os.listdir(B / s / c))]
    X, trunc = [], []
    with Pool(8) as pool:
        for n, (job, (a, t)) in enumerate(zip(jobs, pool.imap(load, jobs, chunksize=64))):
            if n % 4000 == 0:
                print(n, "of", len(jobs), flush=True)
            X.append(a)
            if t:
                trunc.append(f"{job[0]}/{job[1]}/{job[3]}")
    y = np.array([j[2] for j in jobs], np.int8)
    split = np.array([j[0] for j in jobs])
    ll = np.array([[float(v) for v in j[3][:-4].split(",")] for j in jobs])
    np.savez(ROOT / "data/processed/images_96.npz", X=np.stack(X), y=y, lon=ll[:, 0], lat=ll[:, 1], split=split)
    counts = {f"{s}/{'wildfire' if k else 'nowildfire'}": int(((split == s) & (y == k)).sum()) for s in ("train", "valid", "test") for k in (0, 1)}
    (ROOT / "reports/image_quality.json").write_text(json.dumps({"images": len(jobs), "truncated_files_decoded_partially": trunc, "counts": counts}, indent=1))
    print(len(jobs), "images cached;", len(trunc), "truncated", flush=True)


if __name__ == "__main__":
    main()
