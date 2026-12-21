"""Phase 3 (images): wildfire / no-wildfire classifier on satellite tiles, with controls for location leakage.

Experiments
  1. given split (train / valid / test as supplied)
  2. location-only baseline: gradient boosting on (lon, lat) parsed from file names, same split
  3. tile-grouped split: 0.5-degree cells assigned wholly to train, valid or test, so no test tile has a train neighbour in its own cell
  4. overlap-region test: only tiles in the longitude band where both classes exist
The CNN is a small from-scratch network on 64x64 tiles. Epoch chosen on validation AUC; test scored once.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261221
torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(8)
rng = np.random.default_rng(SEED)
Z = np.load(ROOT / "data/processed/images_96.npz")
X, y, lon, lat, split = Z["X"], Z["y"].astype(np.int64), Z["lon"], Z["lat"], Z["split"]
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
# CPU budget: tiles are resized 96 -> 64 once (area/antialiased) because 96 px took ~14 min per epoch on this machine
X = np.concatenate([torch.nn.functional.interpolate(torch.from_numpy(X[i:i + 2000]).permute(0, 3, 1, 2).float(), size=(64, 64), mode="bilinear", antialias=True)
                    .round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy() for i in range(0, len(X), 2000)])


def boot(yt, p, fn, n=200):
    r = []
    for _ in range(n):
        s = rng.integers(0, len(yt), len(yt))
        if yt[s].min() != yt[s].max():
            r.append(fn(yt[s], p[s]))
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def metrics(yt, p):
    return {"n": int(len(yt)), "wildfire_share": float(yt.mean()), "accuracy": float(accuracy_score(yt, p > 0.5)), "roc_auc": float(roc_auc_score(yt, p)),
            "roc_auc_ci95": boot(yt, p, roc_auc_score), "pr_auc": float(average_precision_score(yt, p)),
            "majority_class_accuracy": float(max(yt.mean(), 1 - yt.mean()))}


def net():
    def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(blk(3, 24), blk(24, 48), blk(48, 96), blk(96, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1))


def tens(ix): return torch.from_numpy(X[ix]).permute(0, 3, 1, 2).float().div(255)


def predict(m, ix):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(ix), 512):
            out.append(torch.sigmoid(m(tens(ix[i:i + 512])).squeeze(1)).numpy())
    return np.concatenate(out)


def train(tr, va, tag):
    m = net(); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=EPOCHS * ((len(tr) + 127) // 128))
    best = (-1, None, 0); lossf = nn.BCEWithLogitsLoss(); hist = []
    for ep in range(EPOCHS):
        m.train(); perm = rng.permutation(tr); t = time.time(); tot = 0
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]; xb = tens(b)
            if rng.random() < .5: xb = xb.flip(3)
            if rng.random() < .5: xb = xb.flip(2)
            xb = torch.rot90(xb, int(rng.integers(0, 4)), (2, 3))
            loss = lossf(m(xb).squeeze(1), torch.from_numpy(y[b]).float())
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
        auc = roc_auc_score(y[va], predict(m, va)); hist.append({"epoch": ep + 1, "train_loss": tot / len(tr), "valid_auc": float(auc)})
        print(f"[{tag}] epoch {ep+1}/{EPOCHS} loss {tot/len(tr):.4f} valid AUC {auc:.4f} ({time.time()-t:.0f}s)", flush=True)
        if auc > best[0]: best = (auc, {k: v.clone() for k, v in m.state_dict().items()}, ep + 1)
    m.load_state_dict(best[1]); return m, best[2], hist


def loc_baseline(tr, va, te):
    h = HistGradientBoostingClassifier(max_iter=300, early_stopping=True, random_state=SEED).fit(np.c_[lon[tr], lat[tr]], y[tr])
    return h.predict_proba(np.c_[lon[te], lat[te]])[:, 1]


OVER = (lon >= -79.7) & (lon <= -73.4)
report = {"seed": SEED, "epochs": EPOCHS, "input": "64x64 RGB tiles (resized from 96), from-scratch CNN", "data": "real satellite tiles; provenance unverified"}

# 1-2 given split
idx = {s: np.where(split == s)[0] for s in ("train", "valid", "test")}
m1, ep1, h1 = train(idx["train"], idx["valid"], "given")
p1 = predict(m1, idx["test"]); pl = loc_baseline(idx["train"], idx["valid"], idx["test"])
te_over = OVER[idx["test"]]
report["given_split"] = {"best_epoch": ep1, "history": h1, "cnn": metrics(y[idx["test"]], p1), "location_only": metrics(y[idx["test"]], pl),
                         "cnn_overlap_region": metrics(y[idx["test"]][te_over], p1[te_over]), "location_only_overlap_region": metrics(y[idx["test"]][te_over], pl[te_over]),
                         "overlap_note": "tiles with -79.7 <= lon <= -73.4, where both classes occur"}
print(json.dumps({k: report["given_split"][k] for k in ("cnn", "location_only", "cnn_overlap_region", "location_only_overlap_region")}, indent=1), flush=True)

# 3 grouped split by 0.5-degree cell
cell = (np.floor(lon * 2).astype(int) * 1000 + np.floor(lat * 2).astype(int))
u = np.unique(cell); rng.shuffle(u); g = {c: ("train" if i < .7 * len(u) else "valid" if i < .85 * len(u) else "test") for i, c in enumerate(u)}
gs = np.array([g[c] for c in cell]); gi = {s: np.where(gs == s)[0] for s in ("train", "valid", "test")}
m2, ep2, h2 = train(gi["train"], gi["valid"], "grouped")
p2 = predict(m2, gi["test"]); pl2 = loc_baseline(gi["train"], gi["valid"], gi["test"])
report["grouped_split"] = {"best_epoch": ep2, "history": h2, "cnn": metrics(y[gi["test"]], p2), "location_only": metrics(y[gi["test"]], pl2),
                           "sizes": {s: int(len(v)) for s, v in gi.items()}}
(ROOT / "reports/models").mkdir(parents=True, exist_ok=True)
(ROOT / "reports/models/image_metrics.json").write_text(json.dumps(report, indent=1))
torch.save(m1.state_dict(), ROOT / "models/tile_cnn_given_split.pt")
print(json.dumps({k: report["grouped_split"][k] for k in ("cnn", "location_only")}, indent=1))
