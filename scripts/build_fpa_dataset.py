"""Phase 1: clean FPA-FOD and write data/processed/fpa_fod.csv.gz + reports/data_quality.json."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fireline.data.fpa_fod import clean, load_raw, split  # noqa: E402

d, q = clean(load_raw())
s = split(d)
q["splits"] = {k: {"rows": int(len(v)), "large": int(v.large.sum()), "years": [int(v.year.min()), int(v.year.max())]} for k, v in s.items()}
q["leakage_note"] = "Splits are by discovery year; no record appears in two splits (FOD_ID unique, checked)."
assert d.FOD_ID.is_unique
keep = ["FOD_ID", "year", "doy", "date", "LATITUDE", "LONGITUDE", "STATE", "cause", "owner", "FIRE_SIZE", "hectares", "large"]
(ROOT / "data/processed").mkdir(parents=True, exist_ok=True)
d[keep].to_csv(ROOT / "data/processed/fpa_fod.csv.gz", index=False)
(ROOT / "reports/data_quality.json").write_text(json.dumps(q, indent=2))
print(json.dumps({k: q[k] for k in ("rows_raw", "rows_clean", "dropped_bad_geo", "dropped_nonpositive_size", "year_mismatch_dropped", "large_share", "splits")}, indent=1))
