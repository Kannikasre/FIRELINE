"""Safe readers for uploaded files. Never executes content; raises IngestError with a readable message."""
from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePosixPath

import numpy as np
import pandas as pd

MAX_UPLOAD_BYTES = 256 * 1024 * 1024
MAX_ARCHIVE_UNCOMPRESSED = 1024 * 1024 * 1024
MAX_ARCHIVE_FILES = 200
TABLE_EXT = {".csv", ".tsv", ".txt", ".json", ".geojson", ".xlsx", ".xlsm", ".tif", ".tiff", ".nc", ".nc4", ".shp"}


class IngestError(ValueError):
    """A problem the user can act on."""


@dataclass
class ReadResult:
    df: pd.DataFrame
    fmt: str
    notes: list[str] = field(default_factory=list)
    encoding: str | None = None
    delimiter: str | None = None


def safe_name(name: str) -> str:
    """Strip directories and unsafe characters from a client-supplied name."""
    base = PurePosixPath(name.replace("\\", "/")).name
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return (base or "upload")[:120]


def safe_member(name: str) -> str | None:
    """Return a normalised archive member path, or None if it escapes the archive or is junk."""
    n = name.replace("\\", "/")
    if n.endswith("/") or n.startswith("/") or re.match(r"^[A-Za-z]:", n):
        return None
    parts = [p for p in n.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts) or parts[0] == "__MACOSX" or parts[-1].startswith("."):
        return None
    return "/".join(safe_name(p) for p in parts)


def decode(raw: bytes) -> tuple[str, str, list[str]]:
    notes: list[str] = []
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8"), "utf-8-sig", notes
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16"), "utf-16", notes
    try:
        return raw.decode("utf-8"), "utf-8", notes
    except UnicodeDecodeError:
        pass
    # Mixed or legacy encodings: cp1252 decodes almost everything; fall back to latin-1 with replacement.
    try:
        text = raw.decode("cp1252")
        notes.append("File is not valid UTF-8; decoded as Windows-1252.")
        return text, "cp1252", notes
    except UnicodeDecodeError:
        notes.append("File is not valid UTF-8 or Windows-1252; decoded as Latin-1, some characters may be wrong.")
        return raw.decode("latin-1"), "latin-1", notes


def sniff_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:50])
    try:
        d = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        if len(sample.splitlines()[0].split(d)) > 1:
            return d
    except csv.Error:
        pass
    first = sample.splitlines()[0] if sample else ""
    counts = {d: first.count(d) for d in ",;\t|"}
    best = max(counts, key=lambda k: counts[k])
    return best if counts[best] > 0 else ","


def _read_text_table(raw: bytes, forced_delim: str | None = None) -> ReadResult:
    if not raw.strip():
        raise IngestError("The file is empty.")
    text, enc, notes = decode(raw)
    delim = forced_delim or sniff_delimiter(text)
    try:
        df = pd.read_csv(io.StringIO(text), sep=delim, engine="python", on_bad_lines="skip",
                         dtype=None, skipinitialspace=True)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        raise IngestError(f"Could not parse the file as delimited text: {e}") from e
    n_lines = max(len(text.splitlines()) - 1, 0)
    if n_lines > len(df):
        notes.append(f"{n_lines - len(df)} malformed line(s) with the wrong number of fields were skipped.")
    if df.shape[1] == 1 and delim != "\t" and not forced_delim:
        notes.append("Only one column was found; the delimiter may be unusual. Check the preview.")
    df.columns = [str(c).strip() for c in df.columns]
    if df.empty or df.shape[1] == 0:
        raise IngestError("The file has a header but no data rows.")
    return ReadResult(df, "delimited", notes, enc, delim)


def _json_to_df(obj: object) -> tuple[pd.DataFrame, str]:
    if isinstance(obj, dict) and obj.get("type") == "FeatureCollection":
        rows = []
        for ft in obj.get("features", []):
            props = dict(ft.get("properties") or {})
            g = ft.get("geometry") or {}
            coords = g.get("coordinates")
            if g.get("type") == "Point" and coords:
                props.setdefault("lon", coords[0])
                props.setdefault("lat", coords[1])
            elif coords:
                flat = np.array(list(_flatten(coords)), dtype=float).reshape(-1, 2)
                props.setdefault("lon", float(flat[:, 0].mean()))
                props.setdefault("lat", float(flat[:, 1].mean()))
            rows.append(props)
        return pd.DataFrame(rows), "geojson"
    if isinstance(obj, list):
        return pd.json_normalize(obj), "json"
    if isinstance(obj, dict):
        for v in obj.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return pd.json_normalize(v), "json"
        try:
            return pd.DataFrame(obj), "json"
        except ValueError:
            return pd.json_normalize(obj), "json"
    raise IngestError("JSON must be a list of records, an object of columns, or a GeoJSON FeatureCollection.")


def _flatten(c):
    if c and isinstance(c[0], (int, float)):
        yield c[:2]
    else:
        for i in c:
            yield from _flatten(i)


def read_bytes(name: str, raw: bytes, delimiter: str | None = None) -> ReadResult:
    """Read one non-archive file into a DataFrame."""
    if len(raw) > MAX_UPLOAD_BYTES:
        raise IngestError(f"File is {len(raw) / 1e6:.0f} MB; the limit is {MAX_UPLOAD_BYTES // 2**20} MB.")
    ext = PurePosixPath(name.lower()).suffix
    if ext in (".csv", ".tsv", ".txt", ""):
        return _read_text_table(raw, delimiter or ("\t" if ext == ".tsv" else None))
    if ext in (".json", ".geojson"):
        try:
            text, enc, notes = decode(raw)
            df, fmt = _json_to_df(json.loads(text))
        except json.JSONDecodeError as e:
            raise IngestError(f"Invalid JSON: {e}") from e
        if df.empty:
            raise IngestError("The JSON contains no records.")
        return ReadResult(df, fmt, notes, enc)
    if ext in (".xlsx", ".xlsm"):
        try:
            df = pd.read_excel(io.BytesIO(raw), engine="openpyxl")
        except Exception as e:
            raise IngestError(f"Could not read the Excel workbook: {e}") from e
        return ReadResult(df, "excel", ["Only the first sheet was read."])
    if ext in (".tif", ".tiff"):
        import tifffile
        try:
            arr = tifffile.imread(io.BytesIO(raw))
        except Exception as e:
            raise IngestError(f"Could not read the GeoTIFF: {e}") from e
        return ReadResult(_raster_to_df(arr), "geotiff", ["First band read as a value grid (row, col, value). Georeferencing is not interpreted."])
    if ext in (".nc", ".nc4"):
        import tempfile

        import h5netcdf
        try:
            with tempfile.NamedTemporaryFile(suffix=".nc") as tf:
                tf.write(raw)
                tf.flush()
                with h5netcdf.File(tf.name, "r") as f:
                    cols = {k: np.asarray(v[...]).ravel() for k, v in f.variables.items() if np.asarray(v[...]).size > 1}
        except Exception as e:
            raise IngestError(f"Could not read the NetCDF file (NetCDF4/HDF5 only): {e}") from e
        n = max(len(v) for v in cols.values()) if cols else 0
        full = {k: v for k, v in cols.items() if len(v) == n}
        if not full:
            raise IngestError("The NetCDF file has no variables of equal length to tabulate.")
        return ReadResult(pd.DataFrame(full), "netcdf", [f"Variables of length {n} were tabulated; others were skipped."])
    raise IngestError(f"Unsupported file type '{ext}'. Supported: CSV, TSV, JSON, GeoJSON, Excel, GeoTIFF, NetCDF, zipped shapefile, ZIP.")


def _raster_to_df(arr: np.ndarray) -> pd.DataFrame:
    a = np.asarray(arr)
    if a.ndim == 3:
        a = a[0] if a.shape[0] < a.shape[-1] else a[..., 0]
    if a.ndim != 2:
        raise IngestError("Raster must be 2-D (or multiband); could not interpret its shape.")
    r, c = np.indices(a.shape)
    return pd.DataFrame({"row": r.ravel(), "col": c.ravel(), "value": a.ravel().astype(float)})


def read_shapefile_zip(members: dict[str, bytes]) -> ReadResult:
    import shapefile
    stems = {m[:-4] for m in members if m.lower().endswith(".shp")}
    if not stems:
        raise IngestError("No .shp file found in the archive.")
    stem = min(stems)
    try:
        r = shapefile.Reader(shp=io.BytesIO(members[stem + ".shp"]),
                             dbf=io.BytesIO(members[stem + ".dbf"]) if stem + ".dbf" in members else None)
    except Exception as e:
        raise IngestError(f"Could not read the shapefile: {e}") from e
    fields = [f[0] for f in r.fields[1:]]
    rows = []
    for sr in r.shapeRecords():
        d = dict(zip(fields, list(sr.record), strict=False))
        pts = sr.shape.points
        if pts:
            a = np.array(pts)
            d.setdefault("lon", float(a[:, 0].mean()))
            d.setdefault("lat", float(a[:, 1].mean()))
        rows.append(d)
    return ReadResult(pd.DataFrame(rows), "shapefile", ["Geometry reduced to centroid (lon, lat)."])


def read_archive(raw: bytes) -> tuple[dict[str, ReadResult], list[str]]:
    """Read every supported table in a ZIP. Returns ({member: result}, warnings). Never writes to disk."""
    warnings: list[str] = []
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as e:
        raise IngestError("The file is not a valid ZIP archive.") from e
    infos = zf.infolist()
    if len(infos) > MAX_ARCHIVE_FILES:
        raise IngestError(f"Archive has {len(infos)} entries; the limit is {MAX_ARCHIVE_FILES}.")
    if sum(i.file_size for i in infos) > MAX_ARCHIVE_UNCOMPRESSED:
        raise IngestError("Archive expands to more than 1 GB; refusing to unpack it.")
    members: dict[str, bytes] = {}
    for i in infos:
        m = safe_member(i.filename)
        if m is None:
            if not i.filename.endswith("/"):
                warnings.append(f"Skipped unsafe or hidden path: {i.filename!r}")
            continue
        if i.file_size > MAX_UPLOAD_BYTES:
            warnings.append(f"Skipped {m}: larger than the per-file limit.")
            continue
        members[m] = zf.read(i)
    out: dict[str, ReadResult] = {}
    if any(m.lower().endswith(".shp") for m in members):
        try:
            out["shapefile"] = read_shapefile_zip(members)
        except IngestError as e:
            warnings.append(str(e))
    for m, data in members.items():
        if PurePosixPath(m.lower()).suffix in TABLE_EXT - {".shp"}:
            try:
                out[m] = read_bytes(m, data)
            except IngestError as e:
                warnings.append(f"{m}: {e}")
        elif PurePosixPath(m.lower()).suffix not in {".dbf", ".shx", ".prj", ".cpg", ".md", ".txt"}:
            warnings.append(f"Ignored {m}: unsupported type.")
    if not out:
        raise IngestError("No readable data files were found in the archive.")
    return out, warnings
