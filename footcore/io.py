"""Loading pressure recordings into a common (T, H, W) float32 array."""
from __future__ import annotations

import io as _io
import os
import re
from dataclasses import dataclass
from typing import BinaryIO, Union

import numpy as np

PathOrFile = Union[str, os.PathLike, BinaryIO, bytes]


@dataclass
class Recording:
    frames: np.ndarray          # (T, H, W) float32, raw units
    side: str | None            # 'L', 'R' or None
    source: str                 # file name / description
    meta: dict


_SIDE_RE = re.compile(r"(?i)(?:^|[_\-\s])(left|right|l|r)(?:[_\-\s.]|$)")


def infer_side(name: str) -> str | None:
    m = _SIDE_RE.search(os.path.basename(str(name)))
    if not m:
        return None
    return "L" if m.group(1).lower().startswith("l") else "R"


def _frame_sort_key(name: str):
    m = re.search(r"(\d+)$", name)
    return (0, int(m.group(1))) if m else (1, name)


_CELL_RE = re.compile(rb'<c r="([A-Z]+)(\d+)"([^>]*?)(?:/>|>(.*?)</c>)', re.S)
_V_RE = re.compile(rb"<v>([^<]*)</v>")


def _col_index(letters: bytes) -> int:
    n = 0
    for ch in letters:
        n = n * 26 + (ch - 64)
    return n - 1


def _fast_xlsx_frames(src) -> tuple[list[str], list[np.ndarray]] | None:
    """Direct XML parse of numeric cells (≈5-10x faster than openpyxl for many small sheets).
    Returns None if the workbook layout is unexpected (caller falls back to openpyxl)."""
    import zipfile
    try:
        z = zipfile.ZipFile(src)
        wb = z.read("xl/workbook.xml")
        rels = z.read("xl/_rels/workbook.xml.rels")
    except Exception:
        return None
    rid_to_target = {m.group(1).decode(): m.group(2).decode() for m in
                     re.finditer(rb'<Relationship[^>]*Id="([^"]+)"[^>]*Target="([^"]+)"', rels)}
    rid_to_target.update({m.group(2).decode(): m.group(1).decode() for m in
                          re.finditer(rb'<Relationship[^>]*Target="([^"]+)"[^>]*Id="([^"]+)"', rels)})
    sheets = [(m.group(1).decode(), m.group(2).decode()) for m in
              re.finditer(rb'<sheet [^>]*name="([^"]+)"[^>]*r:id="([^"]+)"', wb)]
    if not sheets:
        return None
    names, grids = [], []
    for name, rid in sheets:
        tgt = rid_to_target.get(rid)
        if not tgt:
            return None
        path = tgt.lstrip("/") if tgt.startswith("/") else "xl/" + tgt
        try:
            xml = z.read(path)
        except KeyError:
            return None
        cells = []
        for m in _CELL_RE.finditer(xml):
            attrs, body = m.group(3), m.group(4)
            if body is None or b't="s"' in attrs or b't="str"' in attrs or b't="inlineStr"' in attrs:
                continue
            v = _V_RE.search(body)
            if not v:
                continue
            try:
                cells.append((int(m.group(2)) - 1, _col_index(m.group(1)), float(v.group(1))))
            except ValueError:
                continue
        dim = re.search(rb'<dimension ref="[A-Z]+\d+:([A-Z]+)(\d+)"', xml)
        H = int(dim.group(2)) if dim else 0
        W = _col_index(dim.group(1)) + 1 if dim else 0
        if cells:
            H = max(H, max(c[0] for c in cells) + 1)
            W = max(W, max(c[1] for c in cells) + 1)
        g = np.zeros((H, W), np.float32)
        for r, c, v in cells:
            g[r, c] = v
        names.append(name); grids.append(g)
    return names, grids


def load_excel_frames(src: PathOrFile, name: str | None = None, max_rows: int | None = None) -> Recording:
    """Load the sir-format workbook: one sheet per frame, each sheet an HxW grid.

    - Sheets are ordered by the trailing integer in their name (Frame_0, Frame_1, ...).
    - Some sheets report an inflated used-range (e.g. 1000 rows of blanks): trailing all-empty rows/cols
      are dropped and every frame is cropped/padded to the modal shape.
    - Non-numeric cells are treated as 0.
    """
    src_name = src if isinstance(src, (str, os.PathLike)) else getattr(src, "name", None)
    if isinstance(src, (bytes, bytearray)):
        src = _io.BytesIO(src)
    parsed = _fast_xlsx_frames(src)
    if parsed is None:
        parsed = _openpyxl_frames(src, max_rows)
    names, raw = parsed
    order = sorted(range(len(names)), key=lambda i: _frame_sort_key(names[i]))
    sheet_names = [names[i] for i in order]
    grids, declared = [], []
    for i in order:
        g = raw[i]
        declared.append(g.shape)
        # trim trailing empty rows / cols (inflated used-range)
        if g.size:
            nz_r = np.where(np.abs(g).sum(1) > 0)[0]
            nz_c = np.where(np.abs(g).sum(0) > 0)[0]
            g = g[: (nz_r.max() + 1 if len(nz_r) else 0), : (nz_c.max() + 1 if len(nz_c) else 0)]
        grids.append(g)
    H = max((g.shape[0] for g in grids), default=0)
    W = max((g.shape[1] for g in grids), default=0)
    # true plate size = most common declared sheet size among non-inflated sheets (e.g. 56x56)
    from collections import Counter
    sane = [d for d in declared if 0 < d[0] <= 512 and 0 < d[1] <= 512]
    if sane:
        dh, dw = Counter(sane).most_common(1)[0][0]
        H, W = max(H, dh), max(W, dw)
    if not grids or H == 0 or W == 0:
        raise ValueError("Workbook contains no numeric pressure frames")
    arr = np.zeros((len(grids), H, W), np.float32)
    for i, g in enumerate(grids):
        arr[i, : g.shape[0], : g.shape[1]] = g
    arr = _pad_to_declared(arr, wb_dims=None)
    nm = name or (str(src_name) if src_name else None) or "upload.xlsx"
    return Recording(frames=arr, side=infer_side(nm), source=os.path.basename(str(nm)),
                     meta={"n_sheets": len(sheet_names), "format": "xlsx-frames", "grid_shape": list(arr.shape[1:])})


def _openpyxl_frames(src, max_rows=None):
    import openpyxl
    if hasattr(src, "seek"):
        src.seek(0)
    wb = openpyxl.load_workbook(src, read_only=True, data_only=True)
    names, grids = [], []
    for sn in wb.sheetnames:
        rows = []
        for r in wb[sn].iter_rows(values_only=True):
            rows.append([v if isinstance(v, (int, float)) else 0.0 for v in r])
            if max_rows and len(rows) >= max_rows:
                break
        w = max((len(r) for r in rows), default=0)
        g = np.zeros((len(rows), w), np.float32)
        for i, r in enumerate(rows):
            g[i, :len(r)] = r
        names.append(sn); grids.append(g)
    wb.close()
    return names, grids


def _pad_to_declared(arr: np.ndarray, wb_dims=None) -> np.ndarray:
    # Square plates: pad the shorter axis so a (T, 56, 54)-trimmed array becomes (T, 56, 56) when obvious.
    T, H, W = arr.shape
    S = max(H, W)
    if H != W and S - min(H, W) <= 4:
        out = np.zeros((T, S, S), arr.dtype)
        out[:, :H, :W] = arr
        return out
    return arr


def load_csv_frames(src: PathOrFile, name: str | None = None, grid: tuple[int, int] | None = None) -> Recording:
    """CSV fallback: either stacked HxW blocks separated by blank lines, or one row per frame (H*W values)."""
    if isinstance(src, (bytes, bytearray)):
        text = src.decode("utf-8", "ignore")
    elif hasattr(src, "read"):
        text = src.read()
        text = text.decode("utf-8", "ignore") if isinstance(text, bytes) else text
    else:
        with open(src, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    blocks, cur = [], []
    for line in text.splitlines():
        vals = [v for v in re.split(r"[,;\t ]+", line.strip()) if v]
        try:
            nums = [float(v) for v in vals]
        except ValueError:
            nums = []
        if not nums:
            if cur:
                blocks.append(cur)
                cur = []
            continue
        cur.append(nums)
    if cur:
        blocks.append(cur)
    if len(blocks) > 1:
        arr = np.array([np.array(b, np.float32) for b in blocks], np.float32)
    else:
        rows = np.array(blocks[0], np.float32)
        if grid is None:
            n = int(round(np.sqrt(rows.shape[1])))
            grid = (n, rows.shape[1] // n)
        arr = rows.reshape(len(rows), *grid)
    nm = name or str(src)
    return Recording(frames=arr, side=infer_side(nm), source=os.path.basename(nm), meta={"format": "csv"})


def load_nifti(path: str) -> Recording:
    """CAD WALK NIfTI: data (X, Y, T) -> (T, X, Y)."""
    import nibabel as nib
    img = nib.load(path)
    a = np.asarray(img.dataobj, dtype=np.float32)
    if a.ndim == 2:
        a = a[..., None]
    a = np.transpose(a, (2, 0, 1))
    return Recording(frames=a, side=infer_side(os.path.basename(path).replace("_foot", "")),
                     source=os.path.basename(path), meta={"format": "nifti", "zooms": [float(z) for z in img.header.get_zooms()]})


def load_any(src: PathOrFile, name: str | None = None) -> Recording:
    nm = (name or (src if isinstance(src, str) else getattr(src, "name", "")) or "").lower()
    if nm.endswith((".xlsx", ".xlsm")):
        return load_excel_frames(src, name=name)
    if nm.endswith((".csv", ".txt")):
        return load_csv_frames(src, name=name)
    if nm.endswith((".nii", ".nii.gz")):
        return load_nifti(src)
    if nm.endswith(".npy"):
        a = np.load(src).astype(np.float32)
        return Recording(a, infer_side(nm), os.path.basename(nm), {"format": "npy"})
    raise ValueError(f"Unsupported file type: {nm!r}. Upload .xlsx (one sheet per frame), .csv, .npy or .nii")
