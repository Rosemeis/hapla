"""Shared genetic map validation and linear interpolation."""

__author__ = "Jonas Meisner"

import gzip
import io
import zlib
from array import array
from math import isfinite

import numpy as np


### Match common chromosome prefixes without guessing genome builds
def chromosome(chrom):
    return str(chrom).removeprefix("chr")


NAMES = (
    {"chr", "chrom", "chromosome"},
    {"bp", "pos", "position", "position(bp)"},
    {"cm", "genetic", "genetic_map(cm)", "map(cm)"},
)


### Read cumulative cM, with an optional header and gzip compression
def readMap(path):
    from hapla import struct_cy as cy

    op = gzip.open if str(path).lower().endswith(".gz") else open
    try:
        with op(path, "rb") as src:
            raw = src.read()
    except (EOFError, zlib.error) as err:
        raise OSError(f"Invalid or truncated gzip genetic map: {path}") from err
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    cols, off = _scanHeader(raw)
    data = cy.parseMap(np.frombuffer(raw, np.uint8, offset=off), *cols) if off <= len(raw) else None
    if data is not None:
        return checked(data)
    return _parseLines(io.StringIO(raw.decode("utf-8"), newline=None))


### Scan leading blank, comment, and optional header rows in raw bytes
def _scanHeader(raw):
    cols, pos, n = (0, 1, 2), 0, len(raw)
    while pos < n:
        end = raw.find(b"\n", pos)
        nxt = n if end < 0 else end + 1
        line = raw[pos : n if end < 0 else end]
        cr = line.find(b"\r")
        if cr >= 0:
            if cr + 1 < len(line):
                nxt = pos + cr + 1
            line = line[:cr]
        try:
            row = line.decode("ascii").split()
        except UnicodeDecodeError:
            return cols, pos
        if not row:
            pos = nxt
            continue
        hdr = row[1:] if row[0] == "#" else row
        keys = [s.lower().lstrip("#") if i == 0 else s.lower() for i, s in enumerate(hdr)]
        idx = [[i for i, s in enumerate(keys) if s in group] for group in NAMES]
        if all(len(i) == 1 for i in idx) and (
            not row[0].startswith("#") or (len(hdr) <= 5 and not any(s.endswith(":") for s in hdr))
        ):
            cols = tuple(i[0] for i in idx)
            pos = nxt
            continue
        if row[0].startswith("#"):
            pos = nxt
            continue
        break
    return cols, pos


### Parse standard maps in bulk and leave irregular rows to the line reader
def fastMap(text):
    from hapla import struct_cy as cy

    text = text.rstrip()
    end = text.find("\n")
    first = (text if end < 0 else text[:end]).split()
    if not first or "#" in text or end < 0:
        return None
    keys = [s.lower() for s in first]
    idx = [[i for i, s in enumerate(keys) if s in group] for group in NAMES]
    cols, body = (0, 1, 2), text
    if all(len(i) == 1 for i in idx):
        cols, body = tuple(i[0] for i in idx), text[end + 1 :]
    if cols[0] != 0:
        return None
    raw = body.encode("utf-8")
    data = cy.parseMap(np.frombuffer(raw, np.uint8), *cols, allow_blank=False, allow_comment=False)
    if data is None:
        return None
    return checked(data)


### Each chromosome needs increasing positions and nondecreasing cM
def checked(data):
    if not data:
        raise ValueError("Genetic map is empty")
    for chrom, a in data.items():
        if len(a) < 2 or np.any(np.diff(a[:, 0]) <= 0) or np.any(np.diff(a[:, 1]) < 0):
            raise ValueError(
                f"Map chromosome {chrom} needs increasing positions and nondecreasing cM"
            )
    return data


### Parse map lines with line-numbered errors across every accepted layout
def _parseLines(lines):
    data, cols, names = {}, (0, 1, 2), NAMES
    for n, line in enumerate(lines, 1):
        row = line.split()
        if not row:
            continue
        if not data:
            hdr = row[1:] if row[0] == "#" else row
            keys = [s.lower().lstrip("#") if i == 0 else s.lower() for i, s in enumerate(hdr)]
            idx = [[i for i, s in enumerate(keys) if s in group] for group in names]
            if all(len(i) == 1 for i in idx) and (
                not row[0].startswith("#")
                or (len(hdr) <= 5 and not any(s.endswith(":") for s in hdr))
            ):
                cols = tuple(i[0] for i in idx)
                continue
        if row[0].startswith("#"):
            continue
        try:
            chrom = chromosome(row[cols[0]])
            bp, cm = float(row[cols[1]]), float(row[cols[2]])
            if (
                not chrom
                or not isfinite(bp)
                or not isfinite(cm)
                or bp < 1
                or bp != int(bp)
                or cm < 0
            ):
                raise ValueError
        except (ValueError, IndexError):
            raise ValueError(
                f"Invalid map line {n}. Use chromosome, position in bp, cumulative cM"
            ) from None
        if chrom not in data:
            data[chrom] = array("d")
        data[chrom].extend((bp, cm))
    return checked({c: np.asarray(r).reshape(-1, 2) for c, r in data.items()})


### Line-by-line parse of every accepted layout, with line-numbered errors
def readLines(path):
    op = gzip.open if str(path).lower().endswith(".gz") else open
    try:
        with op(path, "rt", encoding="utf-8-sig") as src:
            return _parseLines(src)
    except (EOFError, zlib.error) as err:
        raise OSError(f"Invalid or truncated gzip genetic map: {path}") from err


### Interpolate window starts, physical midpoints, and ends in Morgans
def coordinates(rows, data):
    out = np.empty((len(rows), 3))
    beg = 0
    while beg < len(rows):
        chrom = chromosome(rows[beg][0])
        end = beg + 1
        while end < len(rows) and chromosome(rows[end][0]) == chrom:
            end += 1
        if chrom not in data:
            raise ValueError(f"Chromosome {chrom} is absent from the genetic map")
        a = data[chrom]
        bp = np.array([(r[1], (r[1] + r[2]) / 2, r[2]) for r in rows[beg:end]])
        if bp.min() < a[0, 0] or bp.max() > a[-1, 0]:
            raise ValueError(
                f"Window coordinates on chromosome {chrom} exceed genetic map coverage"
            )
        out[beg:end] = np.interp(bp, a[:, 0], a[:, 1]) / 100
        beg = end
    return out


### Reset the first transition of each chromosome chain
def distances(rows, regions, data):
    x = np.empty(len(rows), dtype=np.float64)
    beg = 0
    while beg < len(rows):
        chrom = chromosome(rows[beg][0])
        end = beg + 1
        while end < len(rows) and chromosome(rows[end][0]) == chrom:
            end += 1
        if chrom not in data:
            raise ValueError(f"Chromosome {chrom} is absent from the genetic map")
        a = data[chrom]
        lo = min(r[1] for r in rows[beg:end])
        hi = max(r[2] for r in rows[beg:end])
        if lo < a[0, 0] or hi > a[-1, 0]:
            raise ValueError(
                f"Window coordinates on chromosome {chrom} exceed genetic map coverage"
            )
        mid = np.fromiter(
            ((r[1] + r[2]) * 0.5 for r in rows[beg:end]), dtype=np.float64, count=end - beg
        )
        x[beg:end] = np.interp(mid, a[:, 0], a[:, 1]) / 100
        beg = end
    d = np.zeros(len(x))
    for beg, end in regions:
        d[beg + 1 : end] = np.diff(x[beg:end])
    if np.any(d < 0):
        raise ValueError("Window midpoints must be ordered within each chromosome")
    return d


### Convert physical window midpoints into proxy Morgans at a uniform rate
def physicalDistances(rows, regions, rate=1e-8):
    x = np.array([(r[1] + r[2]) / 2 for r in rows], dtype=np.float64) * rate
    d = np.zeros(len(x))
    for beg, end in regions:
        d[beg + 1 : end] = np.diff(x[beg:end])
    if np.any(d < 0):
        raise ValueError("Window midpoints must be ordered within each chromosome")
    return d
