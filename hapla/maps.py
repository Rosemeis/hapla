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
    op = gzip.open if str(path).endswith(".gz") else open
    try:
        with op(path, "rt", encoding="utf-8") as src:
            data = fastMap(src.read())
    except (EOFError, zlib.error) as err:
        raise OSError(f"Invalid or truncated gzip genetic map: {path}") from err
    return readLines(path) if data is None else data


### Vectorized parse of the common layout (chromosome first, optional plain header, no "#" or blank
### lines, all values valid); returns None otherwise, so readLines decides and reports errors
def fastMap(text):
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
    try:
        names = [line.split(None, 1)[0] for line in body.split("\n")]
        values = np.loadtxt(
            io.StringIO(body), usecols=cols[1:], dtype=np.float64, comments=None, ndmin=2
        )
    except (ValueError, IndexError):
        return None
    bp, cm = values[:, 0], values[:, 1]
    if len(names) != len(values) or not (
        np.isfinite(bp).all() and np.isfinite(cm).all() and (bp >= 1).all() and (cm >= 0).all()
    ):
        return None
    if np.any(bp != np.trunc(bp)):
        return None
    names = np.array(names)
    cut = np.r_[0, np.flatnonzero(names[1:] != names[:-1]) + 1, len(names)]
    blocks = {}
    for beg, stop in zip(cut[:-1], cut[1:]):
        chrom = chromosome(names[beg])
        if not chrom:
            return None
        blocks.setdefault(chrom, []).append(np.arange(beg, stop))
    rows = {chrom: np.concatenate(r) for chrom, r in blocks.items()}
    return checked({chrom: np.column_stack((bp[r], cm[r])) for chrom, r in rows.items()})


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


### Line-by-line parse of every accepted layout, with line-numbered errors
def readLines(path):
    data, cols, names = {}, (0, 1, 2), NAMES
    op = gzip.open if str(path).endswith(".gz") else open
    try:
        with op(path, "rt", encoding="utf-8") as src:
            for n, line in enumerate(src, 1):
                row = line.split()
                if not row:
                    continue
                if not data:
                    hdr = row[1:] if row[0] == "#" else row
                    keys = [
                        s.lower().lstrip("#") if i == 0 else s.lower() for i, s in enumerate(hdr)
                    ]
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
    except (EOFError, zlib.error) as err:
        raise OSError(f"Invalid or truncated gzip genetic map: {path}") from err
    return checked({c: np.asarray(r).reshape(-1, 2) for c, r in data.items()})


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
    x = coordinates(rows, data)[:, 1]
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
