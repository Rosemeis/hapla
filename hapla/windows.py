"""Bounded variant buffers and chromosome-aware windows."""

__author__ = "Jonas Meisner"

from ctypes import memmove
from time import perf_counter

import numpy as np


### Allocate reusable arrays and keep reader state in one dictionary
def createBuffer(read, ids, chroms, limit, *, sites=None, b_read=16 * 1024**2):
    H = 2 * len(ids)
    row = H + 13
    n = int(limit) // row
    if n < 1:
        raise ValueError("Input buffer cannot hold one variant. Increase --buffer-mb")
    return dict(
        read=read,
        chroms=chroms,
        sites=sites,
        G=np.empty((n, H), np.uint8),
        pos=np.empty(n, np.int64),
        rid=np.empty(n, np.int32),
        miss=np.empty(n, np.uint8),
        chunk=max(1, min(n, int(b_read) // row)),
        beg=0,
        end=0,
        idx=0,
        variants=0,
        time=0.0,
        eof=False,
        peek=None,
    )


### Refill as needed and allow large windows to exceed the routine read block
def fillBuffer(buf, n):
    beg, end = buf["beg"], buf["end"]
    left = end - beg
    if n > len(buf["pos"]):
        raise ValueError("A window exceeds the input buffer. Increase --buffer-mb")
    if left >= n or (buf["eof"] and buf["peek"] is None):
        return left
    keys = ("G", "pos", "rid", "miss")
    if beg and left:
        for key in keys:
            arr = buf[key]
            if left > beg:
                step = arr.strides[0]
                memmove(arr.ctypes.data, arr.ctypes.data + beg * step, left * step)
            else:
                arr[:left] = arr[beg:end]
    if buf["peek"] is not None:
        for key, val in zip(keys, buf["peek"]):
            buf[key][left] = val[0]
        buf["peek"] = None
        left += 1
        buf["variants"] += 1
        if left >= n or buf["eof"]:
            buf["beg"], buf["end"] = 0, left
            return left
    stop = min(len(buf["pos"]), left + max(n - left, buf["chunk"]))
    start = perf_counter()
    m = buf["read"](*(buf[k][left:stop] for k in keys))
    buf["eof"] = m < stop - left
    if buf["sites"] is not None:
        buf["sites"](buf["eof"])
    buf["time"] += perf_counter() - start
    buf["beg"], buf["end"] = 0, left + m
    buf["variants"] += m
    return left + m


### Probe one record past a full buffer to distinguish EOF or boundaries from overflow
def _probeFull(buf):
    if buf["eof"]:
        return None
    if buf["peek"] is not None:
        return buf["peek"]
    H = buf["G"].shape[1]
    peek = (
        np.empty((1, H), np.uint8),
        np.empty(1, np.int64),
        np.empty(1, np.int32),
        np.empty(1, np.uint8),
    )
    start = perf_counter()
    m = buf["read"](*peek)
    buf["time"] += perf_counter() - start
    if m == 0:
        buf["eof"] = True
        if buf["sites"] is not None:
            buf["sites"](True)
        return None
    if buf["sites"] is not None:
        buf["sites"](False)
    buf["peek"] = peek
    return peek


### Advance while retaining overlapping variants for the next window
def advanceBuffer(buf, n):
    if not 0 <= n <= buf["end"] - buf["beg"]:
        raise ValueError("Invalid buffer advance")
    buf["beg"] += n
    buf["idx"] += n


### Find the first chromosome boundary in sorted contig IDs
def chromosomeEnd(buf):
    rid = buf["rid"][buf["beg"] : buf["end"]]
    if not len(rid) or rid[-1] == rid[0]:
        return len(rid)
    return int(np.searchsorted(rid, rid[0], side="right"))


### Slice one job: ((index, chromosome, start, end, size), GT, missing)
def takeWindow(buf, n, *, copy=True):
    beg, end = buf["beg"], buf["beg"] + n
    meta = (
        buf["idx"],
        buf["chroms"][buf["rid"][beg]],
        int(buf["pos"][beg]),
        int(buf["pos"][end - 1]),
        n,
    )
    G = buf["G"][beg:end].copy() if copy else buf["G"][beg:end]
    return meta, G, bool(np.any(buf["miss"][beg:end]))


### Slide fixed SNP windows without crossing chromosome boundaries
def fixedWindows(buf, size, step=None, tail="include"):
    step = size if step is None else step
    covered = 0
    while fillBuffer(buf, size):
        n = chromosomeEnd(buf)
        if n >= size:
            yield takeWindow(buf, size)
            covered = buf["idx"] + size
            advanceBuffer(buf, step)
        else:
            if tail == "include" and buf["idx"] + n > covered:
                yield takeWindow(buf, n)
            advanceBuffer(buf, n)


### Extend each window through its physical endpoint
def physicalWindows(buf, length, *, copy=True):
    while fillBuffer(buf, 1):
        limit = int(buf["pos"][buf["beg"]]) + length
        while True:
            end = chromosomeEnd(buf)
            pos = buf["pos"][buf["beg"] : buf["beg"] + end]
            n = int(np.searchsorted(pos, limit, side="right"))
            if n < end or end < buf["end"] - buf["beg"] or buf["eof"]:
                break
            if buf["end"] - buf["beg"] == len(buf["pos"]):
                nxt = _probeFull(buf)
                if nxt is None:
                    break
                if int(nxt[2][0]) != int(buf["rid"][buf["beg"]]) or int(nxt[1][0]) > limit:
                    break
                raise ValueError("A window exceeds the input buffer. Increase --buffer-mb")
            fillBuffer(buf, buf["end"] - buf["beg"] + 1)
        yield takeWindow(buf, n, copy=copy)
        advanceBuffer(buf, n)


### Bound adaptive search blocks by SNP count and physical or genetic span
def adaptiveWindows(buf, size, length, data=None, cm=None):
    from hapla.maps import chromosome

    prev = None
    while fillBuffer(buf, size):
        beg = buf["beg"]
        n = min(size, chromosomeEnd(buf))
        pos = buf["pos"][beg : beg + n]
        n = int(np.searchsorted(pos, int(pos[0]) + length, side="right"))
        if data is not None:
            chrom = chromosome(buf["chroms"][buf["rid"][beg]])
            if chrom not in data:
                raise ValueError(f"Chromosome {chrom} is absent from the genetic map")
            if chrom != prev:
                # Interpolation otherwise copies the entire strided map for every block
                bp, cm_pos = (np.ascontiguousarray(data[chrom][:, i]) for i in (0, 1))
                prev = chrom
            if pos[0] < bp[0] or pos[n - 1] > bp[-1]:
                raise ValueError(f"Variant coordinates on chromosome {chrom} exceed map coverage")
            x = np.interp(pos[:n], bp, cm_pos)
            n = int(np.searchsorted(x, x[0] + cm, side="right"))
        yield (*takeWindow(buf, n), pos[:n].copy())
        advanceBuffer(buf, n)


### Read strictly increasing, zero-based window starts
def readStarts(pth):
    idx = []
    with open(pth, encoding="utf-8-sig") as src:
        for line in src:
            val = line.split("#", 1)[0].strip()
            if not val:
                continue
            if len(val.split()) != 1:
                raise ValueError("--windows requires one zero-based start index per line")
            try:
                val = int(val)
            except ValueError as err:
                raise ValueError("Window start indices must be integers") from err
            if val < 0 or (idx and val <= idx[-1]):
                raise ValueError("Window start indices must be nonnegative and strictly increasing")
            idx.append(val)
    if not idx or idx[0] != 0:
        raise ValueError("Window start indices must begin at zero")
    return idx


### Apply explicit boundaries and extend the final window to EOF
def predefinedWindows(buf, idx, *, copy=True):
    for i, beg in enumerate(idx):
        if not fillBuffer(buf, 1):
            if i == len(idx) - 1 and beg == buf["idx"]:
                return  # Optional EOF sentinel
            raise ValueError("Window start index exceeds the genotype record count")
        if beg != buf["idx"]:
            raise ValueError("Window start indices do not match the input")
        if i + 1 < len(idx):
            n = idx[i + 1] - beg
            if fillBuffer(buf, n) < n:
                raise ValueError("Window boundary exceeds the genotype record count")
        else:
            while not buf["eof"]:
                if chromosomeEnd(buf) < buf["end"] - buf["beg"]:
                    raise ValueError("A predefined window crosses a chromosome boundary")
                if buf["end"] - buf["beg"] == len(buf["pos"]):
                    nxt = _probeFull(buf)
                    if nxt is None:
                        break
                    if int(nxt[2][0]) != int(buf["rid"][buf["beg"]]):
                        raise ValueError("A predefined window crosses a chromosome boundary")
                    raise ValueError("A window exceeds the input buffer. Increase --buffer-mb")
                fillBuffer(buf, buf["end"] - buf["beg"] + 1)
            n = buf["end"] - buf["beg"]
        if chromosomeEnd(buf) < n:
            raise ValueError("A predefined window crosses a chromosome boundary")
        yield takeWindow(buf, n, copy=copy)
        advanceBuffer(buf, n)
