"""Bun / ponytail as compact blobs instead of the visual hull's "wings".

The close-up goes around the head but never looks from above, so in every horizontal slice the visual hull is the
convex outline of skull and bun: straight wings run from the bun to the sides of the head and from behind the head
looks like it carries a shelf from ear to ear. The outlines are explained just as well by the bun alone.

Here the hair is a layer on the scalp (inside the hull, up to hair_layer_m thick) plus up to `max_blobs` ellipsoids.
Each ellipsoid is fitted to the hair cells of the frames that the head and the layer leave unexplained: it maximises
explained cells - lam * voxels, so volume that explains nothing (the wings) is never kept, while the bun, which shows
in the side and the oblique views, is. The kept blob is the ellipsoid intersected with the hull, so the outline
in the side views stays the person's."""
from __future__ import annotations

import cv2
import numpy as np


def cell_view(R, t, focal, W, H, head_pts, step, mask, hair, body) -> dict:
    """One frame on a grid of cells about one voxel wide at the head's depth: person / hair / body-covered cells."""
    z0 = float(np.median((head_pts @ R.T + t)[:, 2]))
    cs = focal * step / z0
    gw, gh = int(np.ceil(W / cs)), int(np.ceil(H / cs))

    def down(a, thr):
        return cv2.resize(np.asarray(a, np.float32), (gw, gh), interpolation=cv2.INTER_AREA) > thr

    return {"R": R, "t": t, "focal": focal, "W": W, "H": H, "cs": cs, "gw": gw, "gh": gh,
            "person": down(mask, 0.5), "hair": down(hair > 0, 0.3), "body": down(body, 0.5)}


def _cells(P, fr):
    c = P @ fr["R"].T + fr["t"]
    z = np.maximum(c[:, 2], 1e-6)
    cu = np.floor((fr["focal"] * c[:, 0] / z + fr["W"] / 2) / fr["cs"]).astype(np.int64)
    cv_ = np.floor((fr["focal"] * c[:, 1] / z + fr["H"] / 2) / fr["cs"]).astype(np.int64)
    ok = (cu >= 0) & (cu < fr["gw"]) & (cv_ >= 0) & (cv_ < fr["gh"]) & (c[:, 2] > 0.05)
    return cu, cv_, ok


def _incidence(Pc, Pcover, views):
    """Pairs (candidate, cell) for every hair cell of every view not covered by the body or the cover points."""
    rows, cols = [], []
    offset = 0
    for fr in views:
        cu, cv_, ok = _cells(Pcover, fr)
        sc = np.zeros((fr["gh"], fr["gw"]), np.uint8)
        sc[cv_[ok], cu[ok]] = 1
        covered = fr["body"] | (cv2.dilate(sc, np.ones((3, 3), np.uint8)) > 0)
        deficit = fr["person"] & fr["hair"] & ~covered
        cu, cv_, ok = _cells(Pc, fr)
        hit = np.zeros(len(Pc), bool)
        hit[ok] = deficit[cv_[ok], cu[ok]]
        rows.append(np.where(hit)[0])
        cols.append(offset + cv_[hit] * fr["gw"] + cu[hit])
        offset += fr["gw"] * fr["gh"]
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    if not len(rows):
        return rows, cols, 0
    _, cols = np.unique(cols, return_inverse=True)
    return rows, cols.ravel(), int(cols.max()) + 1


def fit_blobs(Pc: np.ndarray, Pcover: np.ndarray, views: list, step: float, plane: tuple, max_blobs: int = 1,
              lam: float = 0.3, max_ratio: float = 2.5, min_share: float = 0.1):
    """Pc: candidate voxel centres (hull above the layer), Pcover: layer + scalp voxel centres, plane: (point, normal)
    of the head's mirror plane. A bun or a ponytail sits on the middle of the head: the blob centre stays on the plane
    (the back cameras are only known to a few millimetres, which alone would pull it to one side), its axes are the
    head's (left-right, up, front-back) and no radius exceeds max_ratio times another.
    Returns (inside (len(Pc),) bool, list of blobs {centre, radii, cells, voxels})."""
    inside = np.zeros(len(Pc), bool)
    blobs = []
    rows, cols, nC = _incidence(Pc, Pcover, views)
    if nC == 0:
        return inside, blobs
    p0, ex = np.asarray(plane[0], float), np.asarray(plane[1], float)
    ex = ex / np.linalg.norm(ex)
    ey = np.array([0.0, 1.0, 0.0]) - ex[1] * ex
    ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    Ax = np.stack([ex, ey, ez])               # rows: head axes
    L = (Pc - p0) @ Ax.T                       # candidates in head coordinates (x = across the plane)
    done = np.zeros(nC, bool)
    for _ in range(max_blobs):
        live = ~done[cols]
        r_, c_ = rows[live], cols[live]
        if not len(r_):
            break
        gain = np.bincount(r_, minlength=len(Pc)).astype(np.float64)
        if gain.sum() == 0:
            break
        w = gain ** 2
        c0 = (L * w[:, None]).sum(0) / w.sum()
        sd0 = np.sqrt((((L - c0) ** 2) * w[:, None]).sum(0) / w.sum())
        x = np.array([c0[1], c0[2], *np.clip(2.0 * sd0, 0.015, 0.06)])  # centre (up, back) on the plane, 3 radii

        def valid(x):
            r = x[2:]
            return r.min() >= step and r.max() <= max_ratio * r.min()

        def score(x):
            ins = ((L[:, 0] / x[2]) ** 2 + ((L[:, 1] - x[0]) / x[3]) ** 2 + ((L[:, 2] - x[1]) / x[4]) ** 2) <= 1.0
            cov = np.count_nonzero(np.bincount(c_[ins[r_]], minlength=nC))
            return cov - lam * np.count_nonzero(ins), cov, ins

        if not valid(x):
            x[2:] = np.clip(x[2:], x[2:].max() / max_ratio, None)
        best, cov, ins = score(x)
        for s in (0.008, 0.004, 0.002, 0.001):
            improved = True
            while improved:
                improved = False
                for k in range(5):
                    for sg in (1, -1):
                        y = x.copy()
                        y[k] += sg * s
                        if not valid(y):
                            continue
                        val, cv, iv = score(y)
                        if val > best + 1e-9:
                            best, cov, ins, x, improved = val, cv, iv, y, True
        if cov < min_share * nC:
            break
        inside |= ins
        done[np.unique(c_[ins[r_]])] = True
        centre = p0 + x[0] * ey + x[1] * ez
        blobs.append({"centre": [round(float(v), 4) for v in centre], "radii": [round(float(v), 4) for v in x[2:]],
                      "cells": int(cov), "cells_total": int(nC), "voxels": int(ins.sum())})
    return inside, blobs
