"""Проверки OBJ-аватара перед импортом в CLO 3D.

    python checks.py avatar.obj --height-cm 167 --unit cm --json report.json

Файл перечитывается с диска собственным разборщиком OBJ/MTL (ничего не берётся из памяти
экспортёра). Ожидаемое соглашение: Y вверх, стопы на Y=0, лицо в +Z, левая сторона = +X.

Каждая проверка — словарь {id, title, value, threshold, status, pass, message}:
    status: "PASS" | "FAIL" | "WARN" | "SKIP"   (WARN и SKIP не валят общий итог)
    pass:   True | False | None

Зависимости: numpy, scipy, Pillow.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

__all__ = ["check_avatar_obj", "parse_obj", "parse_mtl", "format_table", "find_self_intersections",
           "mesh_topology", "UNITS_PER_METRE"]

UNITS_PER_METRE = {"mm": 1000.0, "cm": 100.0, "m": 1.0, "inch": 1.0 / 0.0254, "ft": 1.0 / 0.3048}
HAIR_RE = re.compile(r"hair|волос", re.I)


# --------------------------------------------------------------------------------------
# Чтение OBJ / MTL
# --------------------------------------------------------------------------------------
def parse_obj(path) -> dict:
    """Разбор OBJ. Объект = блок `o` (если `o` в файле нет — блок `g`).

    Многоугольники режутся веером. Возвращает
    {v (N,3), vt (K,2), vn (L,3), mtllibs [..], objects {имя: {faces, uv_faces, vn_faces,
     materials [..], polygons, non_triangles}}} с индексами от нуля в общих массивах файла.
    """
    v, vt, vn, mtllibs = [], [], [], []
    objects: dict[str, dict] = {}
    has_o = False
    current = None

    def start(name):
        nonlocal current
        name = name or "default"
        current = objects.setdefault(name, dict(faces=[], uv_faces=[], vn_faces=[], materials=[],
                                                polygons=0, non_triangles=0, _mat=None))

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            if not raw or raw[0] == "#":
                continue
            line = raw.split()
            if not line:
                continue
            key = line[0]
            if key == "v":
                v.append((float(line[1]), float(line[2]), float(line[3])))
            elif key == "vt":
                vt.append((float(line[1]), float(line[2]) if len(line) > 2 else 0.0))
            elif key == "vn":
                vn.append((float(line[1]), float(line[2]), float(line[3])))
            elif key == "f":
                if current is None:
                    start("default")
                corners = []
                for token in line[1:]:
                    parts = token.split("/")
                    a = int(parts[0])
                    b = int(parts[1]) if len(parts) > 1 and parts[1] else 0
                    c = int(parts[2]) if len(parts) > 2 and parts[2] else 0
                    corners.append((a - 1 if a > 0 else len(v) + a,
                                    (b - 1 if b > 0 else len(vt) + b) if b else -1,
                                    (c - 1 if c > 0 else len(vn) + c) if c else -1))
                current["polygons"] += 1
                if len(corners) != 3:
                    current["non_triangles"] += 1
                for k in range(1, len(corners) - 1):
                    tri = (corners[0], corners[k], corners[k + 1])
                    current["faces"].append([t[0] for t in tri])
                    current["uv_faces"].append([t[1] for t in tri])
                    current["vn_faces"].append([t[2] for t in tri])
            elif key == "o":
                has_o = True
                start(raw.strip()[2:].strip())
            elif key == "g":
                if not has_o:
                    start(raw.strip()[2:].strip())
            elif key == "usemtl":
                if current is None:
                    start("default")
                name = raw.strip()[len("usemtl"):].strip()
                if name not in current["materials"]:
                    current["materials"].append(name)
            elif key == "mtllib":
                mtllibs.append(raw.strip()[len("mtllib"):].strip())
    out = {}
    for name, o in objects.items():
        if not o["faces"]:
            continue
        out[name] = dict(faces=np.asarray(o["faces"], dtype=np.int64),
                         uv_faces=np.asarray(o["uv_faces"], dtype=np.int64),
                         vn_faces=np.asarray(o["vn_faces"], dtype=np.int64),
                         materials=o["materials"], polygons=o["polygons"], non_triangles=o["non_triangles"])
    return dict(v=np.asarray(v, dtype=np.float64).reshape(-1, 3), vt=np.asarray(vt, dtype=np.float64).reshape(-1, 2),
                vn=np.asarray(vn, dtype=np.float64).reshape(-1, 3), mtllibs=mtllibs, objects=out)


def parse_mtl(path) -> dict:
    """{имя материала: {map_Kd: str | None, Kd: [..] | None, d: float | None}}"""
    materials: dict[str, dict] = {}
    current = None
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            key, _, rest = line.partition(" ")
            rest = rest.strip()
            if key == "newmtl":
                current = materials.setdefault(rest, dict(map_Kd=None, Kd=None, d=None))
            elif current is None:
                continue
            elif key == "map_Kd":
                tokens = rest.split()
                # необязательные параметры вида "-s 1 1 1" стоят перед именем файла
                while tokens and tokens[0].startswith("-") and len(tokens) > 1:
                    n = {"-s": 3, "-o": 3, "-t": 3, "-mm": 2}.get(tokens[0], 1)
                    tokens = tokens[1 + n:]
                current["map_Kd"] = " ".join(tokens)
            elif key == "Kd":
                current["Kd"] = [float(x) for x in rest.split()[:3]]
            elif key == "d":
                current["d"] = float(rest.split()[0])
    return materials


# --------------------------------------------------------------------------------------
# Топология
# --------------------------------------------------------------------------------------
def _compact(v: np.ndarray, f: np.ndarray):
    """Оставляет только использованные вершины; возвращает (v, f, число неиспользованных в диапазоне)."""
    used, inverse = np.unique(f.ravel(), return_inverse=True)
    return v[used], np.asarray(inverse).reshape(-1, 3), used


def _weld(v: np.ndarray, f: np.ndarray, tol: float):
    """Склеивает совпадающие по положению вершины (швы развёртки, дубликаты)."""
    q = np.round(v / tol).astype(np.int64)
    _, first, inverse = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    return v[first], inverse[f], len(v) - len(first)


def mesh_topology(v: np.ndarray, f: np.ndarray) -> dict:
    """Замкнутость и многообразность треугольной сетки (индексы уже склеены)."""
    n = len(v)
    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    repeated = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
    degenerate = repeated | (area < 1e-12)  # меньше 1e-6 мм2
    sorted_faces = np.sort(f, axis=1)
    _, counts = np.unique(sorted_faces, axis=0, return_counts=True)
    duplicate_faces = int((counts - 1).sum())

    good = ~repeated
    g = f[good]
    a = np.concatenate([g[:, 0], g[:, 1], g[:, 2]])
    b = np.concatenate([g[:, 1], g[:, 2], g[:, 0]])
    undirected = np.minimum(a, b) * n + np.maximum(a, b)
    uniq, inv, cnt = np.unique(undirected, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).reshape(-1)
    boundary = cnt == 1
    non_manifold = cnt > 2
    directed = a * n + b
    _, dcnt = np.unique(directed, return_counts=True)
    # ребро, пройденное дважды в одну сторону = соседние грани с разным обходом
    inconsistent = int((dcnt > 1).sum())

    # компоненты связности по вершинам
    graph = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n, n))
    n_comp, labels = connected_components(graph, directed=False)
    used = np.zeros(n, dtype=bool)
    used[f.ravel()] = True
    n_comp = int(len(np.unique(labels[used])))

    # петли границы
    be = uniq[boundary]
    ba, bb = be // n, be % n
    if len(be):
        bgraph = coo_matrix((np.ones(len(ba), dtype=np.int8), (ba, bb)), shape=(n, n))
        _, bl = connected_components(bgraph, directed=False)
        boundary_loops = int(len(np.unique(bl[np.unique(np.concatenate([ba, bb]))])))
    else:
        boundary_loops = 0

    # немногообразные вершины: вокруг вершины больше одного «веера» граней
    order = np.argsort(inv, kind="stable")
    sorted_inv = inv[order]
    two = cnt[sorted_inv] == 2
    idx = order[two]
    first, second = idx[0::2], idx[1::2]  # пары полурёбер одного ребра
    m = len(g)
    corner = np.arange(3 * m)  # полуребро k грани i начинается в углу k: индекс = k*m + i
    ca, cb = a[first], b[first]
    # в какой угол грани попадает вершина x на полуребре e: начало -> сам угол, конец -> следующий
    def corner_at(edge_idx, vertex):
        start = a[edge_idx] == vertex
        k = edge_idx // m
        i = edge_idx % m
        return np.where(start, k, (k + 1) % 3) * m + i
    rows = np.concatenate([corner_at(first, ca), corner_at(first, cb)])
    cols = np.concatenate([corner_at(second, ca), corner_at(second, cb)])
    cgraph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(3 * m, 3 * m))
    _, clabel = connected_components(cgraph, directed=False)
    corner_vertex = np.concatenate([g[:, 0], g[:, 1], g[:, 2]])
    fans = np.unique(np.stack([corner_vertex, clabel[corner]], axis=1), axis=0)
    fan_count = np.bincount(fans[:, 0], minlength=n)
    # вершина на границе с одним веером — нормальна; больше одного веера — «бабочка»
    non_manifold_vertices = int((fan_count > 1).sum())

    volume = float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)
    n_edges = len(uniq)
    return dict(vertices=int(used.sum()), faces=int(len(f)), edges=int(n_edges),
                boundary_edges=int(boundary.sum()), boundary_loops=boundary_loops,
                non_manifold_edges=int(non_manifold.sum()), non_manifold_vertices=non_manifold_vertices,
                duplicate_faces=duplicate_faces, degenerate_faces=int(degenerate.sum()),
                inconsistent_winding_edges=inconsistent, components=n_comp,
                euler=int(used.sum() - n_edges + len(f)), volume_m3=volume, area_m2=float(area.sum()),
                unreferenced_vertices=int((~used).sum()))


# --------------------------------------------------------------------------------------
# Самопересечения
# --------------------------------------------------------------------------------------
def _segment_hits_triangle(p, q, a, b, c, eps=1e-6):
    """Отрезок p-q строго протыкает треугольник abc (векторно, по строкам)."""
    d = q - p
    e1 = b - a
    e2 = c - a
    h = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, h)
    scale = np.linalg.norm(d, axis=1) * np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
    ok = np.abs(det) > 1e-9 * np.maximum(scale, 1e-300)
    inv = 1.0 / np.where(ok, det, 1.0)
    s = p - a
    u = np.einsum("ij,ij->i", s, h) * inv
    qv = np.cross(s, e1)
    w = np.einsum("ij,ij->i", d, qv) * inv
    t = np.einsum("ij,ij->i", e2, qv) * inv
    return ok & (u > eps) & (w > eps) & (u + w < 1 - eps) & (t > eps) & (t < 1 - eps)


def find_self_intersections(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Пары (i, j) пересекающихся треугольников без общих вершин. (P,2) int.

    Грубая фаза: KD-деревья по центрам треугольников, отдельные для каждого класса размера,
    затем проверка габаритов. Точная фаза: ребро одного треугольника протыкает другой
    (копланарные наложения не считаются).
    """
    tri = v[f]
    centre = tri.mean(axis=1)
    radius = np.linalg.norm(tri - centre[:, None], axis=2).max(axis=1)
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    # Классы по размеру (октавы радиуса): мелкие треугольники лица и кистей ищут соседей
    # в маленьком шаре, крупные — в большом, поэтому число пар-кандидатов остаётся малым.
    safe = np.maximum(radius, 1e-9)
    octave = np.floor(np.log2(safe / safe.min())).astype(int)
    classes = [np.flatnonzero(octave == c) for c in np.unique(octave)]
    trees = [cKDTree(centre[idx]) for idx in classes]
    reach = [float(radius[idx].max()) for idx in classes]
    found = []
    for i, idx_i in enumerate(classes):
        if len(idx_i) > 1:
            pairs = trees[i].query_pairs(2.0 * reach[i], output_type="ndarray")
            if len(pairs):
                found.append(idx_i[pairs])
        for j in range(i + 1, len(classes)):
            near = trees[i].sparse_distance_matrix(trees[j], reach[i] + reach[j], output_type="coo_matrix")
            if near.nnz:
                found.append(np.stack([idx_i[near.row], classes[j][near.col]], axis=1))
    if not found:
        return np.zeros((0, 2), dtype=np.int64)
    pairs = np.concatenate(found)
    pairs = np.sort(pairs, axis=1)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    pairs = np.unique(pairs, axis=0)
    i, j = pairs[:, 0], pairs[:, 1]
    keep = ((lo[i] <= hi[j]) & (hi[i] >= lo[j])).all(axis=1)
    i, j = i[keep], j[keep]
    shared = (f[i][:, :, None] == f[j][:, None, :]).any(axis=(1, 2))
    i, j = i[~shared], j[~shared]
    if not len(i):
        return np.zeros((0, 2), dtype=np.int64)
    hit = np.zeros(len(i), dtype=bool)
    A, B = tri[i], tri[j]
    for k in range(3):
        hit |= _segment_hits_triangle(A[:, k], A[:, (k + 1) % 3], B[:, 0], B[:, 1], B[:, 2])
        hit |= _segment_hits_triangle(B[:, k], B[:, (k + 1) % 3], A[:, 0], A[:, 1], A[:, 2])
    return np.stack([i[hit], j[hit]], axis=1)


# --------------------------------------------------------------------------------------
# Горизонтальные сечения: контуры ног, торса и рук
# --------------------------------------------------------------------------------------
class _Loop:
    __slots__ = ("seg", "area", "cx", "cz", "xmin", "xmax", "zmin", "zmax", "_dense", "_tree")

    def __init__(self, seg: np.ndarray, sign: float):
        self.seg = seg  # (m, 2, 2): начало и конец в плоскости (x, z)
        p, q = seg[:, 0], seg[:, 1]
        self.area = sign * 0.5 * float((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum())
        length = np.linalg.norm(q - p, axis=1)
        mid = 0.5 * (p + q)
        total = max(float(length.sum()), 1e-12)
        self.cx = float((mid[:, 0] * length).sum() / total)
        self.cz = float((mid[:, 1] * length).sum() / total)
        pts = seg.reshape(-1, 2)
        self.xmin, self.zmin = pts.min(axis=0)
        self.xmax, self.zmax = pts.max(axis=0)
        self._dense = None
        self._tree = None

    def dense(self, step: float) -> np.ndarray:
        if self._dense is None:
            p, q = self.seg[:, 0], self.seg[:, 1]
            count = np.maximum(1, np.ceil(np.linalg.norm(q - p, axis=1) / step).astype(int))
            which = np.repeat(np.arange(len(p)), count)
            offset = np.arange(len(which)) - np.repeat(np.cumsum(count) - count, count)
            t = offset / count[which]
            self._dense = p[which] + (q[which] - p[which]) * t[:, None]
        return self._dense

    def tree(self, step: float) -> cKDTree:
        if self._tree is None:
            self._tree = cKDTree(self.dense(step))
        return self._tree

    def contains(self, point: np.ndarray) -> bool:
        a = self.seg[:, 0] - point
        b = self.seg[:, 1] - point
        angle = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1))
        return abs(angle.sum()) > np.pi  # число оборотов != 0


def _slice_loops(v, f, normal_xz, y, sign, min_area):
    """Контуры сечения плоскостью Y=y. Наружные контуры ориентированы положительно."""
    d = v[:, 1] - y
    d = np.where(d == 0.0, 1e-12, d)
    above = d > 0
    fa = above[f]
    count = fa.sum(axis=1)
    hit = np.flatnonzero((count == 1) | (count == 2))
    if not len(hit):
        return []
    fh = f[hit]
    fah = fa[hit]
    lone_is_above = count[hit] == 1
    lone = np.argmax(fah == lone_is_above[:, None], axis=1)
    rows = np.arange(len(hit))
    a = fh[rows, lone]
    b = fh[rows, (lone + 1) % 3]
    c = fh[rows, (lone + 2) % 3]

    def cut(i, j):
        t = d[i] / (d[i] - d[j])
        return v[i][:, [0, 2]] + (v[j][:, [0, 2]] - v[i][:, [0, 2]]) * t[:, None]

    p, q = cut(a, b), cut(a, c)
    tangent = normal_xz[hit]  # (-nz, nx): направление обхода против часовой для наружной нормали
    flip = ((q - p) * tangent).sum(axis=1) < 0
    seg = np.stack([np.where(flip[:, None], q, p), np.where(flip[:, None], p, q)], axis=1)
    n = len(v)
    k1 = np.minimum(a, b) * n + np.maximum(a, b)
    k2 = np.minimum(a, c) * n + np.maximum(a, c)
    keys, inv = np.unique(np.concatenate([k1, k2]), return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    i1, i2 = inv[:len(hit)], inv[len(hit):]
    graph = coo_matrix((np.ones(len(hit), dtype=np.int8), (i1, i2)), shape=(len(keys), len(keys)))
    n_comp, label = connected_components(graph, directed=False)
    seg_label = label[i1]
    loops = []
    for k in range(n_comp):
        loop = _Loop(seg[seg_label == k], sign)
        if loop.area >= min_area:
            loops.append(loop)
    return loops


def _gap(a: _Loop, b: _Loop, step: float):
    """Зазор между двумя контурами в плоскости сечения, м (0 = касаются или перекрываются)."""
    if a.xmin > b.xmax + 0.25 or b.xmin > a.xmax + 0.25:
        pa = np.array([a.cx, a.cz]); pb = np.array([b.cx, b.cz])
        return float(max(a.xmin - b.xmax, b.xmin - a.xmax)), 0.5 * (pa + pb)
    da = a.dense(step)
    dist, j = b.tree(step).query(da)
    k = int(np.argmin(dist))
    mid = 0.5 * (da[k] + b.dense(step)[j[k]])
    gap = float(dist[k])
    if gap < 0.75 * step or b.contains(da[0]) or a.contains(b.dense(step)[0]):
        return 0.0, mid
    return gap, mid


def _body_sections(v, f, height, volume_sign, step_frac=0.0025, sample_mm=1.0):
    """Профиль зазоров по высоте: между бёдрами и между каждой рукой и корпусом.

    Возвращает словарь с уровнями (доли роста) и зазорами в метрах (nan = контура нет).
    """
    tri = v[f]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal_xz = np.stack([-fn[:, 2], fn[:, 0]], axis=1)
    y0 = float(v[:, 1].min())
    x0 = float(np.median(v[:, 0]))
    s = height / 1.70
    step = sample_mm / 1000.0
    min_area = 0.5e-4 * s * s      # 0.5 см2: отсекает мусор, оставляет пальцы
    core_area = 60e-4 * s * s      # корпус/таз в сечении заведомо больше 60 см2
    straddle = 0.01 * s
    levels = np.arange(0.03, 0.9701, step_frac)
    n = len(levels)
    out = dict(level=levels, thigh=np.full(n, np.nan), arm_l=np.full(n, np.nan), arm_r=np.full(n, np.nan),
               core=np.zeros(n, dtype=bool), legs=np.zeros(n, dtype=bool),
               thigh_mid=np.full((n, 2), np.nan), arm_l_mid=np.full((n, 2), np.nan), arm_r_mid=np.full((n, 2), np.nan),
               arm_l_c=np.full((n, 2), np.nan), arm_r_c=np.full((n, 2), np.nan),
               arm_l_area=np.zeros(n), arm_r_area=np.zeros(n),
               leg_l_c=np.full((n, 2), np.nan), leg_r_c=np.full((n, 2), np.nan), x0=x0)
    for k, lv in enumerate(levels):
        loops = _slice_loops(v, f, normal_xz, y0 + lv * height, volume_sign, min_area)
        if not loops:
            continue
        central = [L for L in loops if L.xmin < x0 - straddle and L.xmax > x0 + straddle and L.area >= core_area]
        core = max(central, key=lambda L: L.area) if central else None
        left = [L for L in loops if L is not core and L.cx > x0]
        right = [L for L in loops if L is not core and L.cx <= x0]
        bodies = {"l": [core], "r": [core]}
        if core is None:
            leg_l = max(left, key=lambda L: L.area) if left else None
            leg_r = max(right, key=lambda L: L.area) if right else None
            if leg_l is not None and leg_r is not None:
                out["legs"][k] = True
                out["thigh"][k], out["thigh_mid"][k] = _gap(leg_l, leg_r, step)
                out["leg_l_c"][k] = (leg_l.cx, leg_l.cz)
                out["leg_r_c"][k] = (leg_r.cx, leg_r.cz)
            left = [L for L in left if L is not leg_l]
            right = [L for L in right if L is not leg_r]
            bodies = {"l": [leg_l], "r": [leg_r]}
        else:
            out["core"][k] = True
            # полости и внутренние детали (глаза, рот) внутри корпуса руками не считаются
            left = [L for L in left if not (L.xmin > core.xmin and L.xmax < core.xmax and core.contains(np.array([L.cx, L.cz])))]
            right = [L for L in right if not (L.xmin > core.xmin and L.xmax < core.xmax and core.contains(np.array([L.cx, L.cz])))]
        for side, arms in (("l", left), ("r", right)):
            base = bodies[side][0]
            if base is None or not arms:
                continue
            best = None
            for arm in arms:
                g, mid = _gap(arm, base, step)
                if best is None or g < best[0]:
                    best = (g, mid)
            biggest = max(arms, key=lambda L: L.area)
            out[f"arm_{side}"][k] = best[0]
            out[f"arm_{side}_mid"][k] = best[1]
            out[f"arm_{side}_c"][k] = (biggest.cx, biggest.cz)
            out[f"arm_{side}_area"][k] = biggest.area
    return out


def _landmarks(sec: dict, height: float, y0: float) -> dict:
    """Уровни шага и подмышек (доли роста) по профилю сечений."""
    lv = sec["level"]
    step = float(lv[1] - lv[0])
    res: dict[str, Any] = dict(crotch_topo=None, crotch_eff=None, crotch_point=None,
                               armpit_l=None, armpit_r=None, armpit_l_point=None, armpit_r_point=None)
    # топологический шаг: самый низкий уровень (>= 0.2 роста), где ноги уже слиты в один контур
    idx = np.flatnonzero((lv >= 0.20) & (lv <= 0.70))
    core = sec["core"]
    for k in idx:
        if core[k] and core[k:k + 4].all():
            res["crotch_topo"] = float(lv[k])
            below = np.flatnonzero(sec["legs"][:k])
            if len(below):
                j = below[-1]
                res["crotch_point"] = [float(sec["thigh_mid"][j, 0]), y0 + float(lv[k]) * height, float(sec["thigh_mid"][j, 1])]
            break
    # эффективный шаг: ниже него бёдра реально разделены зазором >= 1 мм
    top = res["crotch_topo"] if res["crotch_topo"] is not None else 0.70
    sep = np.flatnonzero((lv >= 0.20) & (lv < top) & sec["legs"] & (np.nan_to_num(sec["thigh"], nan=0.0) >= 0.001))
    if len(sep):
        res["crotch_eff"] = float(lv[sep[-1]] + step)
    for side in ("l", "r"):
        gap = np.nan_to_num(sec[f"arm_{side}"], nan=-1.0)
        # выше 0.86 роста отдельными контурами бывают мочки ушей; рука в сечении не меньше 8 см2
        big = sec[f"arm_{side}_area"] >= 8e-4 * (height / 1.70) ** 2
        ok = np.flatnonzero((lv >= 0.45) & (lv <= 0.86) & (gap >= 0.001) & big)
        if len(ok):
            k = ok[-1]
            res[f"armpit_{side}"] = float(lv[k] + step)
            mid = sec[f"arm_{side}_mid"][k]
            res[f"armpit_{side}_point"] = [float(mid[0]), y0 + float(lv[k] + step) * height, float(mid[1])]
    return res


def _gap_at(sec: dict, key: str, level: float) -> float | None:
    """Зазор на уровне (доля роста), м.

    Ниже подмышки/шага отсутствие отдельного контура означает, что части слились: 0.
    None — уровень ниже нижнего конца руки (или вне просмотренного диапазона).
    """
    lv = sec["level"]
    k = int(np.argmin(np.abs(lv - level)))
    if abs(lv[k] - level) > 2 * (lv[1] - lv[0]):
        return None
    g = sec[key][k]
    if not np.isnan(g):
        return float(g)
    present = np.flatnonzero(~np.isnan(sec[key]))
    if len(present) and k > present[0]:
        return 0.0
    return None


# --------------------------------------------------------------------------------------
# Оформление результата
# --------------------------------------------------------------------------------------
def _check(checks: list, cid: str, title: str, value, threshold, ok, message: str, level: str = "error"):
    if ok is None:
        status = "SKIP"
    elif ok:
        status = "PASS"
    else:
        status = "FAIL" if level == "error" else "WARN"
    checks.append(dict(id=cid, title=title, value=value, threshold=threshold, status=status,
                       **{"pass": None if ok is None else bool(ok)}, message=message))


def _r(x, nd=2):
    return None if x is None else round(float(x), nd)


def _short(value, limit=44) -> str:
    if isinstance(value, float):
        text = f"{value:.4g}"
    elif isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    else:
        text = str(value)
    return text if len(text) <= limit else text[:limit - 1] + "…"


def format_table(report: dict) -> str:
    rows = [("", "проверка", "значение", "порог", "пояснение")]
    for c in report["checks"]:
        rows.append((c["status"], c["id"], "—" if c["value"] is None else _short(c["value"]),
                     "—" if c["threshold"] is None else _short(c["threshold"], 30), c["message"]))
    widths = [max(len(r[k]) for r in rows) for k in range(4)]
    lines = [f"Файл: {report['path']}",
             f"Единицы: {report['unit']}; ожидаемый рост: {report['expected_height_cm']} см; "
             f"объекты: {', '.join(report['objects'])}", ""]
    for i, r in enumerate(rows):
        lines.append("  ".join(r[k].ljust(widths[k]) for k in range(4)) + "  " + r[4])
        if i == 0:
            lines.append("  ".join("-" * widths[k] for k in range(4)) + "  " + "-" * 20)
    s = report["summary"]
    lines += ["", f"ИТОГ: {'PASS' if report['passed'] else 'FAIL'} — пройдено {s['pass']}, провалено {s['fail']}, "
                  f"предупреждений {s['warn']}, пропущено {s['skip']} ({report['seconds']} с)"]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Главная функция
# --------------------------------------------------------------------------------------
def check_avatar_obj(path, expected_height_cm: float | None, unit: str = "cm", *,
                     body_name: str | None = None, require_hair: bool = True, require_uv: bool = True,
                     require_texture: bool = True, require_normals: bool = True,
                     expected_counts: dict[str, tuple[int, int]] | None = None,
                     height_tol_cm: float = 0.5, floor_tol_cm: float = 0.2, centre_tol_cm: float = 5.0,
                     max_boundary_edges: int = 0, max_self_intersections: int = 0,
                     min_arm_clearance_mm: float = 10.0, min_thigh_clearance_mm: float = 10.0,
                     arm_offsets_cm: Sequence[float] = (6, 10, 15, 20), thigh_offsets_cm: Sequence[float] = (8, 12, 18, 25),
                     min_armpit_level: float = 0.70, min_crotch_level: float = 0.40,
                     max_faces: int = 200_000, left_side_vertex_ids: Sequence[int] | None = None) -> dict:
    """Перечитывает OBJ с диска и проверяет его пригодность как аватара CLO 3D.

    expected_height_cm — рост человека (по телу, без волос); None — проверка роста пропускается.
    unit — единица, заявленная для файла ("mm", "cm", "m", "inch", "ft").
    expected_counts — {"body": (вершин, граней)}; сравнивается точно.
    arm_offsets_cm / thigh_offsets_cm — на сколько см ниже подмышки / шага мерить зазор
        (для роста 170 см, масштабируется по росту).
    min_armpit_level / min_crotch_level — ниже этой доли роста рука/бёдра считаются сросшимися.
        У человека подмышка на ~0.73–0.76 роста, промежность на ~0.45–0.48; пороги 0.70 и 0.40
        оставляют запас на полную фигуру (бёдра соприкасаются на несколько см ниже промежности).
    centre_tol_cm — допуск на смещение от оси Y; берётся меньшее из смещений центра габарита
        и центра поверхности, чтобы не зависеть от того, как именно пайплайн центрирует тело.
    left_side_vertex_ids — индексы вершин тела (от нуля, в порядке файла), которые должны быть
        на левой стороне человека (+X); позволяет поймать зеркальное отражение.
    """
    t0 = time.time()
    if unit not in UNITS_PER_METRE:
        raise ValueError(f"unit должен быть одним из {sorted(UNITS_PER_METRE)}")
    path = Path(path)
    per_m = UNITS_PER_METRE[unit]
    checks: list[dict] = []
    report: dict[str, Any] = dict(path=str(path), unit=unit, expected_height_cm=expected_height_cm,
                                  objects={}, checks=checks, passed=False, landmarks={}, clearance_profile={})

    def finish():
        counts = {k: sum(1 for c in checks if c["status"] == k.upper()) for k in ("pass", "fail", "warn", "skip")}
        report["summary"] = counts
        report["passed"] = counts["fail"] == 0 and counts["pass"] > 0
        report["seconds"] = round(time.time() - t0, 2)
        return report

    # ---------------------------------------------------------------- файл
    try:
        obj = parse_obj(path)
    except (OSError, ValueError, IndexError) as e:
        _check(checks, "file", "Файл OBJ читается", str(e), "читается", False, f"OBJ не читается: {e}")
        return finish()
    if not obj["objects"] or not len(obj["v"]):
        _check(checks, "file", "Файл OBJ читается", "нет геометрии", "есть грани", False, "В файле нет вершин или граней.")
        return finish()
    bad_index = [n for n, o in obj["objects"].items() if o["faces"].min() < 0 or o["faces"].max() >= len(obj["v"])]
    ok = np.isfinite(obj["v"]).all() and not bad_index
    _check(checks, "file", "Файл OBJ читается", f"{len(obj['v'])} v, {len(obj['vt'])} vt, {len(obj['vn'])} vn",
           "читается, индексы в диапазоне", ok,
           "Файл разобран." if ok else f"Битые индексы граней или NaN в вершинах ({', '.join(bad_index)}).")
    if not ok:
        return finish()

    names = list(obj["objects"])
    hair_names = [n for n in names if HAIR_RE.search(n)]
    if body_name is None:
        candidates = [n for n in names if n not in hair_names] or names
        named = [n for n in candidates if re.search(r"body|тело|skin|avatar", n, re.I)]
        body_name = named[0] if named else max(candidates, key=lambda n: len(obj["objects"][n]["faces"]))
    if body_name not in obj["objects"]:
        _check(checks, "objects", "Объекты", names, body_name, False, f"В файле нет объекта «{body_name}».")
        return finish()

    # вершины каждого объекта в метрах, локальные индексы
    meshes = {}
    for n, o in obj["objects"].items():
        v, f, used = _compact(obj["v"], o["faces"])
        meshes[n] = dict(v=v / per_m, f=f, used=used)
        report["objects"][n] = dict(vertices=int(len(v)), faces=int(len(f)), polygons=int(o["polygons"]),
                                    non_triangles=int(o["non_triangles"]), materials=o["materials"],
                                    has_uv=bool((o["uv_faces"] >= 0).all()), has_normals=bool((o["vn_faces"] >= 0).all()))
    body = meshes[body_name]
    bv = body["v"]
    lo, hi = bv.min(axis=0), bv.max(axis=0)
    ext = hi - lo
    height = float(ext[1])

    # ---------------------------------------------------------------- объекты и счётчики
    total_faces = sum(o["faces"] for o in report["objects"].values())
    counts_value = {n: [o["vertices"], o["faces"]] for n, o in report["objects"].items()}
    if expected_counts:
        wrong = {n: counts_value.get(n) for n, c in expected_counts.items() if counts_value.get(n) != list(c)}
        _check(checks, "counts", "Число вершин/граней по объектам", counts_value,
               {n: list(c) for n, c in expected_counts.items()}, not wrong,
               "Счётчики совпадают с ожидаемыми." if not wrong else f"Не совпадает: {wrong}.")
    else:
        _check(checks, "counts", "Число вершин/граней по объектам", counts_value, None, None,
               f"Тело — объект «{body_name}». Ожидаемые счётчики не заданы.")
    loose = int(len(obj["v"]) - len(np.unique(np.concatenate([m["used"] for m in meshes.values()]))))
    if loose:
        _check(checks, "loose_vertices", "Вершины без граней", loose, "0", False,
               f"В файле {loose} вершин, не входящих ни в одну грань: на форму не влияют, но раздувают габарит при импорте, "
               "если лежат в стороне.", level="warn")
    non_tri = sum(o["non_triangles"] for o in report["objects"].values())
    _check(checks, "polycount", "Число треугольников", int(total_faces), f"<= {max_faces}", total_faces <= max_faces,
           ("Плотность сетки в норме." if total_faces <= max_faces else "Сетка слишком плотная — CLO будет тормозить на симуляции.")
           + (f" Не-треугольников: {non_tri}." if non_tri else ""), level="warn")

    # ---------------------------------------------------------------- единицы и рост
    plausible = {u: height * per_m / k for u, k in UNITS_PER_METRE.items()}
    guess = [u for u, h in plausible.items() if 1.2 <= h <= 2.2 and u in ("mm", "cm", "m", "inch")]
    if expected_height_cm is not None:
        diff = height * 100.0 - expected_height_cm
        ok = abs(diff) <= height_tol_cm
        if ok:
            msg = f"Рост тела {height * 100:.2f} см, расхождение {diff:+.2f} см."
        else:
            alt = [u for u, h in plausible.items() if abs(h * 100.0 - expected_height_cm) <= max(height_tol_cm, 1.0)]
            msg = f"Рост тела в заявленных единицах {height * 100:.2f} см вместо {expected_height_cm:.1f} см."
            if alt and alt[0] != unit:
                msg += f" Похоже, файл записан в «{alt[0]}», а не в «{unit}»."
        _check(checks, "height", "Масштаб: рост по габариту тела", _r(height * 100.0, 2),
               f"{expected_height_cm:g} ± {height_tol_cm:g} см", ok, msg)
    else:
        ok = 1.2 <= height <= 2.2
        _check(checks, "height", "Масштаб: рост по габариту тела", _r(height * 100.0, 2), "ожидаемый рост не задан",
               None if ok else False,
               f"Рост тела {height * 100:.2f} см (не с чем сравнить)." if ok else
               f"Рост {height * 100:.2f} см неправдоподобен для «{unit}»" + (f"; похоже на «{guess[0]}»." if guess else "."))

    # ---------------------------------------------------------------- ось вверх
    # При разведённых руках размах может превышать рост, поэтому «Y — самый длинный габарит»
    # не обязателен: если Y не короче 0.8 наибольшего, решают контуры ног в сечениях (ниже).
    ext_value = {"x": _r(ext[0] * 100, 1), "y": _r(ext[1] * 100, 1), "z": _r(ext[2] * 100, 1)}
    y_longest = bool(ext[1] >= ext[0] and ext[1] >= ext[2])
    up_position = len(checks)
    if ext[1] < 0.8 * ext.max():
        _check(checks, "up_axis", "Вертикальная ось — Y", ext_value, "габарит по Y наибольший", False,
               "Габарит по Y много меньше наибольшего: аватар лежит или в файле вверх смотрит Z.")
        return finish()

    # ---------------------------------------------------------------- топология
    tol = max(height, 1e-6) * 1e-6
    topo = {}
    welded = {}
    for n, m in meshes.items():
        wv, wf, merged = _weld(m["v"], m["f"], tol)
        welded[n] = (wv, wf)
        t = mesh_topology(wv, wf)
        t["welded_duplicates"] = int(merged)
        topo[n] = t
        report["objects"][n]["topology"] = t
    bt = topo[body_name]
    volume_sign = 1.0 if bt["volume_m3"] >= 0 else -1.0

    def per_object(key):
        return {n: topo[n][key] for n in names}

    _check(checks, "watertight", "Тело замкнуто (открытых рёбер нет)",
           {"edges": bt["boundary_edges"], "loops": bt["boundary_loops"]}, f"<= {max_boundary_edges} рёбер",
           bt["boundary_edges"] <= max_boundary_edges,
           "Поверхность тела замкнута." if bt["boundary_edges"] == 0 else
           f"Открытых рёбер: {bt['boundary_edges']} в {bt['boundary_loops']} отверстиях — ткань может провалиться внутрь.")
    for n in names:
        if n != body_name and topo[n]["boundary_edges"]:
            _check(checks, f"watertight_{n}", f"«{n}» замкнут", topo[n]["boundary_edges"], "0", False,
                   f"У объекта «{n}» {topo[n]['boundary_edges']} открытых рёбер (для волос допустимо, если они скрыты при примерке).",
                   level="warn")
    nm_e, nm_v = per_object("non_manifold_edges"), per_object("non_manifold_vertices")
    ok = bt["non_manifold_edges"] == 0 and bt["non_manifold_vertices"] == 0
    _check(checks, "manifold", "Многообразность (рёбра/вершины)", {"edges": nm_e, "vertices": nm_v}, "0 у тела", ok,
           "Каждое ребро тела принадлежит ровно двум граням." if ok else
           f"У тела немногообразных рёбер: {bt['non_manifold_edges']}, вершин-«бабочек»: {bt['non_manifold_vertices']}.")
    dup, deg = per_object("duplicate_faces"), per_object("degenerate_faces")
    ok = bt["duplicate_faces"] == 0 and bt["degenerate_faces"] == 0
    _check(checks, "faces", "Дубли и вырожденные грани", {"duplicate": dup, "degenerate": deg}, "0 у тела", ok,
           "Дублей и граней нулевой площади нет." if ok else
           f"У тела дублей: {bt['duplicate_faces']}, вырожденных граней: {bt['degenerate_faces']}.")
    ok = bt["inconsistent_winding_edges"] == 0
    _check(checks, "winding", "Согласованный обход граней", per_object("inconsistent_winding_edges"), "0 у тела", ok,
           "Обход соседних граней согласован." if ok else
           f"Рёбер с несогласованным обходом: {bt['inconsistent_winding_edges']} — часть нормалей вывернута.")
    ok = bt["volume_m3"] > 0
    _check(checks, "outward", "Нормали наружу (объём > 0)", _r(bt["volume_m3"] * 1000.0, 2), "> 0 л", ok,
           f"Объём тела {bt['volume_m3'] * 1000:.1f} л, грани смотрят наружу." if ok else
           "Объём отрицательный: грани вывернуты внутрь (или тело отражено зеркально).")
    _check(checks, "components", "Связных частей в теле", bt["components"], "1", bt["components"] == 1,
           "Тело — одна связная поверхность." if bt["components"] == 1 else
           f"В объекте тела {bt['components']} отдельных оболочек (глаза, зубы и т. п.) — проверьте, что они замкнуты и внутри.",
           level="warn")

    # ---------------------------------------------------------------- положение
    floor = float(lo[1])
    _check(checks, "floor", "Стопы на Y=0", _r(floor * 100.0, 3), f"± {floor_tol_cm:g} см", abs(floor) * 100.0 <= floor_tol_cm,
           "Нижняя точка тела на нуле." if abs(floor) * 100.0 <= floor_tol_cm else
           f"Нижняя точка тела на Y={floor * 100:.2f} см — аватар висит над полом или утоплен.")
    wv, wf = welded[body_name]
    tri = wv[wf]
    tri_area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    centroid = (tri.mean(axis=1) * tri_area[:, None]).sum(axis=0) / max(tri_area.sum(), 1e-12)
    box = 0.5 * (lo + hi)
    off = min(float(np.hypot(centroid[0], centroid[2])), float(np.hypot(box[0], box[2])))
    _check(checks, "centred", "Центр по X/Z",
           {"surface": [_r(centroid[0] * 100, 1), _r(centroid[2] * 100, 1)], "bbox": [_r(box[0] * 100, 1), _r(box[2] * 100, 1)]},
           f"<= {centre_tol_cm:g} см", off * 100.0 <= centre_tol_cm,
           f"Тело смещено от вертикальной оси на {off * 100:.1f} см (x, z центра поверхности и центра габарита, см)." +
           ("" if off * 100.0 <= centre_tol_cm else " Аватар стоит не в начале координат."))

    # ---------------------------------------------------------------- сечения
    sec = _body_sections(wv, wf, height, volume_sign)
    lm = _landmarks(sec, height, floor)
    report["landmarks"] = lm
    lv = sec["level"]
    keep = np.arange(0, len(lv), 4)
    report["clearance_profile"] = dict(
        level=[_r(x, 4) for x in lv[keep]],
        thigh_mm=[None if np.isnan(x) else _r(x * 1000, 1) for x in sec["thigh"][keep]],
        arm_left_mm=[None if np.isnan(x) else _r(x * 1000, 1) for x in sec["arm_l"][keep]],
        arm_right_mm=[None if np.isnan(x) else _r(x * 1000, 1) for x in sec["arm_r"][keep]])

    # голова вверху: внизу два контура (ноги), вверху один
    low = (lv >= 0.05) & (lv <= 0.30)
    high = (lv >= 0.70) & (lv <= 0.95)
    legs_low, legs_high = float(sec["legs"][low].mean()), float(sec["legs"][high].mean())
    core_high = float(sec["core"][high].mean())
    head_up = legs_low >= 0.5 and legs_high < 0.2
    upside_down = legs_low < 0.2 and core_high < 0.5
    up_ok = y_longest or head_up
    _check(checks, "up_axis", "Вертикальная ось — Y", ext_value, "Y наибольший или ноги внизу по Y", up_ok,
           ("Самый длинный габарит — по Y." if y_longest else
            "Размах рук больше роста, но ноги найдены внизу по Y — ось верная." if head_up else
            "Самый длинный габарит не по Y, и ног внизу по Y нет: аватар лежит на боку."))
    checks.insert(up_position, checks.pop())
    _check(checks, "head_up", "Голова вверху, ноги внизу", {"legs_low": _r(legs_low), "legs_high": _r(legs_high)},
           "два контура ног в нижней трети", True if head_up else (False if upside_down else None),
           "Ноги внизу, голова вверху." if head_up else
           ("Аватар перевёрнут: два контура ног найдены вверху." if upside_down else
            "Раздельные контуры ног внизу не найдены (ноги сомкнуты?) — ориентация по вертикали не определена."))

    # лицом в +Z: носки стоп
    facing = _facing_from_feet(wv, sec, height, floor)
    if facing is None:
        _check(checks, "facing", "Лицо смотрит в +Z", None, "угол <= 45°", None,
               "Стопы не найдены как два отдельных контура — направление взгляда по геометрии не определено.")
    else:
        angle, nose = facing["angle_deg"], _facing_from_nose(wv, height, floor)
        ok = abs(angle) <= 45.0
        where = "в +Z" if ok else ("в −Z (спиной вперёд)" if abs(angle) >= 135 else ("в +X" if angle > 0 else "в −X"))
        extra = "" if nose is None else (" Нос подтверждает." if (nose > 0) == ok else " Нос показывает в другую сторону — проверьте глазами.")
        _check(checks, "facing", "Лицо смотрит в +Z", {"toes_deg": _r(angle, 1), "nose": None if nose is None else ("+Z" if nose > 0 else "-Z")},
               "угол носков к +Z <= 45°", ok, f"Носки стоп направлены {where} (отклонение {angle:+.0f}°)." + extra)

    # ---------------------------------------------------------------- зазоры
    s = height / 1.70
    report["pose"] = {}
    for side, ru in (("l", "левой"), ("r", "правой")):
        level = lm[f"armpit_{side}"]
        cid = f"arm_clearance_{side}"
        title = f"Зазор рука–корпус, {'левая' if side == 'l' else 'правая'} (мм)"
        if level is None:
            _check(checks, f"armpit_level_{side}", f"Подмышка {ru} руки: уровень", None, f">= {min_armpit_level:g} роста", False,
                   f"Контур {ru} руки нигде не отделяется от корпуса: рука прижата/срослась с телом либо поднята в T-позу.")
            _check(checks, cid, title, None, f">= {min_arm_clearance_mm:g} мм", False, "Нет раздельных контуров руки и корпуса.")
            continue
        ok = level >= min_armpit_level
        _check(checks, f"armpit_level_{side}", f"Подмышка {ru} руки: уровень", _r(level, 3), f">= {min_armpit_level:g} роста", ok,
               f"Рука отделяется от корпуса с высоты {level * height * 100:.1f} см ({level:.2f} роста)." +
               ("" if ok else " Выше рука срослась с корпусом — подмышка заплыла."))
        values = {}
        for o in arm_offsets_cm:
            g = _gap_at(sec, f"arm_{side}", level - o * s / 100.0 / height)
            values[f"-{o:g}см"] = None if g is None else _r(g * 1000, 1)
        present = [x for x in values.values() if x is not None]
        worst = min(present) if present else None
        missing = [k for k, x in values.items() if x is None]
        ok = worst is not None and worst >= min_arm_clearance_mm and len(missing) <= len(values) // 2
        msg = (f"Минимум {worst:.0f} мм на уровнях ниже подмышки." if worst is not None else
               "Ниже подмышки руки нет: руки подняты горизонтально (T-поза), а нужна A-поза.")
        if missing and worst is not None:
            msg += f" Уровни {', '.join(missing)} ниже конца руки."
        if worst is not None and worst < min_arm_clearance_mm:
            msg += " Ткань рукава/проймы здесь застрянет."
        _check(checks, cid, title, values, f">= {min_arm_clearance_mm:g} мм", ok, msg)
        report["pose"][f"arm_angle_{side}_deg"] = _arm_angle(sec, side, level, height)

    crotch = lm["crotch_eff"]
    topo_level = lm["crotch_topo"]
    if crotch is None:
        _check(checks, "crotch_level", "Шаг: уровень разделения бёдер", None, f">= {min_crotch_level:g} роста", False,
               "Бёдра нигде не разделены зазором: ноги сомкнуты или срослись.")
        _check(checks, "thigh_clearance", "Зазор между бёдрами (мм)", None, f">= {min_thigh_clearance_mm:g} мм", False,
               "Нет раздельных контуров бёдер.")
    else:
        ok = crotch >= min_crotch_level
        note = "" if topo_level is None else f" Промежность по сетке на {topo_level:.2f} роста."
        _check(checks, "crotch_level", "Шаг: уровень разделения бёдер", _r(crotch, 3), f">= {min_crotch_level:g} роста", ok,
               f"Бёдра разделены ниже {crotch * height * 100:.1f} см ({crotch:.2f} роста)." + note +
               ("" if ok else " Выше бёдра слиплись — брюки в шаге не сядут."))
        values = {}
        for o in thigh_offsets_cm:
            g = _gap_at(sec, "thigh", crotch - o * s / 100.0 / height)
            values[f"-{o:g}см"] = None if g is None else _r(g * 1000, 1)
        present = [x for x in values.values() if x is not None]
        worst = min(present) if present else None
        ok = worst is not None and worst >= min_thigh_clearance_mm and len(present) == len(values)
        _check(checks, "thigh_clearance", "Зазор между бёдрами (мм)", values, f">= {min_thigh_clearance_mm:g} мм", ok,
               (f"Минимум {worst:.0f} мм на уровнях ниже шага." if worst is not None else "Контуры бёдер не найдены.") +
               ("" if ok else " Между бёдрами не помещаются два слоя ткани."))
    angles = [report["pose"].get(f"arm_angle_{x}_deg") for x in ("l", "r")]
    if all(a is not None for a in angles):
        ok = all(15.0 <= a <= 70.0 for a in angles)
        _check(checks, "a_pose", "A-поза: отведение рук от вертикали", {"left": _r(angles[0], 1), "right": _r(angles[1], 1)},
               "15°…70°", ok, f"Руки отведены на {angles[0]:.0f}° и {angles[1]:.0f}° от вертикали." +
               ("" if ok else " Для примерки нужна A-поза (примерно 30–45°)."), level="warn")
    stance = _stance(sec)
    if stance is not None:
        report["pose"]["stance_cm"] = _r(stance * 100, 1)
        _check(checks, "stance", "Расстояние между щиколотками", _r(stance * 100, 1), f">= {12 * s:.0f} см", stance * 100 >= 12 * s,
               f"Между осями щиколоток {stance * 100:.0f} см." + ("" if stance * 100 >= 12 * s else " Ноги стоят слишком узко."),
               level="warn")

    # ---------------------------------------------------------------- самопересечения
    pairs = find_self_intersections(wv, wf)
    regions = _regions(lm, sec, height, floor)
    centre = wv[wf].mean(axis=1)
    mid = 0.5 * (centre[pairs[:, 0]] + centre[pairs[:, 1]]) if len(pairs) else np.zeros((0, 3))
    by_region = {}
    for name, (c, half) in regions.items():
        by_region[name] = int((np.abs(mid - np.asarray(c)) <= np.asarray(half)).all(axis=1).sum()) if len(mid) else 0
    rel = (mid[:, 1] - floor) / height if len(mid) else np.zeros(0)
    by_region["head"] = int((rel > 0.86).sum())
    by_region["feet"] = int((rel < 0.05).sum())
    report["self_intersections"] = dict(pairs=int(len(pairs)), faces=int(len(np.unique(pairs))) if len(pairs) else 0,
                                        by_region=by_region)
    # Зона посадки одежды — всё между щиколотками и подбородком. Пересечения в голове (глаза,
    # рот) и в пальцах ног на драпировку не влияют и идут отдельным предупреждением.
    drape = int(len(pairs) - by_region["head"] - by_region["feet"])
    by_region["drape_zone"] = drape
    _check(checks, "self_intersections", "Самопересечения тела (пар треугольников)",
           {"total": int(len(pairs)), "drape_zone": drape, "head": by_region["head"], "feet": by_region["feet"]},
           f"в зоне одежды <= {max_self_intersections}", drape <= max_self_intersections,
           "Поверхность тела себя не пересекает." if not len(pairs) else
           (f"В зоне одежды (от щиколоток до подбородка) пересекающихся пар: {drape}; "
            f"из них подмышки {by_region['armpit_l'] + by_region['armpit_r']}, шаг {by_region['crotch']}."))
    extremes = by_region["head"] + by_region["feet"]
    _check(checks, "self_intersections_head_feet", "Самопересечения в голове и стопах", extremes, "0", extremes == 0,
           "В голове и стопах пересечений нет." if extremes == 0 else
           f"Голова {by_region['head']}, стопы {by_region['feet']} пар (глаза, рот, пальцы ног): одежде не мешает, "
           "но головной убор и обувь могут вести себя нестабильно.", level="warn")
    for key, ru in (("armpit_l", "в левой подмышке"), ("armpit_r", "в правой подмышке"), ("crotch", "в шаге")):
        _check(checks, f"self_intersections_{key}", f"Самопересечения {ru}", by_region[key], "0", by_region[key] == 0,
               f"Пересечений {ru} нет." if by_region[key] == 0 else
               f"{by_region[key]} пар треугольников пересекаются {ru}: столкновения ткани здесь будут нестабильны.")

    # ---------------------------------------------------------------- UV, нормали, материалы
    _uv_checks(checks, obj, names, body_name, require_uv)
    _normal_checks(checks, obj, names, body_name, per_m, require_normals)
    _material_checks(checks, obj, path, names, body_name, require_texture)

    # ---------------------------------------------------------------- лево/право
    if left_side_vertex_ids is not None and len(left_side_vertex_ids):
        ids = np.asarray(left_side_vertex_ids, dtype=np.int64)
        ok_ids = ids[(ids >= 0) & (ids < len(bv))]
        mean_x = float(bv[ok_ids, 0].mean() - np.median(bv[:, 0])) if len(ok_ids) else 0.0
        _check(checks, "left_right", "Левая сторона человека в +X", _r(mean_x * 100, 1), "> 0 см", mean_x > 0,
               "Контрольные вершины левой стороны находятся в +X." if mean_x > 0 else
               "Контрольные вершины левой стороны оказались в −X: аватар отражён зеркально.")
    else:
        _check(checks, "left_right", "Левая сторона человека в +X", None, "контрольные вершины", None,
               "По одной геометрии не определяется (тело симметрично). См. uv_orientation или задайте left_side_vertex_ids.")

    # ---------------------------------------------------------------- волосы
    if hair_names:
        mats_body = set(obj["objects"][body_name]["materials"])
        own = all(obj["objects"][h]["materials"] and not (set(obj["objects"][h]["materials"]) & mats_body)
                  for h in hair_names)
        hv = np.concatenate([meshes[h]["v"] for h in hair_names])
        rel_low = (float(hv[:, 1].min()) - floor) / height
        _check(checks, "hair_separate", "Волосы — отдельный объект", hair_names, "отдельный объект и материал",
               bool(own) and body_name not in hair_names,
               f"Волосы: {', '.join(hair_names)}, {sum(report['objects'][h]['faces'] for h in hair_names)} граней, "
               f"нижний край на {rel_low:.2f} роста." + ("" if own else " У волос нет своего материала — скрыть их через материал не получится."))
    else:
        _check(checks, "hair_separate", "Волосы — отдельный объект", None, "объект с «hair» в имени",
               False if require_hair else None,
               "Отдельного объекта волос в файле нет." + (" Волосы либо отсутствуют, либо слиты с телом." if require_hair else ""))
    return finish()


# --------------------------------------------------------------------------------------
# Вспомогательные проверки
# --------------------------------------------------------------------------------------
def _facing_from_feet(v, sec, height, floor):
    """Угол (градусы) направления носков относительно +Z; + = поворот к +X."""
    lv = sec["level"]
    k = int(np.argmin(np.abs(lv - 0.07)))
    ankles = [sec["leg_l_c"][k], sec["leg_r_c"][k]]
    if np.isnan(ankles[0]).any() or np.isnan(ankles[1]).any():
        return None
    foot = v[(v[:, 1] - floor) < 0.035 * height][:, [0, 2]]
    if len(foot) < 6:
        return None
    ankles = np.asarray(ankles)
    owner = np.argmin(np.linalg.norm(foot[:, None, :] - ankles[None], axis=2), axis=1)
    direction = np.zeros(2)
    for i in range(2):
        pts = foot[owner == i] - ankles[i]
        if len(pts) < 3:
            return None
        direction += pts[np.argmax(np.linalg.norm(pts, axis=1))]
    return dict(angle_deg=float(np.degrees(np.arctan2(direction[0], direction[1]))))


def _facing_from_nose(v, height, floor):
    """Где нос: +расстояние (м), если узкий выступ лица смотрит в +Z, −расстояние, если в −Z; None — не ясно.

    На уровне носа спереди сетка сходится в узкий выступ, а затылок широкий.
    """
    rel = (v[:, 1] - floor) / height
    band = v[(rel > 0.895) & (rel < 0.945)]
    if len(band) < 20:
        return None
    zmin, zmax = float(band[:, 2].min()), float(band[:, 2].max())
    near_front = band[band[:, 2] > zmax - 0.015]
    near_back = band[band[:, 2] < zmin + 0.015]
    wf, wb = float(np.ptp(near_front[:, 0])), float(np.ptp(near_back[:, 0]))
    if abs(wf - wb) < 0.01:
        return None
    half = 0.5 * (zmax - zmin)
    return half if wf < wb else -half


def _arm_angle(sec, side, armpit_level, height):
    """Угол оси плеча от вертикали по центрам сечений руки, градусы."""
    lv = sec["level"]
    c = sec[f"arm_{side}_c"]
    sel = (lv <= armpit_level - 0.02) & (lv >= armpit_level - 0.14) & ~np.isnan(c[:, 0])
    if sel.sum() < 6:
        return None
    y = lv[sel] * height
    x = c[sel, 0]
    z = c[sel, 1]
    slope_x = np.polyfit(y, x, 1)[0]
    slope_z = np.polyfit(y, z, 1)[0]
    return float(np.degrees(np.arctan(np.hypot(slope_x, slope_z))))


def _stance(sec):
    lv = sec["level"]
    k = int(np.argmin(np.abs(lv - 0.05)))
    a, b = sec["leg_l_c"][k], sec["leg_r_c"][k]
    if np.isnan(a).any() or np.isnan(b).any():
        return None
    return float(np.linalg.norm(a - b))


def _regions(lm, sec, height, floor):
    """Зоны подмышек и шага: (центр, полуразмеры) осевых коробок в метрах."""
    x0 = sec["x0"]
    zc = float(np.nanmedian(sec["thigh_mid"][:, 1])) if np.isfinite(sec["thigh_mid"][:, 1]).any() else 0.0
    out = {}
    for side, sign in (("l", 1.0), ("r", -1.0)):
        p = lm.get(f"armpit_{side}_point")
        if p is None:
            p = [x0 + sign * 0.11 * height, floor + 0.75 * height, zc]
        # коробка смещена вниз: складка подмышки и верх внутренней стороны руки
        out[f"armpit_{side}"] = ([p[0], p[1] - 0.035 * height, p[2]], [0.07 * height, 0.085 * height, 0.11 * height])
    p = lm.get("crotch_point")
    if p is None:
        level = lm.get("crotch_eff") or 0.47
        p = [x0, floor + level * height, zc]
    out["crotch"] = ([p[0], p[1] - 0.055 * height, p[2]], [0.07 * height, 0.095 * height, 0.11 * height])
    return out


def _uv_checks(checks, obj, names, body_name, require_uv):
    vt = obj["vt"]
    have = {n: bool(len(vt) and (obj["objects"][n]["uv_faces"] >= 0).all()) for n in names}
    ok = have[body_name] and all(have.values())
    _check(checks, "uv_present", "UV-развёртка есть у всех объектов", have, "у всех граней",
           ok if (ok or require_uv) else None,
           "У каждой грани есть vt." if ok else "UV нет у: " + ", ".join(n for n, h in have.items() if not h) +
           ". Текстуру кожи/волос CLO наложить не сможет.")
    if not len(vt) or not any(have.values()):
        _check(checks, "uv_range", "UV в пределах [0,1]", None, "[0,1]", None, "UV отсутствуют.")
        _check(checks, "uv_orientation", "Развёртка не зеркальна", None, ">= 95 % граней", None, "UV отсутствуют.")
        return
    used = np.unique(np.concatenate([obj["objects"][n]["uv_faces"].ravel() for n in names if have[n]]))
    u = vt[used]
    lo, hi = u.min(axis=0), u.max(axis=0)
    ok = bool(lo.min() >= -1e-6 and hi.max() <= 1 + 1e-6 and np.isfinite(u).all())
    _check(checks, "uv_range", "UV в пределах [0,1]", {"min": [_r(lo[0], 4), _r(lo[1], 4)], "max": [_r(hi[0], 4), _r(hi[1], 4)]},
           "[0,1]", ok, "Все UV внутри единичного квадрата." if ok else "UV выходят за [0,1]: текстура будет повторяться или съедет.")
    positive = {}
    for n in names:
        if not have[n]:
            continue
        t = vt[obj["objects"][n]["uv_faces"]]
        area = 0.5 * ((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1]))
        nz = np.abs(area) > 1e-12
        positive[n] = _r(float((area[nz] > 0).mean()) if nz.any() else 0.0, 4)
    share = positive.get(body_name)
    if share is None:
        _check(checks, "uv_orientation", "Развёртка не зеркальна", positive, ">= 95 % граней", None, "У тела нет UV.")
    else:
        ok = share >= 0.95
        _check(checks, "uv_orientation", "Развёртка не зеркальна", positive, ">= 0.95 граней тела", ok,
               "Треугольники развёртки ориентированы так же, как на поверхности." if ok else
               ("Развёртка перевёрнута: либо V отражён (1−v), либо тело отражено зеркально — текстура ляжет зеркально."
                if share <= 0.05 else "Часть развёртки зеркальна — проверьте текстуру глазами."))


def _normal_checks(checks, obj, names, body_name, per_m, require_normals):
    vn = obj["vn"]
    have = {n: bool(len(vn) and (obj["objects"][n]["vn_faces"] >= 0).all()) for n in names}
    if not have[body_name]:
        _check(checks, "normals", "Нормали vn записаны и смотрят наружу", have, "есть, согласованы с гранями",
               False if require_normals else None,
               "В файле нет vn: CLO посчитает нормали сам, сглаживание не гарантировано.", level="warn")
        return
    o = obj["objects"][body_name]
    tri = obj["v"][o["faces"]]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = vn[o["vn_faces"]]
    length = np.linalg.norm(n, axis=2)
    agree = float(((n.sum(axis=1) * fn).sum(axis=1) > 0).mean())
    unit_ok = bool(np.abs(length - 1.0).max() < 1e-2)
    ok = agree >= 0.99 and unit_ok
    _check(checks, "normals", "Нормали vn записаны и смотрят наружу", {"agree": _r(agree, 4), "unit": unit_ok},
           ">= 0.99 граней, длина 1", ok,
           "Нормали единичные и согласованы с обходом граней." if ok else
           f"Нормали расходятся с гранями у {(1 - agree) * 100:.1f} % граней или не нормированы.")


def _material_checks(checks, obj, path: Path, names, body_name, require_texture):
    folder = path.parent
    libs = obj["mtllibs"]
    if not libs:
        _check(checks, "mtl", "MTL и материалы", None, "mtllib + usemtl у каждого объекта", False if require_texture else None,
               "В OBJ нет mtllib: аватар импортируется без материалов и текстур.")
        _check(checks, "textures", "Файлы текстур читаются", None, "map_Kd у тела", False if require_texture else None,
               "Текстур нет.")
        return
    materials, problems = {}, []
    for lib in libs:
        if re.search(r"^[A-Za-z]:|^[\\/]", lib):
            problems.append(f"абсолютный путь mtllib {lib}")
        p = folder / lib
        if not p.is_file():
            problems.append(f"нет файла {lib}")
            continue
        try:
            materials.update(parse_mtl(p))
        except OSError as e:
            problems.append(f"{lib}: {e}")
    used = {n: obj["objects"][n]["materials"] for n in names}
    for n, mats in used.items():
        if not mats:
            problems.append(f"у «{n}» нет usemtl")
        for m in mats:
            if m not in materials:
                problems.append(f"материал {m} не описан в MTL")
    _check(checks, "mtl", "MTL и материалы", used, "mtllib + usemtl у каждого объекта", not problems,
           "MTL найден, все материалы описаны." if not problems else "; ".join(problems) + ".")
    tex_info, tex_problems = {}, []
    from PIL import Image
    for n, mats in used.items():
        for m in mats:
            tex = (materials.get(m) or {}).get("map_Kd")
            if not tex:
                if n == body_name or HAIR_RE.search(n):
                    tex_problems.append(f"у материала {m} нет map_Kd")
                continue
            if re.search(r"^[A-Za-z]:|^[\\/]|\.\.", tex) or "\\" in tex:
                tex_problems.append(f"{tex}: путь должен быть относительным, без подкаталогов вверх")
            if re.search(r"[^\x21-\x7e]", tex):
                tex_problems.append(f"{tex}: пробелы или не-ASCII символы в имени")
            p = folder / tex
            if not p.is_file():
                tex_problems.append(f"нет файла {tex}")
                continue
            try:
                with Image.open(p) as img:
                    img.verify()
                with Image.open(p) as img:
                    img.load()
                    tex_info[m] = f"{tex} {img.size[0]}x{img.size[1]} {img.format}"
                    if img.format not in ("PNG", "JPEG"):
                        tex_problems.append(f"{tex}: формат {img.format}, нужен PNG или JPEG")
                    if max(img.size) > 8192:
                        tex_problems.append(f"{tex}: больше 8192 пикселей")
            except Exception as e:  # noqa: BLE001 - любая ошибка чтения картинки
                tex_problems.append(f"{tex} не читается: {e}")
    ok = not tex_problems and bool(tex_info)
    _check(checks, "textures", "Файлы текстур читаются", tex_info or None, "map_Kd существует и открывается",
           ok if (ok or require_texture) else None,
           "Текстуры на месте и открываются." if ok else ("; ".join(tex_problems) or "Текстур нет") + ".")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Проверки OBJ-аватара перед импортом в CLO 3D")
    ap.add_argument("obj")
    ap.add_argument("--height-cm", type=float, default=None, help="ожидаемый рост, см")
    ap.add_argument("--unit", default="cm", choices=sorted(UNITS_PER_METRE))
    ap.add_argument("--body-name", default=None)
    ap.add_argument("--json", default=None, help="куда записать отчёт JSON (по умолчанию <obj>.checks.json)")
    ap.add_argument("--no-hair", action="store_true", help="не требовать отдельный объект волос")
    ap.add_argument("--no-uv", action="store_true", help="не требовать UV")
    ap.add_argument("--no-texture", action="store_true", help="не требовать MTL и текстуры")
    ap.add_argument("--no-normals", action="store_true", help="не требовать vn")
    ap.add_argument("--smplx", action="store_true", help="ожидать тело SMPL-X: 10475 вершин, 20908 граней")
    ap.add_argument("--max-boundary-edges", type=int, default=0)
    ap.add_argument("--max-self-intersections", type=int, default=0)
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    report = check_avatar_obj(args.obj, args.height_cm, args.unit, body_name=args.body_name,
                              require_hair=not args.no_hair, require_uv=not args.no_uv,
                              require_texture=not args.no_texture, require_normals=not args.no_normals,
                              expected_counts={"body": (10475, 20908)} if args.smplx else None,
                              max_boundary_edges=args.max_boundary_edges,
                              max_self_intersections=args.max_self_intersections)
    print(format_table(report))
    out = Path(args.json) if args.json else Path(args.obj).with_suffix(".checks.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
    print(f"\nОтчёт JSON: {out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
