"""Экспорт аватара: OBJ (+MTL +текстуры) для CLO 3D и GLB для просмотра в приложении.

Внутреннее соглашение пайплайна (вход всех функций):
    вершины в МЕТРАХ, Y вверх, стопы на Y=0, человек смотрит в +Z,
    левая сторона человека = +X, центр по X/Z в нуле.

Часть (`part`) — словарь:
    name      : str                — имя объекта ("body", "hair", ...)
    vertices  : (N,3) float, метры
    faces     : (M,3) int          — индексы вершин, обход против часовой стрелки снаружи
    uvs       : (K,2) float | None — координаты развёртки, начало в ЛЕВОМ НИЖНЕМ углу (как в OBJ)
    uv_faces  : (M,3) int | None   — индексы в `uvs` на каждый угол треугольника
                                     (None и K == N -> берутся `faces`)
    texture   : путь к картинке | PIL.Image | ndarray | None
    material  : {name, kd, ks, ns, d, double_sided, alpha_mode, roughness, metallic} | None
    role      : "hair" | "body" | ... (необязательно; волосы также узнаются по "hair" в имени)

Зависимости: numpy, Pillow, trimesh (только для GLB).
"""
from __future__ import annotations

import io
import re
import shutil
import warnings
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

__all__ = ["UNITS_PER_METRE", "write_obj", "write_glb", "clo_import_notes", "export_avatar",
           "vertex_normals", "split_wedges", "cap_holes", "is_hair"]

# Сколько единиц файла в одном метре.
UNITS_PER_METRE = {"mm": 1000.0, "cm": 100.0, "m": 1.0, "inch": 1.0 / 0.0254, "ft": 1.0 / 0.3048}
# Знаков после запятой: шаг записи не грубее 1 микрона.
_DECIMALS = {"mm": 3, "cm": 4, "m": 6, "inch": 5, "ft": 6}
_OBJ_IMAGE_EXT = {".png", ".jpg", ".jpeg"}


# --------------------------------------------------------------------------------------
# Геометрия
# --------------------------------------------------------------------------------------
def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Гладкие нормали вершин: сумма нормалей граней с весом площади."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])  # длина = 2 * площадь
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    length = np.linalg.norm(n, axis=1)
    bad = length < 1e-20
    n[~bad] /= length[~bad, None]
    n[bad] = (0.0, 1.0, 0.0)
    return n


def split_wedges(vertices, faces, uvs, uv_faces, normals=None):
    """Одна вершина на пару (вершина, uv): нужно форматам без раздельных индексов (glTF).

    Возвращает (vertices, faces, uv, normals, source_vertex_index).
    Нормали берутся с исходной (непрерывной) поверхности, поэтому шов развёртки не виден.
    """
    faces = np.asarray(faces, dtype=np.int64)
    uv_faces = np.asarray(uv_faces, dtype=np.int64)
    pairs = np.stack([faces.ravel(), uv_faces.ravel()], axis=1)
    unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    new_faces = inverse.reshape(-1, 3)
    new_vertices = np.asarray(vertices)[unique[:, 0]]
    new_uv = np.asarray(uvs)[unique[:, 1]]
    new_normals = None if normals is None else np.asarray(normals)[unique[:, 0]]
    return new_vertices, new_faces, new_uv, new_normals, unique[:, 0]


def capped_part(part: dict) -> dict:
    """Copy of a mesh part with its holes closed (the mouth of SMPL-X) — the surface that is actually exported."""
    q = dict(part)
    v, f, uv, uvf, _ = cap_holes(part["vertices"], part["faces"], part.get("uvs"), part.get("uv_faces"))
    q.update(vertices=v, faces=f)
    if uv is not None:
        q.update(uvs=uv, uv_faces=uvf)
    return q


def cap_holes(vertices, faces, uvs=None, uv_faces=None, max_loop_edges: int = 400):
    """Закрывает отверстия сетки веером треугольников через новую вершину в центре каждой петли.

    Нужно для тела SMPL-X: у него открыт рот (32 граничных ребра), а CLO для столкновений
    нужна замкнутая поверхность. Обход новых граней согласован с соседями.
    Возвращает (vertices, faces, uvs, uv_faces, число закрытых петель); uvs/uv_faces — None, если не заданы.
    Петли длиннее max_loop_edges не трогаются (это не дырка, а край оболочки вроде волос).
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    has_uv = uvs is not None and uv_faces is not None
    uv = np.asarray(uvs, dtype=np.float64) if has_uv else None
    uvf = np.asarray(uv_faces, dtype=np.int64) if has_uv else None
    n = len(v)
    a = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    b = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    forward = a * n + b
    lonely = ~np.isin(forward, b * n + a)  # полурёбра без встречного = граница
    if not lonely.any():
        return v, f, uv, uvf, 0
    face_index = np.tile(np.arange(len(f)), 3)[lonely]
    corner = np.repeat(np.arange(3), len(f))[lonely]
    start, end = a[lonely], b[lonely]
    following = {}
    for k, s in enumerate(start):
        following.setdefault(int(s), []).append(k)
    used = np.zeros(len(start), dtype=bool)
    new_v, new_uv, new_f, new_uvf, closed = [], [], [], [], 0
    for k0 in range(len(start)):
        if used[k0]:
            continue
        loop, k = [], k0
        while k is not None and not used[k]:
            used[k] = True
            loop.append(k)
            options = [x for x in following.get(int(end[k]), []) if not used[x]]
            k = options[0] if options else None
        if end[loop[-1]] != start[loop[0]] or len(loop) < 3 or len(loop) > max_loop_edges:
            continue
        centre = n + len(new_v)
        new_v.append(v[start[loop]].mean(axis=0))
        if has_uv:
            ua = uvf[face_index[loop], corner[loop]]
            ub = uvf[face_index[loop], (corner[loop] + 1) % 3]
            uc = len(uv) + len(new_uv)
            new_uv.append(uv[ua].mean(axis=0))
            new_uvf += [[int(y), int(x), uc] for x, y in zip(ua, ub)]
        new_f += [[int(end[e]), int(start[e]), centre] for e in loop]
        closed += 1
    if not closed:
        return v, f, uv, uvf, 0
    v = np.vstack([v, np.asarray(new_v)])
    f = np.vstack([f, np.asarray(new_f, dtype=np.int64)])
    if has_uv:
        uv = np.vstack([uv, np.asarray(new_uv)])
        uvf = np.vstack([uvf, np.asarray(new_uvf, dtype=np.int64)])
    return v, f, uv, uvf, closed


def is_hair(part: dict) -> bool:
    name = str(part.get("name", "")).lower()
    return part.get("role") == "hair" or "hair" in name or "волос" in name


# --------------------------------------------------------------------------------------
# Проверка и нормализация входа
# --------------------------------------------------------------------------------------
def _safe(name: str, fallback: str = "part") -> str:
    """Имя для строк внутри OBJ/MTL: только ASCII без пробелов (иначе ломаются парсеры)."""
    s = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(name)).strip("_")
    return s or fallback


def _normalise(parts: Sequence[dict]) -> list[dict]:
    if not parts:
        raise ValueError("parts: пустой список")
    out, seen = [], set()
    for i, p in enumerate(parts):
        name = _safe(p.get("name") or f"part{i}")
        if name in seen:
            raise ValueError(f"повторяется имя части: {name}")
        seen.add(name)
        v = np.asarray(p["vertices"], dtype=np.float64)
        f = np.asarray(p["faces"], dtype=np.int64)
        if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0:
            raise ValueError(f"{name}: vertices должны быть (N,3)")
        if f.ndim != 2 or f.shape[1] != 3 or len(f) == 0:
            raise ValueError(f"{name}: faces должны быть (M,3) — только треугольники")
        if not np.isfinite(v).all():
            raise ValueError(f"{name}: в вершинах есть NaN/Inf")
        if f.min() < 0 or f.max() >= len(v):
            raise ValueError(f"{name}: индекс грани вне диапазона вершин")
        uv, uvf = p.get("uvs"), p.get("uv_faces")
        if uv is not None:
            uv = np.asarray(uv, dtype=np.float64)
            if uv.ndim != 2 or uv.shape[1] != 2 or not np.isfinite(uv).all():
                raise ValueError(f"{name}: uvs должны быть (K,2) без NaN")
            if uvf is None:
                if len(uv) != len(v):
                    raise ValueError(f"{name}: uv_faces не заданы, а число uv ({len(uv)}) != числу вершин ({len(v)})")
                uvf = f
            uvf = np.asarray(uvf, dtype=np.int64)
            if uvf.shape != f.shape:
                raise ValueError(f"{name}: uv_faces {uvf.shape} не совпадают по форме с faces {f.shape}")
            if uvf.min() < 0 or uvf.max() >= len(uv):
                raise ValueError(f"{name}: индекс uv_faces вне диапазона uvs")
            lo, hi = float(uv.min()), float(uv.max())
            if lo < -1e-6 or hi > 1 + 1e-6:
                warnings.warn(f"{name}: UV выходят за [0,1] ({lo:.4f}..{hi:.4f}) — текстура будет повторяться")
        elif p.get("texture") is not None:
            raise ValueError(f"{name}: задана текстура, но нет uvs")
        mat = dict(p.get("material") or {})
        mat["name"] = _safe(mat.get("name") or f"{name}_mat")
        out.append(dict(name=name, vertices=v, faces=f, uvs=uv, uv_faces=uvf if uv is not None else None,
                        texture=p.get("texture"), material=mat, hair=is_hair(p)))
    names = [p["material"]["name"] for p in out]
    if len(set(names)) != len(names):
        raise ValueError("имена материалов должны быть разными у разных частей")
    return out


# --------------------------------------------------------------------------------------
# Текстуры
# --------------------------------------------------------------------------------------
def _as_image(texture):
    """Путь/массив/PIL -> PIL.Image (для путей формат файла сохраняется в .format)."""
    from PIL import Image
    if isinstance(texture, (str, Path)):
        img = Image.open(str(texture))
        img.load()
        return img
    if isinstance(texture, np.ndarray):
        a = texture
        if a.dtype != np.uint8:
            a = np.clip(a * (255.0 if a.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
        return Image.fromarray(a)
    if hasattr(texture, "save") and hasattr(texture, "size"):
        return texture
    raise TypeError(f"неизвестный тип текстуры: {type(texture)}")


def _place_texture(texture, folder: Path, file_stem: str) -> str:
    """Кладёт текстуру рядом с OBJ и возвращает имя файла (без каталога).

    Файлы .png/.jpg копируются побайтно; всё остальное перекодируется в PNG.
    """
    if isinstance(texture, (str, Path)):
        src = Path(texture)
        if not src.is_file():
            raise FileNotFoundError(f"нет файла текстуры: {src}")
        ext = src.suffix.lower()
        if ext in _OBJ_IMAGE_EXT:
            dst = folder / (file_stem + (".jpg" if ext == ".jpeg" else ext))
            if src.resolve() != dst.resolve():
                shutil.copyfile(src, dst)
            return dst.name
    img = _as_image(texture)
    if img.mode not in ("RGB", "RGBA", "L"):
        img = img.convert("RGBA" if "A" in img.getbands() or "transparency" in img.info else "RGB")
    dst = folder / (file_stem + ".png")
    img.save(dst, format="PNG")
    return dst.name


# --------------------------------------------------------------------------------------
# OBJ
# --------------------------------------------------------------------------------------
def _rows(prefix: str, array: np.ndarray, decimals: int) -> str:
    fmt = prefix + " " + " ".join([f"%.{decimals}f"] * array.shape[1])
    return "\n".join(fmt % tuple(r) for r in array) + "\n"


def _face_rows(f: np.ndarray, t: np.ndarray | None, n: np.ndarray | None) -> str:
    """Строки граней; индексы уже глобальные и с единицы."""
    if t is not None and n is not None:
        cols = np.stack([f, t, n], axis=2).reshape(len(f), 9)
        fmt = "f %d/%d/%d %d/%d/%d %d/%d/%d"
    elif t is not None:
        cols = np.stack([f, t], axis=2).reshape(len(f), 6)
        fmt = "f %d/%d %d/%d %d/%d"
    elif n is not None:
        cols = np.stack([f, n], axis=2).reshape(len(f), 6)
        fmt = "f %d//%d %d//%d %d//%d"
    else:
        cols, fmt = f, "f %d %d %d"
    return "\n".join(fmt % tuple(r) for r in cols) + "\n"


def _mtl_text(parts: list[dict], texture_names: dict[str, str | None]) -> str:
    lines = ["# Материалы аватара. Пути к текстурам относительные: файлы лежат рядом."]
    for p in parts:
        m = p["material"]
        tex = texture_names.get(p["name"])
        # С текстурой Kd белый: многие программы умножают Kd на цвет текстуры.
        kd = (1.0, 1.0, 1.0) if tex else tuple(float(x) for x in m.get("kd", (0.8, 0.8, 0.8)))[:3]
        ks = tuple(float(x) for x in m.get("ks", (0.0, 0.0, 0.0)))[:3]
        lines += ["", f"newmtl {m['name']}",
                  "Ka 1.000 1.000 1.000",
                  "Kd %.4f %.4f %.4f" % kd,
                  "Ks %.4f %.4f %.4f" % ks,
                  "Ns %.1f" % float(m.get("ns", 10.0)),
                  "d %.4f" % float(m.get("d", 1.0)),
                  "illum %d" % (2 if any(ks) else 1)]
        if tex:
            lines.append(f"map_Kd {tex}")
    return "\n".join(lines) + "\n"


def _write_one_obj(path: Path, parts: list[dict], mtl_name: str | None, scale: float, decimals: int,
                   header: Iterable[str], write_normals: bool, group_style: str) -> dict:
    chunks = ["".join(f"# {h}\n" for h in header)]
    if mtl_name:
        chunks.append(f"mtllib {mtl_name}\n")
    v_off = t_off = n_off = 0
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    info = []
    for p in parts:
        v = p["vertices"] * scale
        f = p["faces"]
        lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
        chunks.append("\n")
        if group_style in ("both", "o"):
            chunks.append(f"o {p['name']}\n")
        if group_style in ("both", "g"):
            chunks.append(f"g {p['name']}\n")
        chunks.append(_rows("v", v, decimals))
        t = n = None
        if p["uvs"] is not None:
            chunks.append(_rows("vt", p["uvs"], 6))
            t = p["uv_faces"] + 1 + t_off
        if write_normals:
            chunks.append(_rows("vn", vertex_normals(p["vertices"], f), 4))
            n = f + 1 + n_off
        if mtl_name:
            chunks.append(f"usemtl {p['material']['name']}\n")
        chunks.append("s 1\n")
        chunks.append(_face_rows(f + 1 + v_off, t, n))
        info.append(dict(name=p["name"], vertices=int(len(v)), faces=int(len(f)),
                         uvs=0 if p["uvs"] is None else int(len(p["uvs"])), material=p["material"]["name"]))
        v_off += len(v)
        n_off += len(v) if write_normals else 0
        t_off += 0 if p["uvs"] is None else len(p["uvs"])
    path.write_text("".join(chunks), encoding="ascii", newline="\n")
    return dict(path=str(path), objects=info, bounds=[lo.tolist(), hi.tolist()])


def write_obj(path, parts: Sequence[dict], unit: str = "cm", *, separate_files: bool = False,
              write_normals: bool = True, group_style: str = "both", decimals: int | None = None) -> dict:
    """Пишет один OBJ (+MTL, +текстуры рядом) для импорта в CLO 3D как Avatar.

    Каждая часть — отдельный объект (`o` + `g`) со своим `usemtl`, поэтому волосы можно
    скрыть или удалить отдельно от тела. Метры переводятся в `unit` ("mm", "cm", "m", "inch", "ft").
    Оси не меняются: Y вверх, лицо в +Z — то же, что ждёт CLO.

    separate_files=True дополнительно пишет `<имя>_body.obj` (всё, кроме волос) и
    `<имя>_hair.obj` (только волосы) с тем же MTL — самый надёжный способ спрятать волосы:
    тело импортируется как аватар, волосы добавляются отдельно и удаляются на время примерки.

    group_style: "both" (o и g), "o" или "g".
    Возвращает словарь с путями записанных файлов, масштабом и габаритами в единицах файла.
    """
    if unit not in UNITS_PER_METRE:
        raise ValueError(f"unit должен быть одним из {sorted(UNITS_PER_METRE)}, получено {unit!r}")
    if group_style not in ("both", "o", "g"):
        raise ValueError("group_style: both | o | g")
    path = Path(path)
    if path.suffix.lower() != ".obj":
        path = path.with_suffix(".obj")
    path.parent.mkdir(parents=True, exist_ok=True)
    items = _normalise(parts)
    scale = UNITS_PER_METRE[unit]
    decimals = _DECIMALS[unit] if decimals is None else int(decimals)
    stem = _safe(path.stem, "avatar")
    if stem != path.stem:
        warnings.warn(f"имя файла {path.stem!r} содержит не-ASCII символы или пробелы; "
                      f"MTL и текстуры названы {stem!r}_*")

    texture_names: dict[str, str | None] = {}
    for p in items:
        texture_names[p["name"]] = (None if p["texture"] is None
                                    else _place_texture(p["texture"], path.parent, f"{stem}_{p['name']}"))
    mtl_path = path.parent / f"{stem}.mtl"
    mtl_path.write_text(_mtl_text(items, texture_names), encoding="utf-8", newline="\n")

    height = max(float(p["vertices"][:, 1].max()) for p in items if not p["hair"]) if any(
        not p["hair"] for p in items) else max(float(p["vertices"][:, 1].max()) for p in items)
    header = [f"Avatar for CLO 3D. Units: {unit} (1 m = {scale:g} {unit}). Y up, front +Z, left +X, feet at Y=0.",
              f"Body top at {height * scale:.{decimals}f} {unit} ({height * 100:.2f} cm).",
              "Objects: " + ", ".join(p["name"] for p in items)]
    main = _write_one_obj(path, items, mtl_path.name, scale, decimals, header, write_normals, group_style)
    result: dict[str, Any] = dict(obj=str(path), mtl=str(mtl_path), unit=unit, scale=scale,
                                  textures={k: str(path.parent / v) for k, v in texture_names.items() if v},
                                  objects=main["objects"], bounds=main["bounds"], body_obj=None, hair_obj=None)
    if separate_files:
        body = [p for p in items if not p["hair"]]
        hair = [p for p in items if p["hair"]]
        if body:
            one = _write_one_obj(path.with_name(path.stem + "_body.obj"), body, mtl_path.name, scale, decimals,
                                 header[:2] + ["Body only (no hair)."], write_normals, group_style)
            result["body_obj"] = one["path"]
        if hair:
            one = _write_one_obj(path.with_name(path.stem + "_hair.obj"), hair, mtl_path.name, scale, decimals,
                                 header[:1] + ["Hair only. Same coordinates as the body file."],
                                 write_normals, group_style)
            result["hair_obj"] = one["path"]
    return result


# --------------------------------------------------------------------------------------
# GLB
# --------------------------------------------------------------------------------------
def _glb_image(texture, max_texture: int | None, jpeg_quality: int):
    """PIL.Image, которая при сохранении в GLB отдаёт заранее подготовленные байты.

    trimesh при экспорте вызывает img.save(f, format=...) и тем самым пережимает JPEG с
    качеством 75. Чтобы текстура не теряла качество, исходные байты файла (или один раз
    закодированные здесь) подставляются как есть.
    """
    from PIL import Image
    raw = None
    if isinstance(texture, (str, Path)):
        raw = Path(texture).read_bytes()
        img = Image.open(io.BytesIO(raw))
        img.load()
    else:
        img = _as_image(texture)
    resize = max_texture is not None and max(img.size) > max_texture
    if resize:
        k = max_texture / max(img.size)
        img = img.resize((max(1, round(img.width * k)), max(1, round(img.height * k))), Image.LANCZOS)
    if raw is None or resize or img.format not in ("JPEG", "PNG"):
        has_alpha = "A" in img.getbands() or "transparency" in img.info
        buf = io.BytesIO()
        if has_alpha:
            img.convert("RGBA").save(buf, format="PNG")
        else:
            img.convert("RGB").save(buf, format="JPEG", quality=jpeg_quality, subsampling=0)
        raw = buf.getvalue()
        img = Image.open(io.BytesIO(raw))
        img.load()
    payload = raw

    def save(fp, format=None, **_):  # noqa: A002 - сигнатура PIL
        want = (format or "").upper()
        if want in ("JPEG", "PNG") and want == img.format:
            fp.write(payload)
        else:
            Image.Image.save(img, fp, format=format)

    img.save = save  # type: ignore[method-assign]
    return img


def write_glb(path, parts: Sequence[dict], *, max_texture: int | None = 2048, jpeg_quality: int = 90) -> dict:
    """Пишет GLB (glTF 2.0) для просмотра: метры, Y вверх, лицо в +Z, текстуры внутри файла.

    Тело и волосы — отдельные именованные узлы и меши (имя узла = имя части), поэтому в
    приложении волосы можно выключить. Вершины дублируются только по швам развёртки,
    нормали остаются общими (шов не виден). max_texture=None — не уменьшать текстуры.
    """
    import trimesh
    from trimesh.visual.material import PBRMaterial
    from trimesh.visual.texture import TextureVisuals

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    info = []
    for p in _normalise(parts):
        m = p["material"]
        normals = vertex_normals(p["vertices"], p["faces"])
        if p["uvs"] is not None:
            v, f, uv, n, _ = split_wedges(p["vertices"], p["faces"], p["uvs"], p["uv_faces"], normals)
        else:
            v, f, uv, n = p["vertices"], p["faces"], None, normals
        image = None if p["texture"] is None else _glb_image(p["texture"], max_texture, jpeg_quality)
        has_alpha = image is not None and "A" in image.getbands()
        kd = [1.0, 1.0, 1.0] if image is not None else [float(x) for x in m.get("kd", (0.8, 0.8, 0.8))][:3]
        material = PBRMaterial(
            name=m["name"], baseColorTexture=image, baseColorFactor=kd + [float(m.get("d", 1.0))],
            metallicFactor=float(m.get("metallic", 0.0)), roughnessFactor=float(m.get("roughness", 0.9)),
            doubleSided=bool(m.get("double_sided", p["hair"])),
            alphaMode=m.get("alpha_mode", "MASK" if (has_alpha and p["hair"]) else ("BLEND" if has_alpha else "OPAQUE")))
        if material.alphaMode == "MASK":
            material.alphaCutoff = float(m.get("alpha_cutoff", 0.5))
        mesh = trimesh.Trimesh(vertices=v, faces=f, vertex_normals=n, process=False)
        # trimesh хранит UV как в OBJ (начало слева внизу) и сам переворачивает V при записи glTF.
        mesh.visual = TextureVisuals(uv=uv, material=material)
        scene.add_geometry(mesh, node_name=p["name"], geom_name=p["name"])
        info.append(dict(name=p["name"], vertices=int(len(v)), faces=int(len(f)), textured=image is not None))
    data = scene.export(file_type="glb")
    path.write_bytes(data)
    lo, hi = scene.bounds
    return dict(glb=str(path), bytes=len(data), objects=info, bounds=[lo.tolist(), hi.tolist()])


# --------------------------------------------------------------------------------------
# Инструкция для закройщика
# --------------------------------------------------------------------------------------
_UNIT_LABEL = {"mm": "mm (миллиметры)", "cm": "cm (сантиметры)", "m": "m (метры)",
               "inch": "inch (дюймы)", "ft": "ft (футы)"}


def clo_import_notes(unit: str, height_cm: float, *, obj_name: str = "avatar.obj",
                     hair_obj_name: str | None = None, body_obj_name: str | None = None) -> str:
    """Текст-инструкция: какие пункты выбрать в окне импорта OBJ в CLO 3D."""
    if unit not in UNITS_PER_METRE:
        raise ValueError(f"unit должен быть одним из {sorted(UNITS_PER_METRE)}")
    in_unit = height_cm / 100.0 * UNITS_PER_METRE[unit]
    wrong = {"mm": ("cm", 10.0), "cm": ("mm", 0.1), "m": ("mm", 0.001), "inch": ("cm", 1 / 2.54),
             "ft": ("cm", 1 / 30.48)}[unit]
    digits = {"mm": 0, "cm": 1, "m": 3, "inch": 2, "ft": 3}[unit]
    lines = [
        "ИМПОРТ АВАТАРА В CLO 3D",
        "",
        f"Файл: {obj_name} (рядом должны лежать .mtl и картинки текстур — не переименовывать, не разносить по папкам).",
        f"Единицы файла: {_UNIT_LABEL[unit]}. Рост аватара: {height_cm:.1f} см = {in_unit:.{digits}f} {unit}.",
        "Оси файла: Y вверх, лицо смотрит в +Z, стопы на нуле, центр в начале координат.",
        "",
        "Названия пунктов немного различаются по версиям CLO. Важны три вещи: тип объекта — Avatar,",
        f"единица — {unit}, оси — без изменений.",
        "",
        "Шаги:",
        "1. File → Import → OBJ (Файл → Импорт → OBJ). Выбрать файл.",
        "2. В окне Import OBJ:",
        "   • Load Type (тип загрузки): Open — если сцена пустая; Add — если в проекте уже есть одежда",
        "     (в старых версиях это отдельный пункт меню File → Import (Add) → OBJ).",
        "   • Object Type (тип объекта): Load as Avatar.",
        f"   • Scale (масштаб): выбрать единицу «{unit}», процент оставить 100 %. Auto Scale не включать.",
        "   • Axis Conversion (оси): ничего не менять — X→X, Y→Y, Z→Z, без инверсии.",
        "   • Translation / Move (смещение): 0, 0, 0. «Align Bottom to Ground» можно оставить включённым —",
        "     стопы уже стоят на нуле, аватар не сдвинется.",
        "3. Нажать OK.",
        "",
        "Проверка сразу после импорта (обязательно):",
        f"   • Измерить рост инструментом Height Measure (измерения аватара) от пола до макушки. Должно быть {height_cm:.1f} см (±0,5 см).",
        f"   • Если рост вышел {height_cm * wrong[1]:.1f} см — в окне импорта была выбрана единица «{wrong[0]}» вместо «{unit}». Импортировать заново.",
        "   • Аватар стоит на сетке пола, лицом к камере вида Front (клавиша 2), не лежит и не перевёрнут.",
        "   • Кожа цветная (текстура подхватилась). Если аватар белый — .mtl или картинка лежат не рядом с OBJ.",
        "",
        "Волосы:",
    ]
    if hair_obj_name and body_obj_name:
        lines += [
            f"   • Надёжный способ: импортировать {body_obj_name} как Avatar (шаги выше), а затем {hair_obj_name} —",
            "     теми же настройками, но Load Type: Add. Волосы придут отдельным объектом в той же точке;",
            "     на время примерки их можно удалить или скрыть, тело при этом не меняется.",
            f"   • В общем файле {obj_name} волосы — отдельный объект «hair» со своим материалом. Если CLO",
            "     склеит его с телом, на время примерки поставьте материалу волос Opacity 0 или пользуйтесь раздельными файлами.",
        ]
    else:
        lines += [
            "   • Волосы записаны отдельным объектом «hair» со своим материалом. На время примерки их можно",
            "     скрыть: выбрать материал волос в Object Browser и поставить Opacity 0, либо импортировать файл тела без волос.",
        ]
    lines += [
        "",
        "Перед симуляцией:",
        "   • Поза аватара — A-поза для пошива (руки отведены, ноги расставлены). Позу не менять: у OBJ нет скелета.",
        "   • Skin Offset аватара оставить по умолчанию (3 мм). Если ткань проваливается в тело под мышкой или",
        "     в шаге — сообщите: это дефект аватара, а не выкройки.",
        "   • Размеры Avatar Editor к OBJ-аватару не применяются: мерки заданы самой формой.",
    ]
    return "\n".join(lines) + "\n"


def export_avatar(out_dir, name: str, parts: Sequence[dict], *, unit: str = "cm", height_cm: float | None = None,
                  max_texture: int | None = 2048) -> dict:
    """Полный набор: `<name>.obj` (+_body/_hair, MTL, текстуры), `<name>.glb`, `CLO.txt`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    obj = write_obj(out_dir / f"{name}.obj", parts, unit=unit, separate_files=True)
    glb = write_glb(out_dir / f"{name}.glb", parts, max_texture=max_texture)
    if height_cm is None:
        body = [p for p in parts if not is_hair(p)] or list(parts)
        height_cm = 100.0 * max(float(np.asarray(p["vertices"])[:, 1].max()) for p in body)
    notes = clo_import_notes(unit, height_cm, obj_name=Path(obj["obj"]).name,
                             hair_obj_name=Path(obj["hair_obj"]).name if obj["hair_obj"] else None,
                             body_obj_name=Path(obj["body_obj"]).name if obj["body_obj"] else None)
    notes_path = out_dir / "CLO.txt"
    notes_path.write_text(notes, encoding="utf-8-sig", newline="\r\n")
    return dict(obj=obj, glb=glb, notes=str(notes_path), unit=unit, height_cm=float(height_cm))
