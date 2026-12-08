"""Silhouette overlays: avatar outline drawn over the source frame."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

GREEN = (80, 220, 60)     # BGR: avatar outline
MAGENTA = (220, 60, 220)  # BGR: person outline from the matte


def overlay_frame(frame_bgr: np.ndarray, model_mask: np.ndarray, person_mask: np.ndarray | None = None,
                  label: str = "", scale: float = 0.5) -> np.ndarray:
    """Tinted where the two silhouettes disagree, outlines of both. Returns a (scaled) BGR image."""
    img = frame_bgr.copy()
    mm = model_mask.astype(bool)
    if person_mask is not None:
        pm = person_mask.astype(bool)
        only_model = mm & ~pm
        only_person = pm & ~mm
        img[only_model] = (0.45 * img[only_model] + 0.55 * np.array(GREEN)).astype(np.uint8)
        img[only_person] = (0.45 * img[only_person] + 0.55 * np.array(MAGENTA)).astype(np.uint8)
        cs, _ = cv2.findContours(pm.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, MAGENTA, 1, cv2.LINE_AA)
    cs, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, GREEN, 2, cv2.LINE_AA)
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if label:
        cv2.rectangle(img, (0, 0), (img.shape[1], 26), (255, 255, 255), -1)
        cv2.putText(img, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    return img


def grid(images: list[np.ndarray], cols: int, pad: int = 6, bg=(255, 255, 255)) -> np.ndarray:
    if not images:
        return np.zeros((10, 10, 3), np.uint8)
    h = max(i.shape[0] for i in images)
    w = max(i.shape[1] for i in images)
    rows = int(np.ceil(len(images) / cols))
    out = np.full((rows * (h + pad) + pad, cols * (w + pad) + pad, 3), bg, np.uint8)
    for k, im in enumerate(images):
        r, c = divmod(k, cols)
        y, x = pad + r * (h + pad), pad + c * (w + pad)
        out[y:y + im.shape[0], x:x + im.shape[1]] = im
    return out


def save(path: Path, img: np.ndarray, quality: int = 90) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    buf.tofile(str(path))  # works with non-ASCII paths on Windows
