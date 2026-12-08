"""Class masks inside the person: MediaPipe selfie_multiclass (Apache-2.0) on the whole frame and again on an
upscaled head crop (the model works at 256x256, the head is small in full-body frames).

Labels: 0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 other (accessories).
The head crop result replaces the full-frame labels inside the crop; everything is restricted to the person mask.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

HAIR, BODY_SKIN, FACE_SKIN, CLOTHES, OTHER = 1, 2, 3, 4, 5


class ClassSegmenter:
    def __init__(self, model_path: str | Path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        opts = vision.ImageSegmenterOptions(base_options=BaseOptions(model_asset_path=str(model_path)),
                                            output_category_mask=True, output_confidence_masks=False)
        self.seg = vision.ImageSegmenter.create_from_options(opts)

    def _run(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        lab = self.seg.segment(img).category_mask.numpy_view()
        lab = lab.reshape(lab.shape[0], lab.shape[1])
        if lab.shape != bgr.shape[:2]:
            lab = cv2.resize(lab, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        return lab.copy()

    def classes(self, bgr: np.ndarray, person: np.ndarray, kp: np.ndarray | None = None) -> np.ndarray:
        """person: bool mask; kp: (33,3) MediaPipe pose px + visibility for the head crop."""
        H, W = bgr.shape[:2]
        lab = self._run(bgr)
        if kp is not None and kp[0, 2] > 0.3:
            sh = 0.5 * (kp[11, :2] + kp[12, :2])
            nose = kp[0, :2]
            r = max(np.linalg.norm(kp[11, :2] - kp[12, :2]) * 0.9, np.linalg.norm(sh - nose) * 1.6, 40)
            cx, cy = nose[0], nose[1] - 0.15 * r
            x0, x1 = int(max(cx - r, 0)), int(min(cx + r, W))
            y0, y1 = int(max(cy - r, 0)), int(min(cy + r * 1.1, H))
            if x1 - x0 > 16 and y1 - y0 > 16:
                lab[y0:y1, x0:x1] = self._run(bgr[y0:y1, x0:x1])
        lab = lab.astype(np.uint8)
        lab[~person] = 0
        # person pixels the segmenter calls background: keep them as "other" so classes cover the whole person
        lab[person & (lab == 0)] = OTHER
        return lab
