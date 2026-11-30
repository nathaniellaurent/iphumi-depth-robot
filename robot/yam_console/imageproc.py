"""One image pipeline for training and inference: named presets that turn a full-resolution camera frame into what a
model sees, and offline-only augmentations on top.

Recordings keep the camera's full-resolution video (bridge/camera_stream.py). Everything smaller is derived from it
here, so a different size, crop or model needs no re-recording (``python -m yam_console.frames``). Live inference must
call ``preprocess`` with the same preset on the same full-resolution frame, so a policy never sees images made
differently from the ones it was trained on. Augmentations are for training data only and never run live.

Only numpy and OpenCV: it runs in .venv-lerobot, with the camera and the policy.

    rgb = preprocess(full_res_rgb, "policy_224")                  # train and infer alike
    rgb = augment(rgb, ["color_jitter", "shift"], rng)             # offline only
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Sequence

import numpy as np


@dataclass(frozen=True)
class Preset:
    """How a full-resolution RGB frame becomes model input.

    ``crop``: "center" crops the frame to the output's aspect ratio before resizing (no stretching); "none" resizes the
    whole frame (stretching if the aspect ratios differ). ``size``: (width, height); a None height keeps the frame's
    aspect ratio. Resizing down uses area averaging (sharp, no aliasing); up, cubic.
    """

    size: tuple
    crop: str = "center"
    note: str = ""


PRESETS: Dict[str, Preset] = {
    "preview_480": Preset((480, None), "none", "what the console's UI shows: 480 px wide, aspect kept"),
    "policy_224": Preset((224, 224), "center", "224 x 224 centre crop: pi0.5 / SigLIP-style vision encoders"),
    "policy_256": Preset((256, 256), "center", "256 x 256 centre crop"),
    "act_96": Preset((96, 96), "center", "96 x 96 centre crop: small policies (ACT, diffusion) for quick runs"),
    "half_4x3": Preset((960, 720), "center", "half resolution, 4:3"),
}


def preprocess(rgb: np.ndarray, preset: str | Preset) -> np.ndarray:
    """A full-resolution RGB uint8 frame [h, w, 3] -> the preset's model input, RGB uint8."""
    import cv2

    p = PRESETS[preset] if isinstance(preset, str) else preset
    img = np.asarray(rgb)
    h, w = img.shape[:2]
    out_w, out_h = p.size
    if out_h is None:
        out_h = int(round(h * out_w / w))
    if p.crop == "center":
        target = out_w / out_h
        if w / h > target:  # too wide: trim the sides
            cw = int(round(h * target))
            x0 = (w - cw) // 2
            img = img[:, x0 : x0 + cw]
        elif w / h < target:  # too tall: trim top and bottom
            ch = int(round(w / target))
            y0 = (h - ch) // 2
            img = img[y0 : y0 + ch]
    shrinking = img.shape[1] > out_w
    return cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC)


# ---------------------------------------------------------------------- augmentation (offline only)

def _color_jitter(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Brightness, contrast and saturation, each scaled by up to +-15 %."""
    x = img.astype(np.float32)
    x = x * rng.uniform(0.85, 1.15)  # brightness
    mean = x.mean(axis=(0, 1), keepdims=True)
    x = (x - mean) * rng.uniform(0.85, 1.15) + mean  # contrast
    gray = x.mean(axis=2, keepdims=True)
    x = (x - gray) * rng.uniform(0.85, 1.15) + gray  # saturation
    return np.clip(x, 0, 255).astype(np.uint8)


def _shift(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Translate by up to 4 % of the size each way, edges repeated (a mild random crop that keeps the size)."""
    import cv2

    h, w = img.shape[:2]
    dx, dy = rng.uniform(-0.04, 0.04) * w, rng.uniform(-0.04, 0.04) * h
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _blur(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A slight Gaussian blur, half the time: motion and focus vary between the phone's frames."""
    import cv2

    if rng.random() < 0.5:
        return img
    return cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.0))


AUGMENTATIONS: Dict[str, Callable[[np.ndarray, np.random.Generator], np.ndarray]] = {
    "color_jitter": _color_jitter,
    "shift": _shift,
    "blur": _blur,
}


def augment(rgb: np.ndarray, names: Sequence[str], rng: np.random.Generator) -> np.ndarray:
    """Apply the named augmentations in order. Training data only: never call this on live frames."""
    out = rgb
    for name in names:
        if name not in AUGMENTATIONS:
            raise ValueError(f"no augmentation {name!r}; known: {', '.join(AUGMENTATIONS)}")
        out = AUGMENTATIONS[name](out, rng)
    return out
