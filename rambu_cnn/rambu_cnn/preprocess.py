"""Tahap: resize/normalisasi -> filtering -> segmentasi warna (visualisasi)."""
import cv2
import numpy as np
from config import IMG_SIZE


def resize_raw(rgb, size=IMG_SIZE):
    """Resize ke size x size (uint8)."""
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)


def enhance(rgb):
    """Filtering: CLAHE pada kanal L (LAB) + Gaussian blur ringan."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    lab[..., 0] = clahe.apply(lab[..., 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return cv2.GaussianBlur(out, (3, 3), 0)


def normalize(rgb):
    """Normalisasi piksel ke [0,1] (float32)."""
    return rgb.astype(np.float32) / 255.0


def preprocess(rgb):
    """Return (raw32, enhanced32, tensor 1x32x32x3)."""
    raw = resize_raw(rgb)
    proc = enhance(raw)
    return raw, proc, normalize(proc)[None]


def hsv_mask(rgb):
    """Segmentasi warna merah + biru (warna dominan rambu). Untuk visualisasi,
    TIDAK dipakai sebagai input model."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    red1 = cv2.inRange(hsv, np.array([0, 80, 60]), np.array([10, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([170, 80, 60]), np.array([180, 255, 255]))
    blue = cv2.inRange(hsv, np.array([100, 100, 50]), np.array([130, 255, 255]))
    mask = red1 | red2 | blue
    k = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)


def mask_overlay(rgb, mask):
    out = rgb.copy()
    out[mask > 0] = (0.5 * out[mask > 0] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    return out


def auto_roi(rgb, margin=0.15):
    """ROI indikatif: kotak persegi di sekitar kontur terbesar pada mask warna.
    Return (x1,y1,x2,y2) pada koordinat asli, atau None."""
    h, w = rgb.shape[:2]
    s = 320 / max(h, w) if max(h, w) > 320 else 1.0
    small = cv2.resize(rgb, (int(w * s), int(h * s))) if s != 1.0 else rgb
    mask = hsv_mask(small)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.005 * small.shape[0] * small.shape[1]:
        return None
    x, y, bw, bh = cv2.boundingRect(c)
    cx, cy = (x + bw / 2) / s, (y + bh / 2) / s
    side = max(bw, bh) / s * (1 + 2 * margin)
    x1, y1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x2, y2 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    return (x1, y1, x2, y2) if x2 - x1 > 4 and y2 - y1 > 4 else None
