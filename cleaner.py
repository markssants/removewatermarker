"""Reconstrução da área da marca d'água (usada na prévia e no vídeo final)."""
import subprocess

import cv2
import numpy as np

import lama

DEFAULTS = dict(mask="rect", sensitivity=50, expand=0, feather=4, radius=4,
                algo="telea", grain=0, engine="cv")


def parse_settings(raw):
    raw = raw or {}

    def num(key, lo, hi):
        try:
            return max(lo, min(hi, int(float(raw.get(key, DEFAULTS[key])))))
        except (TypeError, ValueError):
            return DEFAULTS[key]

    return dict(
        engine="lama" if raw.get("engine") == "lama" else "cv",
        mask="auto" if raw.get("mask") == "auto" else "rect",
        algo="ns" if raw.get("algo") == "ns" else "telea",
        sensitivity=num("sensitivity", 1, 100), expand=num("expand", -10, 30),
        feather=num("feather", 0, 30), radius=num("radius", 1, 30),
        grain=num("grain", 0, 20),
    )


def read_frame(v, t):
    t = max(0.0, min(t, max(v["duration"] - 0.1, 0)))
    buf = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", v["path"], "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(buf, np.uint8).reshape(v["h"], v["w"], 3).copy()


def sample_frames(v, count=24):
    """Frames espalhados pelo vídeo, guardados para não reler a cada ajuste."""
    if "samples" not in v:
        v["samples"] = [read_frame(v, v["duration"] * (i + .5) / count) for i in range(count)]
    return v["samples"]


def logo_mask(frames, rect, sensitivity):
    """Acha o logo: são as bordas que ficam paradas enquanto o fundo se mexe."""
    x, y, w, h = rect
    gx, gy = [], []
    for f in frames:
        g = cv2.cvtColor(f[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
        gx.append(cv2.Sobel(g, cv2.CV_32F, 1, 0))
        gy.append(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    mag = cv2.magnitude(np.median(gx, axis=0).astype(np.float32),
                        np.median(gy, axis=0).astype(np.float32))
    threshold = 10 + (100 - sensitivity) * 2
    mask = (mag > threshold).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # preenche o miolo das formas encontradas
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, contours, -1, 255, cv2.FILLED)
    return mask


def prepare(v, box, rect, s):
    """Calcula uma vez a máscara de uma área; devolve None se não houver nada a apagar."""
    W, H = v["w"], v["h"]
    x, y, w, h = rect
    pad = abs(s["expand"]) + s["feather"] + s["radius"] * 2 + 8
    if s["engine"] == "lama":
        pad = max(pad, 64, max(w, h) // 2)  # a IA precisa ver bastante do entorno
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    core = np.zeros((y1 - y0, x1 - x0), np.uint8)
    inner = (slice(y - y0, y - y0 + h), slice(x - x0, x - x0 + w))
    if s["mask"] == "auto":
        frames = sample_frames(v)
        core[inner] = logo_mask(frames, rect, s["sensitivity"])
    else:
        core[inner] = 255
    if s["expand"]:
        k = abs(s["expand"]) * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        core = (cv2.dilate if s["expand"] > 0 else cv2.erode)(core, kernel)
    if not core.any():
        return None
    # alpha: 1 sobre a marca, caindo até 0 ao longo da suavização
    dist = cv2.distanceTransform(255 - core, cv2.DIST_L2, 5)
    alpha = np.clip(1 - dist / (s["feather"] + 1), 0, 1).astype(np.float32)
    mask = (alpha > 0).astype(np.uint8) * 255
    return dict(box=box, area=(slice(y0, y1), slice(x0, x1)), core=core, mask=mask,
                alpha=alpha[..., None])


def apply(frame, p, s, rng):
    """Funciona em frames de 8 bits (uint8) e de 16 bits (uint16, vídeos HDR)."""
    crop = frame[p["area"]]
    peak = float(np.iinfo(crop.dtype).max)
    k = peak / 255  # os ajustes (granulação) são medidos na escala de 8 bits
    if s["engine"] == "lama":
        out = lama.inpaint(crop, p["mask"])
    else:
        # o inpaint do OpenCV só aceita 8 bits em cor: só a área apagada passa por ele
        c8 = crop if crop.dtype == np.uint8 else np.round(crop / k).astype(np.uint8)
        flag = cv2.INPAINT_NS if s["algo"] == "ns" else cv2.INPAINT_TELEA
        out = cv2.inpaint(c8, p["mask"], s["radius"], flag).astype(np.float32) * k
    if s["grain"]:
        out += rng.normal(0, s["grain"] * k, out.shape[:2])[..., None]
    # fora da máscara alpha = 0: os pixels originais ficam intactos
    out = out * p["alpha"] + crop * (1 - p["alpha"])
    frame[p["area"]] = np.clip(out + .5, 0, peak).astype(crop.dtype)
