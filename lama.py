"""Inpainting com a IA LaMa (big-lama em TorchScript), rodando localmente."""
import os
import threading

import numpy as np

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "big-lama.pt")
_lock = threading.Lock()
_model = _device = None


def _load():
    global _model, _device
    if _model is None:
        if not os.path.exists(MODEL):
            raise RuntimeError("modelo LaMa não encontrado em models/big-lama.pt (veja o README)")
        import torch  # importado só quando a IA é usada
        _device = "mps" if torch.backends.mps.is_available() else "cpu"
        _model = torch.jit.load(MODEL, map_location="cpu").eval().to(_device)
    return _model, _device


def inpaint(bgr, mask):
    """bgr: HxWx3 uint8 ou uint16; mask: HxW, diferente de zero onde apagar.
    Devolve float32 na mesma escala da entrada (0-255 ou 0-65535)."""
    import torch
    peak = float(np.iinfo(bgr.dtype).max)
    h, w = mask.shape
    pad = ((0, -h % 8), (0, -w % 8))  # o modelo exige múltiplos de 8
    img = np.pad(bgr[:, :, ::-1], pad + ((0, 0),), mode="symmetric")
    msk = np.pad(mask > 0, pad, mode="symmetric")
    with _lock, torch.inference_mode():
        model, device = _load()
        x = torch.from_numpy(img.astype(np.float32) / peak).permute(2, 0, 1)[None].to(device)
        m = torch.from_numpy(msk.astype(np.float32))[None, None].to(device)
        out = model(x, m)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    return (out[:h, :w, ::-1] * peak).astype(np.float32)
