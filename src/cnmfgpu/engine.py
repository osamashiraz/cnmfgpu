"""
Batched NMF restarts in PyTorch (the GPU engine).

All restarts of one k are fitted at once: min ||X - W H||^2 over W, H >= 0 (Frobenius loss, as cNMF / scikit-learn), solved by fast
HALS (column-wise coordinate descent, Cichocki & Phan 2009, the update scikit-learn's 'cd' solver uses). The R restarts are stacked, so
every step is a few large matrix products instead of R small ones — the speed-up on a GPU. Initialisation as scikit-learn
init='random' (W, H = sqrt(mean(X) / k) * |N(0, 1)|, one seeded generator per restart). Every CHECK iterations a restart whose
objective fell by less than `tol` (relative) since the last check leaves the batch, so later iterations get cheaper.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

CHECK = 10
EPS = 1e-12


def pick_device(device: str = "auto") -> str:
    """'auto' -> 'cuda' if available, else 'mps' (Apple GPU), else 'cpu'. Other values are returned unchanged."""
    if device != "auto":
        return device
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def fit_restarts(X, k: int, seeds, device: str = "auto", tol: float = 1e-6, max_iter: int = 1000, dtype: str = "float32"):
    """Fit len(seeds) NMF restarts of X (cells x genes, non-negative; dense or sparse) at rank k.

    Returns (H, report): H = array (restarts, k, genes) of spectra (float64); report = dict with device, seconds, iterations per
    restart, restarts that met `tol`, and the relative error of each restart.
    """
    import torch
    dev = torch.device(pick_device(device))
    dt = getattr(torch, dtype)
    Xn = X.astype(np.float32).toarray() if sp.issparse(X) else np.asarray(X, dtype=np.float32)
    if (Xn < 0).any():
        raise ValueError("X must be non-negative")
    n, m = Xn.shape
    R = len(seeds)
    t0 = time.time()
    Xt = torch.from_numpy(Xn).to(dev, dt)
    xx = float((Xt.float() ** 2).sum())
    avg = float(np.sqrt(Xn.mean() / k))
    W = torch.empty(R, n, k, dtype=dt)
    H = torch.empty(R, k, m, dtype=dt)
    for r, s in enumerate(seeds):
        g = torch.Generator().manual_seed(int(s))
        W[r] = avg * torch.randn(n, k, generator=g).abs()
        H[r] = avg * torch.randn(k, m, generator=g).abs()
    W, H = W.to(dev), H.to(dev)

    def sync():
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()

    H_all = H.clone()
    idx = np.arange(R)
    iters = np.full(R, max_iter)
    objective = np.full(R, np.nan)
    converged = np.zeros(R, bool)
    prev = None
    sync()
    t1 = time.time()
    for it in range(1, max_iter + 1):
        r = len(idx)
        Ht = H.transpose(1, 2)
        C = (Xt @ Ht.permute(1, 0, 2).reshape(m, r * k)).reshape(n, r, k).permute(1, 0, 2)
        D = torch.bmm(H, Ht)
        for j in range(k):
            W[:, :, j] = torch.clamp(W[:, :, j] + (C[:, :, j] - torch.bmm(W, D[:, :, j:j + 1])[:, :, 0]) / (D[:, j, j, None] + EPS), min=0)
        Wt = W.transpose(1, 2)
        B = (Wt.reshape(r * k, n) @ Xt).reshape(r, k, m)
        G = torch.bmm(Wt, W)
        for j in range(k):
            H[:, j, :] = torch.clamp(H[:, j, :] + (B[:, j, :] - torch.bmm(G[:, j:j + 1, :], H)[:, 0, :]) / (G[:, j, j, None] + EPS), min=0)
        if it % CHECK == 0 or it == max_iter:
            obj = (xx - 2 * (B * H).sum((1, 2)) + (G * torch.bmm(H, H.transpose(1, 2))).sum((1, 2))).float().cpu().numpy().astype(np.float64)
            objective[idx] = obj
            done = np.zeros(r, bool) if prev is None else (prev - obj) / np.maximum(np.abs(prev), 1e-30) < tol
            converged[idx[done]] = True
            if it == max_iter:
                done[:] = True
            if done.any():
                d = torch.from_numpy(np.flatnonzero(done)).to(dev)
                H_all[torch.from_numpy(idx[done]).to(dev)] = H[d]
                iters[idx[done]] = np.minimum(iters[idx[done]], it)
                keep = torch.from_numpy(np.flatnonzero(~done)).to(dev)
                W, H, idx, obj = W[keep], H[keep], idx[~done], obj[~done]
            prev = obj
            if len(idx) == 0:
                break
    sync()
    report = {"device": dev.type, "dtype": dtype, "cells": n, "genes": m, "k": k, "restarts": R, "tol": tol, "max_iter": max_iter,
              "seconds_fit": round(time.time() - t1, 2), "seconds_total": round(time.time() - t0, 2),
              "iterations_per_restart": iters.tolist(), "restarts_converged": int(converged.sum()),
              "relative_error": np.sqrt(np.maximum(objective, 0) / xx).round(6).tolist()}
    return H_all.float().cpu().numpy().astype(np.float64), report
