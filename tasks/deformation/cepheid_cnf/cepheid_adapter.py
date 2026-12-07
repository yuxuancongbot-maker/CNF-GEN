"""Cepheid stochastic surface-deformation prior adapter (CUDA / CPU)."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _ensure_cepheid_on_path(
    source_root: str | Path, overlay_root: str | Path | None = None
) -> None:
    paths = [str(source_root)]
    if overlay_root:
        paths.insert(0, str(overlay_root))
    for p in reversed(paths):
        if p and p not in sys.path:
            sys.path.insert(0, p)


class CepheidPriorAdapter:
    """Thin adapter around the frozen Cepheid checkpoint supporting paired sampling arms."""

    def __init__(
        self,
        weights_dir: str | Path,
        source_root: str | Path,
        *,
        overlay_root: str | Path | None = None,
        device: str = "cuda",
        verify: bool = False,
    ) -> None:
        _ensure_cepheid_on_path(source_root, overlay_root)
        from cepheid.api import Cepheid

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested device='cuda' but CUDA is not available")
        self.device = device
        self.weights_dir = str(weights_dir)
        t0 = time.perf_counter()
        self.model = Cepheid.from_pretrained(self.weights_dir, device=device, verify=verify)
        self.load_seconds = time.perf_counter() - t0

    def sample_paired_arms(
        self,
        source_verts: np.ndarray,
        faces: np.ndarray,
        handle_idx: np.ndarray,
        obs_disp: np.ndarray,
        bbox_diag: float,
        *,
        n_samples: int = 8,
        n_steps: int = 30,
        seed: int = 0,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Generate paired (Harmonic, Raw, Clamp-Final, Clamp-Path) normalized displacements
        sharing the exact same noise draws and prepared graph.

        All returned arrays have shape [S, N, 3] in float64 normalized by `bbox_diag`.
        """
        from cepheid.api import _sample, tables
        from cepheid.pipeline import batch as batching
        from cepheid.pipeline import inference

        pos_f32 = np.asarray(source_verts, dtype=np.float32)
        obs_f32 = np.asarray(obs_disp, dtype=np.float32)
        ext = float((pos_f32.max(0) - pos_f32.min(0)).max()) + 1e-8
        sample = _sample(pos_f32, faces, None, handle_idx, obs_f32 / ext)
        prep = batching.prepare(
            sample,
            self.model.base,
            self.model.model_cfg.node_k,
            self.model.model_cfg.node_knn,
            dense_knn=getattr(self.model.model_cfg, "dense_knn", 0),
            canonical=getattr(self.model.model_cfg, "canonical", False),
        )
        sval = tables.scale_for(self.model.scale, prep)
        harmonic = (prep["base"][None] * ext).astype(np.float64) / bbox_diag

        timings: dict[str, float] = {}
        outputs: dict[str, np.ndarray] = {"Harmonic": harmonic}
        for arm_name, clamp_mode in [
            ("Raw", None),
            ("Clamp-Final", "final"),
            ("Clamp-Path", "path"),
        ]:
            t0 = time.perf_counter()
            out = (
                inference.generate(
                    self.model.model,
                    prep,
                    sval,
                    self.model.device,
                    residual=self.model.residual,
                    n_steps=n_steps,
                    n_samples=n_samples,
                    seed=seed,
                    clamp=clamp_mode,
                )
                * ext
            )
            if self.device == "cuda":
                torch.cuda.synchronize()
            timings[arm_name] = time.perf_counter() - t0
            outputs[arm_name] = out.astype(np.float64) / bbox_diag

        meta = {
            "device": self.device,
            "n_samples": n_samples,
            "n_steps": n_steps,
            "seed": seed,
            "s_hat_physical": float(sval) * ext,
            "timings_sec": timings,
            "cuda_device_name": (torch.cuda.get_device_name(0) if self.device == "cuda" else "cpu"),
            "env_offline": os.environ.get("HF_HUB_OFFLINE", ""),
        }
        return outputs, meta
