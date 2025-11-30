"""
Engine 0: Visual CNN Engine (The Eyes)

Requires a trained Torch model path (set via argument or AURA_CNN_MODEL_PATH). Set
`allow_dummy=True` only for dev/testing; live usage should load the real model.
"""

from __future__ import annotations

import os
import uuid
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import warnings

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover - optional dependency
    torch = None  # type: ignore
    nn = None  # type: ignore

try:  # pragma: no cover - optional dependency
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None  # type: ignore


class VisualCNNEngine:
    def __init__(
        self,
        model_path: str | None = None,
        image_size: Tuple[int, int] = (64, 64),
        *,
        allow_dummy: bool = False,
        output_dir: str | None = None,
        save_images: Optional[bool] = None,
    ) -> None:
        """
        Args:
            model_path: Path to Torch JIT module (.pt/.pth). Defaults to AURA_CNN_MODEL_PATH.
            image_size: Reserved for future chart rendering pipeline.
            allow_dummy: If False (default), raises when no model is available.
            output_dir: When set, rendered chart snapshots with overlays are persisted for reconciliation/brain training.
            save_images: If False, skip PNG rendering (keep embeddings only). Env override: AURA_VISUAL_SAVE_IMAGES=0/1.
        """
        self.image_size = image_size
        self.embedding_dim = 128
        self.pattern_tags = ["MODEL_PATTERN"]
        env_output_dir = os.getenv("AURA_VISUAL_OUTPUT_DIR")
        self.output_dir = output_dir or env_output_dir
        self.manifest: List[Dict[str, object]] = []
        env_save = os.getenv("AURA_VISUAL_SAVE_IMAGES")
        if save_images is None and env_save is not None:
            save_images = env_save not in ("0", "false", "False", "")
        self.save_images = True if save_images is None else bool(save_images)

        resolved_path = model_path or os.getenv("AURA_CNN_MODEL_PATH")
        self.model: Optional[nn.Module] = None

        if resolved_path and torch is not None:
            try:
                if resolved_path.endswith(".pt"):
                    self.model = torch.jit.load(resolved_path, map_location="cpu")
                else:
                    self.model = torch.load(resolved_path, map_location="cpu")
                self.model.eval()
                self.pattern_tags = ["CNN_PATTERN"]
            except Exception as exc:  # pragma: no cover - best effort load
                raise RuntimeError(f"Failed to load CNN model at {resolved_path}: {exc}") from exc

        if self.model is None and not allow_dummy:
            raise RuntimeError(
                "VisualCNNEngine requires a trained model. "
                "Set AURA_CNN_MODEL_PATH or pass model_path."
            )
        if self.model is None and allow_dummy:
            print("VisualCNNEngine running in DUMMY mode (no CNN model).")

        if self.output_dir:
            os.makedirs(self.output_dir, exist_ok=True)

    def _to_tensor(self, ohlcv_data: pd.DataFrame) -> Optional["torch.Tensor"]:
        if self.model is None or torch is None:
            return None
        arr = ohlcv_data[["open", "high", "low", "close"]].to_numpy(dtype=np.float32)
        if arr.ndim != 2:
            return None
        arr = arr.T  # shape (4, seq)
        arr = (arr - arr.mean(axis=1, keepdims=True)) / (arr.std(axis=1, keepdims=True) + 1e-6)
        tensor = torch.from_numpy(arr).unsqueeze(0)  # shape (1, 4, seq)
        return tensor

    def process_ohlcv_data(
        self,
        ohlcv_data: pd.DataFrame,
        overlays: Optional[Dict[str, object]] = None,
        *,
        save_image: bool = True,
    ) -> Tuple[np.ndarray, str, str, Optional[str]]:
        if self.model is not None and torch is not None:
            with torch.no_grad():
                tensor = self._to_tensor(ohlcv_data)
                if tensor is not None:
                    emb = self.model(tensor)
                    if isinstance(emb, (list, tuple)):
                        emb = emb[0]
                    emb = emb.detach().cpu().numpy().reshape(-1).astype(np.float32)
                    image_id = str(uuid.uuid4())
                    image_path = self._render_image(ohlcv_data, image_id, overlays) if save_image else None
                    self._record_manifest(image_id, image_path, overlays, ohlcv_data)
                    return emb, "CNN_PATTERN", image_id, image_path

        # Dummy fallback (dev mode only)
        cnn_embedding = np.random.rand(self.embedding_dim).astype(np.float32)
        image_id = str(uuid.uuid4())
        image_path = self._render_image(ohlcv_data, image_id, overlays) if save_image else None
        self._record_manifest(image_id, image_path, overlays, ohlcv_data)
        return cnn_embedding, "DUMMY_PATTERN", image_id, image_path

    def find_similar_patterns(self, current_embedding: np.ndarray, top_n: int = 5) -> List[Dict]:
        # Placeholder; real impl would use a vector index
        return []

    # --- Rendering + manifest helpers -----------------------------------------
    def _render_image(
        self,
        ohlcv_data: pd.DataFrame,
        image_id: str,
        overlays: Optional[Dict[str, object]],
    ) -> Optional[str]:
        if not self.output_dir or plt is None:
            return None
        try:
            fig, ax = plt.subplots(figsize=(6, 3))
            df = ohlcv_data.copy()
            df = df.tail(120)
            df.reset_index(drop=True, inplace=True)
            x = np.arange(len(df))
            for idx, row in df.iterrows():
                color = "#2ecc71" if row["close"] >= row["open"] else "#e74c3c"
                ax.plot([idx, idx], [row["low"], row["high"]], color=color, linewidth=1)
                ax.add_patch(
                    plt.Rectangle(
                        (idx - 0.3, min(row["open"], row["close"])),
                        0.6,
                        abs(row["close"] - row["open"]),
                        color=color,
                        alpha=0.8,
                    )
                )
            if overlays:
                fvg_low = overlays.get("ict.fvg_low")
                fvg_high = overlays.get("ict.fvg_high")
                if fvg_low is not None and fvg_high is not None:
                    ax.axhspan(fvg_low, fvg_high, color="#f1c40f", alpha=0.2, label="FVG")
                session_killzone = overlays.get("time.session_killzone")
                if session_killzone and session_killzone != "NONE":
                    ax.set_title(session_killzone)
            ax.set_xlim(-1, len(df))
            ax.grid(alpha=0.2)
            ax.set_facecolor("#0b0e11")
            fig.patch.set_facecolor("#0b0e11")
            image_path = os.path.join(self.output_dir, f"{image_id}.png")
            fig.tight_layout()
            fig.savefig(image_path, dpi=120)
            plt.close(fig)
            return image_path
        except Exception as exc:  # pragma: no cover - best effort
            warnings.warn(f"visual render failed: {exc}")
            return None

    def _record_manifest(
        self,
        image_id: str,
        image_path: Optional[str],
        overlays: Optional[Dict[str, object]],
        ohlcv_data: pd.DataFrame,
    ) -> None:
        start_ts = ohlcv_data.index[0].isoformat() if len(ohlcv_data.index) else None
        end_ts = ohlcv_data.index[-1].isoformat() if len(ohlcv_data.index) else None
        self.manifest.append(
            {
                "image_id": image_id,
                "path": image_path,
                "start": start_ts,
                "end": end_ts,
                "overlays": overlays or {},
            }
        )
