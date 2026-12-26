"""SentenceTransformer adapter for local or HuggingFace models.

Wraps any SentenceTransformer-compatible model (local path or HF model ID).
Supports Matryoshka dimension truncation and disk caching.

Usage:
    >>> from foodeval.adapters.sentence_transformer import SentenceTransformerAdapter
    >>> adapter = SentenceTransformerAdapter("BAAI/bge-m3", truncate_dim=384)  # doctest: +SKIP
    >>> embeddings = adapter.encode(["butter chicken", "paneer tikka"])  # doctest: +SKIP
    >>> embeddings.shape  # doctest: +SKIP
    (2, 384)
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from foodeval.adapters.base import load_cache, save_cache

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None  # type: ignore[assignment,misc]


def _model_fingerprint(model_name_or_path: str) -> str:
    """Identify the exact model behind a name, for the embedding cache.

    Folder names such as ``final`` repeat across training runs, and a folder can
    be overwritten by a later run. A local model is therefore identified by its
    full path plus the size and modification time of its files.
    """
    path = Path(model_name_or_path)
    parts = [model_name_or_path]
    if path.is_dir():
        root = path.resolve()
        parts = [str(root)]
        # os.walk, because rglob skips folders that are symlinks
        files = (Path(d, name) for d, _, names in os.walk(root, followlinks=True) for name in names)
        for file in sorted(f for f in files if f.is_file()):
            info = file.stat()
            parts.append(f"{file.relative_to(root)}:{info.st_size}:{info.st_mtime_ns}")
    return hashlib.sha256("\0".join(parts).encode("utf-8", "surrogateescape")).hexdigest()[:12]


class SentenceTransformerAdapter:
    """Adapter for sentence-transformers models.

    Args:
        model_name_or_path: HuggingFace model ID or local directory path.
        truncate_dim: If set, truncate embeddings to this dimension
            (Matryoshka). Must be <= the model's native dimension.
        device: PyTorch device string (e.g. "cuda", "cpu", "mps").
            If None, sentence-transformers picks automatically.
    """

    def __init__(
        self,
        model_name_or_path: str,
        truncate_dim: int | None = None,
        device: str | None = None,
    ) -> None:
        if SentenceTransformer is None:
            raise ImportError(
                "sentence-transformers is required for SentenceTransformerAdapter. "
                "Install it with: pip install 'foodeval[local]'"
            )

        kwargs: dict = {"trust_remote_code": True}
        if truncate_dim is not None:
            kwargs["truncate_dim"] = truncate_dim
        if device is not None:
            kwargs["device"] = device

        self._model = SentenceTransformer(model_name_or_path, **kwargs)
        self._model_name = model_name_or_path
        self._truncate_dim = truncate_dim
        self._cache_name = f"{self.name}-{_model_fingerprint(model_name_or_path)}"

    def encode(
        self,
        texts: list[str],
        batch_size: int = 64,
        normalize: bool = True,
    ) -> np.ndarray:
        """Encode texts to embeddings.

        Args:
            texts: Input strings to encode.
            batch_size: Number of texts per forward pass.
            normalize: Whether to L2-normalize the output vectors.

        Returns:
            Float32 array of shape (N, D).
        """
        cached = load_cache(self._cache_name, self.dimension, texts)
        if cached is not None:
            return cached

        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        embeddings: np.ndarray = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        embeddings = embeddings.astype(np.float32)
        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"{self._model_name} produced {embeddings.shape[1]}d "
                f"embeddings but adapter reports dimension {self.dimension}. "
                "A truncate_dim larger than the model's native width is "
                "not supported."
            )
        save_cache(self._cache_name, self.dimension, texts, embeddings)
        return embeddings

    def encode_queries(
        self,
        texts: list[str],
        batch_size: int = 64,
        normalize: bool = True,
    ) -> np.ndarray:
        """Encode retrieval queries using the model's configured 'query' prompt when set."""
        prompts = getattr(self._model, "prompts", None)
        q_prefix = prompts.get("query", "") if isinstance(prompts, dict) else ""
        if not q_prefix:
            return self.encode(texts, batch_size=batch_size, normalize=normalize)

        cache_name = f"{self._cache_name}__query"
        cached = load_cache(cache_name, self.dimension, texts)
        if cached is not None:
            return cached

        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        prefixed = [f"{q_prefix}{t}" for t in texts]
        embeddings: np.ndarray = self._model.encode(
            prefixed,
            batch_size=batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"{self._model_name} produced {embeddings.shape[1]}d "
                f"embeddings but adapter reports dimension {self.dimension}."
            )
        save_cache(cache_name, self.dimension, texts, embeddings)
        return embeddings

    def encode_documents(
        self,
        texts: list[str],
        batch_size: int = 64,
        normalize: bool = True,
    ) -> np.ndarray:
        """Encode retrieval corpus documents (unprefixed document space)."""
        return self.encode(texts, batch_size=batch_size, normalize=normalize)

    @property
    def dimension(self) -> int:
        """Embedding dimension (after truncation if applied)."""
        dim = self._model.get_sentence_embedding_dimension()
        if dim is None:
            raise RuntimeError(
                f"Model {self._model_name} did not report an embedding dimension."
            )
        return int(dim)

    @property
    def name(self) -> str:
        """Human-readable model name for leaderboard display."""
        path = Path(self._model_name)
        base = self._model_name.split("/")[-1]
        if path.is_dir():
            base = path.name if path.name not in {"", ".."} else path.resolve().name
        if self._truncate_dim is not None:
            return f"{base}-{self._truncate_dim}d"
        return base
