"""Numerical reference for prefix reuse, independent of scheduling and timings.

A tiny random decoder runs in float64 on CPU. No tokenizer, trained weights or
inference runtime are needed. The test compares logits, not generated text.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LayerKV:
    # Both arrays have shape (heads, tokens, head_width). Keys already have RoPE.
    keys: np.ndarray
    values: np.ndarray


Cache = tuple[LayerKV, ...]


def _norm(x):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def _rotate(x, start):
    """Rotate adjacent pairs, counting positions from the original sequence."""
    width = x.shape[-1]
    freq = 10000.0 ** (-np.arange(0, width, 2) / width)
    angles = np.arange(start, start + x.shape[1])[:, None] * freq
    cosine, sine = np.cos(angles), np.sin(angles)
    a, b = x[..., 0::2], x[..., 1::2]
    return np.stack((a * cosine - b * sine, a * sine + b * cosine), axis=-1).reshape(x.shape)


class TinyDecoder:
    """Pre-norm causal attention with residuals and a gated feed-forward block.

    A cache is valid only for this decoder and the exact same token prefix.
    Deliberately no prefix matching here: verify() tests what happens on a miss
    that is incorrectly treated as a hit.
    """

    heads = 4
    width = 32
    vocab = 64

    def __init__(self, seed=7):
        rng = np.random.default_rng(seed)

        def weight(rows, cols):
            return rng.standard_normal((rows, cols)) / np.sqrt(rows)

        d = self.width
        self.embedding = rng.standard_normal((self.vocab, d))
        self.blocks = [
            (weight(d, 3 * d), weight(d, d), weight(d, 4 * d), weight(2 * d, d))
            for _ in range(2)
        ]
        self.output = weight(d, self.vocab)

    def forward(self, tokens, cache: Cache = ()) -> tuple[np.ndarray, Cache]:
        """Return per-input-token logits and a new cache. Never extend in place."""
        ids = np.asarray(tokens)
        if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu"
                or np.any(ids < 0) or np.any(ids >= self.vocab)):
            raise ValueError("expected a nonempty sequence of in-vocabulary token IDs")
        if cache and len(cache) != len(self.blocks):
            raise ValueError("expected one KV pair per layer")
        n = len(ids)
        start = cache[0].keys.shape[1] if cache else 0
        head_width = self.width // self.heads
        causal = np.arange(start + n) <= np.arange(start, start + n)[:, None]
        x = self.embedding[ids]
        result = []
        for i, (qkv, projection, gate_up, down) in enumerate(self.blocks):
            q, k, v = (_norm(x) @ qkv).reshape(n, 3, self.heads, head_width).transpose(1, 2, 0, 3)
            q, k = _rotate(q, start), _rotate(k, start)
            if cache:
                past = cache[i]
                if past.keys.shape != (self.heads, start, head_width) or past.values.shape != past.keys.shape:
                    raise ValueError("inconsistent cached positions or head dimensions")
                k = np.concatenate((past.keys, k), axis=1)
                v = np.concatenate((past.values, v), axis=1)
            k.setflags(write=False)
            v.setflags(write=False)
            result.append(LayerKV(k, v))
            scores = q @ k.swapaxes(-2, -1) / np.sqrt(head_width)
            scores = np.where(causal, scores, -np.inf)
            probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
            probs /= probs.sum(axis=-1, keepdims=True)
            context = (probs @ v).transpose(1, 0, 2).reshape(n, self.width)
            x = x + context @ projection
            gate, up = np.split(_norm(x) @ gate_up, 2, axis=-1)
            x = x + ((gate / (1.0 + np.exp(-gate))) * up) @ down
        return _norm(x) @ self.output, tuple(result)


def verify() -> dict:
    """Compare two branches against full prefill, plus a same-length wrong prefix."""
    model = TinyDecoder()
    prefix = [5, 11, 9, 3, 14, 8, 19]
    branches = ([7, 2, 4, 21, 15], [6, 3, 9, 17])
    initial, shared = model.forward(prefix)
    _, wrong = model.forward([1] + prefix[1:])
    errors = []
    controls = []
    for suffix in branches:
        full, _ = model.forward(prefix + suffix)
        batched, _ = model.forward(suffix, shared)
        errors.append(np.abs(full - np.vstack((initial, batched))).max())
        cache = shared
        for pos, token in enumerate(suffix, start=len(prefix)):
            single, cache = model.forward([token], cache)
            errors.append(np.abs(full[pos] - single[0]).max())
        corrupt, _ = model.forward(suffix, wrong)
        controls.append(np.abs(full[len(prefix):] - corrupt).max())
    error, control = float(max(errors)), float(min(controls))
    tolerance = 1e-10
    return {
        "max_abs_error": error,
        "negative_control_error": control,
        "tolerance": tolerance,
        "passed": bool(error <= tolerance and control > 1e-4),
        "prefix_tokens": len(prefix),
        "branches": len(branches),
        "decode_steps": sum(map(len, branches)),
        "dtype": "float64",
    }
