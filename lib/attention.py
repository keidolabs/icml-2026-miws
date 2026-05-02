"""
lib/attention.py — Attention pattern analysis utilities.

Pure numpy (no torch). Operates on pre-extracted attention pattern arrays.
No plotting, no IO.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def head_sensitivity(
    patterns_pos: np.ndarray,
    patterns_neg: np.ndarray,
) -> np.ndarray:
    """
    Compute per-head JS divergence between two groups' mean attention distributions.

    Args:
        patterns_pos: [n_texts, n_layers, n_heads, seq, seq] attention patterns for positive group
        patterns_neg: [n_texts, n_layers, n_heads, seq, seq] attention patterns for negative group

    Returns:
        [n_layers, n_heads] Jensen-Shannon divergence matrix
    """
    n_layers = patterns_pos.shape[1]
    n_heads = patterns_pos.shape[2]
    sensitivity = np.zeros((n_layers, n_heads))

    # Crop to minimum seq length across both groups (padding differs between batches)
    seq_pos = patterns_pos.shape[-1]
    seq_neg = patterns_neg.shape[-1]
    s = min(seq_pos, seq_neg)

    for l in range(n_layers):
        for h in range(n_heads):
            mean_pos = patterns_pos[:, l, h, :s, :s].mean(axis=0)  # [s, s]
            mean_neg = patterns_neg[:, l, h, :s, :s].mean(axis=0)  # [s, s]

            p = mean_pos.flatten().astype(np.float64) + 1e-10
            q = mean_neg.flatten().astype(np.float64) + 1e-10
            p /= p.sum()
            q /= q.sum()

            m = (p + q) / 2
            js = 0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m))
            sensitivity[l, h] = float(js)

    return sensitivity


def attention_entropy(
    patterns: np.ndarray,
) -> np.ndarray:
    """
    Compute Shannon entropy of attention distributions.

    Args:
        patterns: [n_texts, n_layers, n_heads, seq, seq]
                  The last dimension is the distribution (over key positions).

    Returns:
        [n_texts, n_layers, n_heads] mean entropy across query positions
    """
    eps = 1e-10
    log_p = np.log(patterns.astype(np.float64) + eps)
    entropies = -np.sum(patterns * log_p, axis=-1)  # [n_texts, n_layers, n_heads, seq]
    return entropies.mean(axis=-1).astype(np.float32)  # [n_texts, n_layers, n_heads]


def token_type_attention(
    patterns: np.ndarray,
    token_masks: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Compute how much attention each head pays to each token type.

    Args:
        patterns: [n_texts, n_layers, n_heads, seq_q, seq_k]
        token_masks: dict mapping token_type_name -> [n_texts, seq_k] boolean mask.
                     Each mask indicates which key positions belong to this type.

    Returns:
        dict mapping token_type_name -> [n_texts, n_layers, n_heads]
        containing the mean attention weight paid to each token type
        (averaged over query positions).
    """
    result: dict[str, np.ndarray] = {}

    for type_name, mask in token_masks.items():
        # mask: [n_texts, seq_k]
        # patterns: [n_texts, n_layers, n_heads, seq_q, seq_k]
        # Expand mask to broadcast: [n_texts, 1, 1, 1, seq_k]
        mask_expanded = mask[:, np.newaxis, np.newaxis, np.newaxis, :]

        # Masked attention: zero out non-type positions, sum over key dim
        masked = patterns * mask_expanded  # [n_texts, n_layers, n_heads, seq_q, seq_k]
        type_attn = masked.sum(axis=-1)  # [n_texts, n_layers, n_heads, seq_q]

        # Mean over query positions
        result[type_name] = type_attn.mean(axis=-1).astype(np.float32)  # [n_texts, n_layers, n_heads]

    return result
