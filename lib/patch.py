"""
lib/patch.py — Activation patching via TransformerLens hooks.

All functions use run_with_hooks() for in-place activation patching.
No plotting, no IO.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional, Union

import numpy as np

if TYPE_CHECKING:
    from transformer_lens import HookedTransformer


def _find_last_pos(tokens_1d, model) -> int:
    """Find last non-padding token position."""
    pad_id = model.tokenizer.pad_token_id
    if pad_id is None:
        return int(tokens_1d.shape[0]) - 1
    import torch
    non_pad = (tokens_1d != pad_id).nonzero(as_tuple=True)[0]
    if len(non_pad) == 0:
        return int(tokens_1d.shape[0]) - 1
    return int(non_pad[-1].item())


def patch_residual(
    model,
    clean_text: str,
    patch_text: str,
    layer: int,
    position: Union[str, int] = "last",
    metric_fn: Optional[Callable] = None,
) -> dict:
    """
    Patch the residual stream of clean_text with activations from patch_text at a given layer.

    The source activations come from running patch_text through the model.
    The patch is injected into the clean run at the specified layer and position.

    Args:
        model: HookedTransformer
        clean_text: the "clean" input to patch into
        patch_text: the "patch" input whose activations are injected
        layer: which layer's residual stream to patch
        position: "last", "mean", or int token index
        metric_fn: optional callable(clean_logits, patched_logits) -> dict.
                   If None, returns {"patched_logits": np.ndarray}.

    Returns:
        dict from metric_fn, or {"patched_logits": [vocab_size] numpy array}
    """
    import torch

    hook_name = f"blocks.{layer}.hook_resid_post"

    # Get source activations from patch_text
    patch_tokens = model.to_tokens(patch_text, prepend_bos=True)
    with torch.no_grad():
        _, patch_cache = model.run_with_cache(
            patch_tokens,
            names_filter=lambda n: n == hook_name,
        )
    source_act = patch_cache[hook_name]  # [1, seq, d_model]

    # Resolve position for clean run
    clean_tokens = model.to_tokens(clean_text, prepend_bos=True)

    if position == "last":
        clean_pos = _find_last_pos(clean_tokens[0], model)
        patch_pos = _find_last_pos(patch_tokens[0], model)
    elif position == "mean":
        clean_pos = "mean"
        patch_pos = "mean"
    else:
        clean_pos = int(position)
        patch_pos = int(position)

    def patch_hook(activation, hook):
        # activation: [batch, seq, d_model]
        if clean_pos == "mean":
            # patch mean activation across all positions
            patch_mean = source_act[0].mean(dim=0)  # [d_model]
            activation[0, :, :] = patch_mean.unsqueeze(0)
        else:
            src_pos = min(patch_pos, source_act.shape[1] - 1)
            tgt_pos = min(clean_pos, activation.shape[1] - 1)
            activation[0, tgt_pos, :] = source_act[0, src_pos, :]
        return activation

    with torch.no_grad():
        patched_logits = model.run_with_hooks(
            clean_tokens,
            fwd_hooks=[(hook_name, patch_hook)],
        )

    if metric_fn is not None:
        with torch.no_grad():
            clean_logits = model(clean_tokens)
        return metric_fn(clean_logits, patched_logits)

    return {"patched_logits": patched_logits[0, -1].cpu().float().numpy()}


def patch_sweep(
    model,
    clean_texts: list[str],
    patch_texts: list[str],
    layers: Optional[list[int]] = None,
    metric_fn: Optional[Callable] = None,
    position: Union[str, int] = "last",
    progress_fn: Optional[Callable[[int, int], None]] = None,
) -> dict[int, list]:
    """
    Run activation patching sweep across multiple layers and text pairs.

    Args:
        model: HookedTransformer
        clean_texts: list of clean input strings
        patch_texts: list of patch input strings (same length as clean_texts)
        layers: layer indices to sweep; None = all layers
        metric_fn: passed to patch_residual for each patch
        position: token position to patch
        progress_fn: optional callback(step, total)

    Returns:
        dict mapping layer_index -> list of per-pair patch results
    """
    if layers is None:
        layers = list(range(model.cfg.n_layers))

    assert len(clean_texts) == len(patch_texts), \
        "clean_texts and patch_texts must have equal length"

    total = len(layers) * len(clean_texts)
    done = 0
    results: dict[int, list] = {l: [] for l in layers}

    for layer in layers:
        for clean, patch in zip(clean_texts, patch_texts):
            result = patch_residual(model, clean, patch, layer, position, metric_fn)
            results[layer].append(result)
            done += 1
            if progress_fn is not None:
                progress_fn(done, total)

    return results


def patch_component(
    model,
    clean_text: str,
    patch_text: str,
    layer: int,
    component: str = "resid",
    head: Optional[int] = None,
    position: Union[str, int] = "last",
) -> dict:
    """
    Patch a specific component (residual, attention, or MLP) at a given layer.

    Args:
        model: HookedTransformer
        clean_text: the clean input
        patch_text: the patch input (source of activations)
        layer: transformer layer index
        component: "resid", "attn", or "mlp"
        head: attention head index (only used when component="attn")
        position: "last", "mean", or int

    Returns:
        {"patched_logits": [vocab_size] numpy array}
    """
    import torch

    available = set(model.hook_dict.keys())

    if component == "resid":
        hook_name = f"blocks.{layer}.hook_resid_post"
    elif component == "attn":
        # Prefer hook_attn_out (d_model) over per-head hook_result
        for candidate in [f"blocks.{layer}.hook_attn_out", f"blocks.{layer}.attn.hook_result"]:
            if candidate in available:
                hook_name = candidate
                break
        else:
            raise ValueError(f"No attention output hook found for layer {layer}")
    elif component == "mlp":
        hook_name = f"blocks.{layer}.hook_mlp_out"
        if hook_name not in available:
            raise ValueError(f"No MLP output hook found for layer {layer}")
    else:
        raise ValueError(f"Unknown component: {component!r}. Use 'resid', 'attn', or 'mlp'.")

    patch_tokens = model.to_tokens(patch_text, prepend_bos=True)
    with torch.no_grad():
        _, patch_cache = model.run_with_cache(
            patch_tokens,
            names_filter=lambda n: n == hook_name,
        )
    source_act = patch_cache[hook_name]  # [1, seq, d_model] or [1, seq, n_heads, d_head]

    clean_tokens = model.to_tokens(clean_text, prepend_bos=True)

    if position == "last":
        clean_pos = _find_last_pos(clean_tokens[0], model)
        patch_pos = _find_last_pos(patch_tokens[0], model)
    elif position == "mean":
        clean_pos = "mean"
        patch_pos = "mean"
    else:
        clean_pos = int(position)
        patch_pos = int(position)

    def component_hook(activation, hook):
        if clean_pos == "mean":
            src_mean = source_act[0].mean(dim=0)
            activation[0, :] = src_mean.unsqueeze(0)
        else:
            tgt_pos = min(clean_pos, activation.shape[1] - 1)
            src_p = min(patch_pos, source_act.shape[1] - 1)
            if head is not None and activation.ndim >= 4:
                # Per-head patching: activation [batch, seq, n_heads, d_head]
                activation[0, tgt_pos, head, :] = source_act[0, src_p, head, :]
            else:
                activation[0, tgt_pos] = source_act[0, src_p]
        return activation

    with torch.no_grad():
        patched_logits = model.run_with_hooks(
            clean_tokens,
            fwd_hooks=[(hook_name, component_hook)],
        )

    return {"patched_logits": patched_logits[0, -1].cpu().float().numpy()}
