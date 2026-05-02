"""
lib/extract.py — Activation extraction via TransformerLens.

All functions accept a HookedTransformer model (transformer_lens).
No HuggingFace AutoModel usage. No plotting, no IO.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional, Union

import numpy as np

if TYPE_CHECKING:
    from transformer_lens import HookedTransformer


def _find_last_pos(tokens_1d, model) -> int:
    """Find last non-padding token position in a 1D token tensor."""
    pad_id = model.tokenizer.pad_token_id
    if pad_id is None:
        return int(tokens_1d.shape[0]) - 1
    import torch
    non_pad = (tokens_1d != pad_id).nonzero(as_tuple=True)[0]
    if len(non_pad) == 0:
        return int(tokens_1d.shape[0]) - 1
    return int(non_pad[-1].item())


def _extract_position(act, pos_spec, tokens_1d, model) -> np.ndarray:
    """
    Extract activation at a specific position.

    act: [seq_len, d_model] tensor
    pos_spec: "last", "mean", or int
    Returns: [d_model] numpy float32
    """
    if pos_spec == "last":
        pos = _find_last_pos(tokens_1d, model)
        return act[pos].cpu().float().numpy()
    elif pos_spec == "mean":
        pad_id = model.tokenizer.pad_token_id
        if pad_id is not None:
            import torch
            mask = (tokens_1d != pad_id).float()  # [seq_len]
            masked = act * mask.unsqueeze(-1)
            n_valid = mask.sum().clamp(min=1)
            return (masked.sum(dim=0) / n_valid).cpu().float().numpy()
        else:
            return act.mean(dim=0).cpu().float().numpy()
    else:
        return act[int(pos_spec)].cpu().float().numpy()


def extract_residual(
    model,
    texts: list[str],
    layers: Optional[list[int]] = None,
    position: Union[str, int] = "last",
    batch_size: int = 4,
    max_length: int = 512,
    progress_fn: Optional[Callable[[int, int], None]] = None,
) -> np.ndarray:
    """
    Extract residual stream activations at specified layers.

    Uses TransformerLens run_with_cache with names_filter for memory efficiency.

    Args:
        model: HookedTransformer instance
        texts: list of input strings
        layers: layer indices to extract; None = all layers
        position: "last" (last non-pad token), "mean" (mean across non-pad), or int
        batch_size: texts per forward pass
        max_length: truncate sequences to this length
        progress_fn: optional callback(step, total)

    Returns:
        [n_texts, n_layers_selected, d_model] float32 numpy array
    """
    import torch

    n_layers = model.cfg.n_layers
    if layers is None:
        layers = list(range(n_layers))

    target_hooks = set(f"blocks.{l}.hook_resid_post" for l in layers)
    all_acts = []
    total_batches = (len(texts) + batch_size - 1) // batch_size

    for batch_idx, batch_start in enumerate(range(0, len(texts), batch_size)):
        batch_texts = texts[batch_start:batch_start + batch_size]

        tokens = model.to_tokens(batch_texts, prepend_bos=True)
        if tokens.shape[1] > max_length:
            tokens = tokens[:, :max_length]

        with torch.no_grad():
            _, cache = model.run_with_cache(
                tokens,
                names_filter=lambda name: name in target_hooks,
            )

        for i in range(len(batch_texts)):
            layer_acts = []
            for l in layers:
                act = cache[f"blocks.{l}.hook_resid_post"][i]  # [seq_len, d_model]
                layer_acts.append(_extract_position(act, position, tokens[i], model))
            all_acts.append(np.stack(layer_acts))  # [n_layers_selected, d_model]

        del cache
        torch.cuda.empty_cache()

        if progress_fn is not None:
            progress_fn(batch_idx + 1, total_batches)

    return np.stack(all_acts)  # [n_texts, n_layers_selected, d_model]


def extract_components(
    model,
    texts: list[str],
    layers: Optional[list[int]] = None,
    position: Union[str, int] = "last",
    batch_size: int = 4,
    max_length: int = 512,
    progress_fn: Optional[Callable[[int, int], None]] = None,
) -> dict[str, np.ndarray]:
    """
    Extract residual, attention output, and MLP output at specified layers.

    Args:
        model: HookedTransformer instance
        texts: list of input strings
        layers: layer indices; None = all layers
        position: "last", "mean", or int
        batch_size: texts per forward pass
        max_length: truncate to this length
        progress_fn: optional callback(step, total)

    Returns:
        dict with keys "resid", "attn", "mlp", each [n_texts, n_layers, d_model]
    """
    import torch

    n_layers = model.cfg.n_layers
    if layers is None:
        layers = list(range(n_layers))

    # Discover actual hook names for this model
    available = set(model.hook_dict.keys())

    def _hook_name(layer: int, component: str) -> Optional[str]:
        if component == "resid":
            name = f"blocks.{layer}.hook_resid_post"
            return name if name in available else None
        elif component == "attn":
            # Prefer hook_attn_out (d_model output) over hook_result (per-head)
            for candidate in [
                f"blocks.{layer}.hook_attn_out",
                f"blocks.{layer}.attn.hook_result",
            ]:
                if candidate in available:
                    return candidate
            return None
        elif component == "mlp":
            name = f"blocks.{layer}.hook_mlp_out"
            return name if name in available else None
        return None

    target_hooks: dict[str, str] = {}  # hook_name -> component_layer_key
    for l in layers:
        for comp in ["resid", "attn", "mlp"]:
            name = _hook_name(l, comp)
            if name:
                target_hooks[name] = f"{comp}.{l}"

    hook_set = set(target_hooks.keys())

    # Storage: component -> list over texts -> list over layers -> d_model array
    comp_data: dict[str, list] = {"resid": [], "attn": [], "mlp": []}
    total_batches = (len(texts) + batch_size - 1) // batch_size

    for batch_idx, batch_start in enumerate(range(0, len(texts), batch_size)):
        batch_texts = texts[batch_start:batch_start + batch_size]

        tokens = model.to_tokens(batch_texts, prepend_bos=True)
        if tokens.shape[1] > max_length:
            tokens = tokens[:, :max_length]

        with torch.no_grad():
            _, cache = model.run_with_cache(
                tokens,
                names_filter=lambda name: name in hook_set,
            )

        for i in range(len(batch_texts)):
            for comp in ["resid", "attn", "mlp"]:
                layer_acts = []
                for l in layers:
                    name = _hook_name(l, comp)
                    if name and name in cache:
                        act = cache[name][i]  # [seq_len, d_model] or [seq_len, n_heads, d_head]
                        if act.ndim == 3:
                            # hook_result: [seq_len, n_heads, d_head] -> reshape to d_model
                            seq_len = act.shape[0]
                            act = act.reshape(seq_len, -1)
                        layer_acts.append(_extract_position(act, position, tokens[i], model))
                    else:
                        d_model = model.cfg.d_model
                        layer_acts.append(np.zeros(d_model, dtype=np.float32))
                comp_data[comp].append(np.stack(layer_acts))

        del cache
        torch.cuda.empty_cache()

        if progress_fn is not None:
            progress_fn(batch_idx + 1, total_batches)

    return {comp: np.stack(acts) for comp, acts in comp_data.items()}


def extract_attention_patterns(
    model,
    texts: list[str],
    layers: Optional[list[int]] = None,
    batch_size: int = 4,
    max_length: int = 512,
    progress_fn: Optional[Callable[[int, int], None]] = None,
) -> np.ndarray:
    """
    Extract attention patterns at specified layers.

    Args:
        model: HookedTransformer instance
        texts: list of input strings
        layers: layer indices; None = all layers
        batch_size: texts per forward pass
        max_length: truncate to this length
        progress_fn: optional callback(step, total)

    Returns:
        [n_texts, n_layers, n_heads, seq_len, seq_len] float32 array
        NOTE: seq_len is the max sequence length in the batch. Shorter sequences
        are padded with zeros in the attention dimension.
    """
    import torch

    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    if layers is None:
        layers = list(range(n_layers))

    target_hooks = set(f"blocks.{l}.attn.hook_pattern" for l in layers)

    # First pass: determine max_seq
    # We'll collect per-sample arrays and pad at the end
    all_patterns: list[np.ndarray] = []
    total_batches = (len(texts) + batch_size - 1) // batch_size

    for batch_idx, batch_start in enumerate(range(0, len(texts), batch_size)):
        batch_texts = texts[batch_start:batch_start + batch_size]

        tokens = model.to_tokens(batch_texts, prepend_bos=True)
        seq_len = min(tokens.shape[1], max_length)
        if tokens.shape[1] > max_length:
            tokens = tokens[:, :max_length]

        with torch.no_grad():
            _, cache = model.run_with_cache(
                tokens,
                names_filter=lambda name: name in target_hooks,
            )

        for i in range(len(batch_texts)):
            sample_layers = []
            for l in layers:
                hook_name = f"blocks.{l}.attn.hook_pattern"
                if hook_name in cache:
                    pat = cache[hook_name][i]  # [n_heads, seq, seq]
                    sample_layers.append(pat.cpu().float().numpy())
                else:
                    sample_layers.append(np.zeros((n_heads, seq_len, seq_len), dtype=np.float32))
            all_patterns.append(np.stack(sample_layers))  # [n_layers, n_heads, seq, seq]

        del cache
        torch.cuda.empty_cache()

        if progress_fn is not None:
            progress_fn(batch_idx + 1, total_batches)

    # Pad all patterns to the same seq_len
    max_seq = max(p.shape[-1] for p in all_patterns)
    padded = []
    for p in all_patterns:
        s = p.shape[-1]
        if s < max_seq:
            pad = np.zeros((*p.shape[:-2], max_seq, max_seq), dtype=np.float32)
            pad[..., :s, :s] = p
            padded.append(pad)
        else:
            padded.append(p)

    return np.stack(padded)  # [n_texts, n_layers, n_heads, max_seq, max_seq]
