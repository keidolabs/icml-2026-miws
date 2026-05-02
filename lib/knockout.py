"""
lib/knockout.py — Layer ablation (zero / mean knockout) via TransformerLens.

Ablates a layer's residual stream and extracts downstream activations.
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


def knockout_layer(
    model,
    texts: list[str],
    layer: int,
    method: str = "zero",
    mean_cache: Optional[np.ndarray] = None,
    position: Union[str, int] = "last",
    batch_size: int = 4,
    max_length: int = 512,
    progress_fn: Optional[Callable[[int, int], None]] = None,
) -> np.ndarray:
    """
    Apply ablation at a given layer and return downstream residual activations.

    Ablates `blocks.{layer}.hook_resid_post` and captures all subsequent layers.
    Uses run_with_hooks with simultaneous ablation + capture hooks.

    Args:
        model: HookedTransformer
        texts: input strings
        layer: layer to ablate (post-residual)
        method: "zero" (zero out) or "mean" (replace with mean_cache)
        mean_cache: [d_model] array used when method="mean"; required if method="mean"
        position: token position to extract from downstream layers
        batch_size: texts per forward pass
        max_length: truncate sequences to this length
        progress_fn: optional callback(step, total)

    Returns:
        [n_texts, n_downstream_layers, d_model] float32 array
        n_downstream_layers = model.cfg.n_layers - layer - 1
    """
    import torch

    if method == "mean" and mean_cache is None:
        raise ValueError("method='mean' requires mean_cache to be provided")

    n_layers = model.cfg.n_layers
    downstream_layers = list(range(layer + 1, n_layers))

    if not downstream_layers:
        # Ablating last layer — no downstream layers
        return np.zeros((len(texts), 0, model.cfg.d_model), dtype=np.float32)

    ablation_hook_name = f"blocks.{layer}.hook_resid_post"
    downstream_hooks = [f"blocks.{l}.hook_resid_post" for l in downstream_layers]
    all_hook_names = set(downstream_hooks)

    if method == "mean":
        mean_tensor_np = mean_cache
    else:
        mean_tensor_np = None

    all_acts = []
    total_batches = (len(texts) + batch_size - 1) // batch_size

    for batch_idx, batch_start in enumerate(range(0, len(texts), batch_size)):
        batch_texts = texts[batch_start:batch_start + batch_size]
        batch_n = len(batch_texts)

        tokens = model.to_tokens(batch_texts, prepend_bos=True)
        if tokens.shape[1] > max_length:
            tokens = tokens[:, :max_length]

        captured: dict[str, object] = {}

        def make_ablation_hook(mean_np):
            def ablation_hook(activation, hook):
                if method == "zero":
                    activation[:] = 0.0
                else:
                    mean_t = torch.tensor(mean_np, dtype=activation.dtype, device=activation.device)
                    activation[:] = mean_t.unsqueeze(0).unsqueeze(0)
                return activation
            return ablation_hook

        def make_capture_hook(name):
            def capture_hook(activation, hook):
                captured[name] = activation.detach().cpu().float()
                return activation
            return capture_hook

        fwd_hooks = [(ablation_hook_name, make_ablation_hook(mean_tensor_np))]
        fwd_hooks += [(hn, make_capture_hook(hn)) for hn in downstream_hooks]

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)

        for i in range(batch_n):
            layer_acts = []
            for l in downstream_layers:
                hn = f"blocks.{l}.hook_resid_post"
                if hn in captured:
                    act = captured[hn][i]  # [seq_len, d_model]
                    if position == "last":
                        pos = _find_last_pos(tokens[i], model)
                        vec = act[pos].numpy()
                    elif position == "mean":
                        vec = act.mean(dim=0).numpy()
                    else:
                        vec = act[int(position)].numpy()
                    layer_acts.append(vec)
                else:
                    layer_acts.append(np.zeros(model.cfg.d_model, dtype=np.float32))
            all_acts.append(np.stack(layer_acts))  # [n_downstream, d_model]

        if progress_fn is not None:
            progress_fn(batch_idx + 1, total_batches)

    return np.stack(all_acts)  # [n_texts, n_downstream_layers, d_model]


def knockout_sweep(
    model,
    texts: list[str],
    labels: np.ndarray,
    probe_fn: Callable[[np.ndarray, np.ndarray], float],
    layers: Optional[list[int]] = None,
    method: str = "zero",
    baseline_auroc: Optional[float] = None,
    batch_size: int = 4,
    position: Union[str, int] = "last",
    progress_fn: Optional[Callable[[int, int], None]] = None,
) -> dict[int, dict]:
    """
    Sweep layer knockout and evaluate downstream probe AUROC.

    For each knocked-out layer, extracts activations at the final layer
    (or all downstream layers) and measures probe performance.

    Args:
        model: HookedTransformer
        texts: input strings
        labels: [n_texts] class labels
        probe_fn: callable(X, y) -> float AUROC. X is [n_texts, d_model].
        layers: layers to knock out; None = all except last
        method: "zero" or "mean" (mean requires pre-computed mean)
        baseline_auroc: if provided, included in each result dict
        batch_size: texts per forward pass
        position: token position for downstream extraction
        progress_fn: optional callback(step, total)

    Returns:
        dict mapping knocked_layer -> {
            "auroc": float,
            "delta": float (auroc - baseline if baseline provided else None),
            "n_downstream": int,
        }
    """
    n_layers = model.cfg.n_layers
    if layers is None:
        layers = list(range(n_layers - 1))  # skip last (nothing downstream)

    results: dict[int, dict] = {}
    total = len(layers)

    for i, layer in enumerate(layers):
        downstream_acts = knockout_layer(
            model, texts, layer,
            method=method,
            position=position,
            batch_size=batch_size,
        )
        # n_downstream = downstream_acts.shape[1]
        if downstream_acts.shape[1] == 0:
            results[layer] = {
                "auroc": float("nan"),
                "delta": None,
                "n_downstream": 0,
            }
        else:
            # Use last downstream layer's activations
            X_last = downstream_acts[:, -1, :]  # [n_texts, d_model]
            auroc = probe_fn(X_last, labels)
            delta = (auroc - baseline_auroc) if baseline_auroc is not None else None
            results[layer] = {
                "auroc": auroc,
                "delta": delta,
                "n_downstream": downstream_acts.shape[1],
            }

        if progress_fn is not None:
            progress_fn(i + 1, total)

    return results


def knockout_component(
    model,
    texts: list[str],
    layer: int,
    component: str = "mlp",
    method: str = "zero",
    mean_cache: Optional[np.ndarray] = None,
    position: Union[str, int] = "last",
    batch_size: int = 4,
    max_length: int = 512,
    progress_fn: Optional[Callable[[int, int], None]] = None,
) -> np.ndarray:
    """
    Ablate only the MLP or attention output at one layer, leaving the residual
    stream skip connection intact.

    This is the standard MI approach (Conmy et al., Wang et al.) — more informative
    than full residual ablation because it tests whether the *component's contribution*
    carries stimulus-specific information, not whether the model works at all.

    Args:
        model: HookedTransformer
        texts: input strings
        layer: layer to ablate
        component: "mlp" (hook_mlp_out) or "attn" (hook_attn_out)
        method: "zero" or "mean"
        mean_cache: [d_model] array for mean ablation
        position: "last", "mean", or int
        batch_size: texts per forward pass
        max_length: truncate to this length
        progress_fn: optional callback(step, total)

    Returns:
        [n_texts, n_layers, d_model] float32 array — residual stream at ALL layers
        after the component ablation is applied (not just downstream layers, since
        the residual stream before this layer is unchanged).
    """
    import torch

    if method == "mean" and mean_cache is None:
        raise ValueError("method='mean' requires mean_cache")

    available = set(model.hook_dict.keys())
    if component == "mlp":
        hook_name = f"blocks.{layer}.hook_mlp_out"
        if hook_name not in available:
            raise ValueError(f"No MLP hook at layer {layer}")
    elif component == "attn":
        hook_name = None
        for candidate in [f"blocks.{layer}.hook_attn_out", f"blocks.{layer}.attn.hook_result"]:
            if candidate in available:
                hook_name = candidate
                break
        if hook_name is None:
            raise ValueError(f"No attention output hook at layer {layer}")
    else:
        raise ValueError(f"component must be 'mlp' or 'attn', got {component!r}")

    n_layers = model.cfg.n_layers
    all_resid_hooks = [f"blocks.{l}.hook_resid_post" for l in range(n_layers)]
    all_hook_set = set(all_resid_hooks)

    all_acts = []
    total_batches = (len(texts) + batch_size - 1) // batch_size

    for batch_idx, batch_start in enumerate(range(0, len(texts), batch_size)):
        batch_texts = texts[batch_start:batch_start + batch_size]
        batch_n = len(batch_texts)

        tokens = model.to_tokens(batch_texts, prepend_bos=True)
        if tokens.shape[1] > max_length:
            tokens = tokens[:, :max_length]

        captured: dict[str, object] = {}

        def make_ablation_hook(mean_np):
            def ablation_hook(activation, hook):
                if method == "zero":
                    activation[:] = 0.0
                else:
                    mean_t = torch.tensor(mean_np, dtype=activation.dtype,
                                          device=activation.device)
                    activation[:] = mean_t.unsqueeze(0).unsqueeze(0)
                return activation
            return ablation_hook

        def make_capture_hook(name):
            def capture_hook(activation, hook):
                captured[name] = activation.detach().cpu().float()
                return activation
            return capture_hook

        fwd_hooks = [(hook_name, make_ablation_hook(mean_cache))]
        fwd_hooks += [(hn, make_capture_hook(hn)) for hn in all_resid_hooks]

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)

        for i in range(batch_n):
            layer_acts = []
            for l in range(n_layers):
                hn = f"blocks.{l}.hook_resid_post"
                if hn in captured:
                    act = captured[hn][i]  # [seq_len, d_model]
                    if position == "last":
                        pos = _find_last_pos(tokens[i], model)
                        vec = act[pos].numpy()
                    elif position == "mean":
                        vec = act.mean(dim=0).numpy()
                    else:
                        vec = act[int(position)].numpy()
                    layer_acts.append(vec)
                else:
                    layer_acts.append(np.zeros(model.cfg.d_model, dtype=np.float32))
            all_acts.append(np.stack(layer_acts))

        if progress_fn is not None:
            progress_fn(batch_idx + 1, total_batches)

    return np.stack(all_acts)  # [n_texts, n_layers, d_model]
