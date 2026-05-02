"""
lib/sae.py — SAE loading and decomposition utilities.

Uses SAELens for loading and encoding. Imports lib.stats for effect sizes.
No plotting, no IO.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from sae_lens import SAE

from lib.stats import cohens_d, cohens_dz, fdr_correct


def load_sae(
    release: str,
    layer: int,
    width: str = "16k",
    device: str = "cuda",
):
    """
    Load a pretrained SAE from SAELens for a specific layer.

    Tries requested width, then "16k", then "65k", then first available.

    Args:
        release: SAELens release string, e.g. "gemma-scope-2b-pt-res-canonical"
        layer: transformer layer index
        width: SAE width string, e.g. "16k", "65k"
        device: torch device string

    Returns:
        SAE object in eval mode
    """
    from sae_lens import SAE
    from sae_lens.loading import pretrained_saes_directory

    sae_dir = pretrained_saes_directory.get_pretrained_saes_directory()
    all_ids = list(sae_dir[release].saes_map.keys())
    layer_ids = [k for k in all_ids if k.startswith(f"layer_{layer}/")]

    if not layer_ids:
        raise ValueError(f"No SAEs found for layer {layer} in release '{release}'")

    sae_id = None
    for w in [width, "16k", "65k"]:
        candidate = f"layer_{layer}/width_{w}/canonical"
        if candidate in layer_ids:
            sae_id = candidate
            break
    if sae_id is None:
        sae_id = layer_ids[0]

    sae_obj, _, _ = SAE.from_pretrained(release=release, sae_id=sae_id, device=device)
    sae_obj.eval()
    return sae_obj


def encode(
    sae,
    activations: np.ndarray,
    batch_size: int = 64,
) -> np.ndarray:
    """
    Encode residual stream activations through the SAE encoder.

    Batches encoding to avoid OOM on large inputs.

    Args:
        sae: SAELens SAE object
        activations: [n_samples, d_model] float32 numpy array
        batch_size: samples per forward pass

    Returns:
        [n_samples, n_features] float32 numpy array (sparse)
    """
    import torch

    device = next(iter(sae.parameters())).device
    all_features = []

    for start in range(0, len(activations), batch_size):
        batch = activations[start:start + batch_size]
        acts_t = torch.tensor(batch, dtype=torch.float32).to(device)
        with torch.no_grad():
            feat = sae.encode(acts_t)
        all_features.append(feat.cpu().float().numpy())

    return np.concatenate(all_features, axis=0)


def feature_contrast(
    feat_pos: np.ndarray,
    feat_neg: np.ndarray,
    test: str = "mann_whitney",
    alternative: str = "greater",
    min_activation: float = 0.01,
) -> dict:
    """
    Compute statistical contrast between two groups in SAE feature space.

    FDR correction is applied independently to active features only.

    Args:
        feat_pos: [n_pos, n_features] float32 feature activations for positive group
        feat_neg: [n_neg, n_features] float32 feature activations for negative group
        test: "mann_whitney" (independent) or "wilcoxon" (paired, requires equal n)
        alternative: "greater", "less", or "two-sided"
        min_activation: features with mean below this in both groups are skipped

    Returns:
        dict with keys:
            active_idx: [n_active] indices of active features
            p_values: [n_active] raw p-values
            q_values: [n_active] FDR-corrected q-values
            effect_sizes: [n_active] Cohen's d (mann_whitney) or dz (wilcoxon)
    """
    from scipy.stats import mannwhitneyu, wilcoxon

    n_features = feat_pos.shape[1]
    mean_pos = feat_pos.mean(axis=0)
    mean_neg = feat_neg.mean(axis=0)
    active_mask = (mean_pos > min_activation) | (mean_neg > min_activation)
    active_idx = np.where(active_mask)[0]

    p_values = np.ones(len(active_idx))
    effect_sizes = np.zeros(len(active_idx))

    for i, f in enumerate(active_idx):
        pos_f = feat_pos[:, f]
        neg_f = feat_neg[:, f]

        if test == "mann_whitney":
            _, p = mannwhitneyu(pos_f, neg_f, alternative=alternative)
            p_values[i] = p
            effect_sizes[i] = cohens_d(pos_f, neg_f)
        elif test == "wilcoxon":
            diffs = pos_f - neg_f
            if np.all(diffs == 0):
                p_values[i] = 1.0
                effect_sizes[i] = 0.0
            else:
                try:
                    _, p = wilcoxon(diffs, alternative=alternative)
                    p_values[i] = p
                except ValueError:
                    p_values[i] = 1.0
                effect_sizes[i] = cohens_dz(diffs)
        else:
            raise ValueError(f"Unknown test: {test!r}. Use 'mann_whitney' or 'wilcoxon'.")

    q_values = fdr_correct(p_values)

    return {
        "active_idx": active_idx,
        "p_values": p_values,
        "q_values": q_values,
        "effect_sizes": effect_sizes,
    }


def classify_features(
    contrasts: dict[str, dict],
    rules: list[dict],
    q_threshold: float = 0.05,
    min_effect_size: float = 0.3,
    active_in: Optional[str] = None,
) -> list[dict]:
    """
    Classify SAE features into mechanistic types based on contrast significance.

    Args:
        contrasts: dict mapping contrast_name -> feature_contrast() output dict.
                   Each dict has active_idx, p_values, q_values, effect_sizes.
        rules: list of rule dicts with keys:
                 "type": string label for this feature type
                 "require": list of contrast names that must be significant
                 "forbid": list of contrast names that must NOT be significant
               Rules are evaluated in order; first match wins.
               Features not matching any rule get type "NONSPECIFIC".
        q_threshold: FDR q-value threshold for significance
        min_effect_size: minimum |effect_size| for significance
        active_in: if None, classify all features active in any contrast (default).
                   If a contrast name (e.g. "emo"), only classify features active
                   in that specific contrast. This matches the 002 v2 behavior and
                   prevents NONSPECIFIC inflation from features active only in
                   minor contrasts.

    Returns:
        list of dicts, one per classified feature:
            feature_idx: int
            type: str
            and one key per contrast: "sig_{name}", q_{name}, d_{name}
    """
    # Collect active feature indices — either from one contrast or all
    if active_in is not None:
        if active_in not in contrasts:
            raise ValueError(f"active_in={active_in!r} not in contrasts: {list(contrasts)}")
        all_active: set[int] = set(contrasts[active_in]["active_idx"].tolist())
    else:
        all_active = set()
        for contrast_result in contrasts.values():
            all_active.update(contrast_result["active_idx"].tolist())

    # Build significance flags per feature per contrast
    sig_flags: dict[int, dict[str, bool]] = {}
    q_vals: dict[int, dict[str, float]] = {}
    d_vals: dict[int, dict[str, float]] = {}

    for feat_idx in all_active:
        sig_flags[feat_idx] = {}
        q_vals[feat_idx] = {}
        d_vals[feat_idx] = {}
        for cname, cresult in contrasts.items():
            active_idx = cresult["active_idx"]
            local_pos = np.where(active_idx == feat_idx)[0]
            if len(local_pos) == 0:
                sig_flags[feat_idx][cname] = False
                q_vals[feat_idx][cname] = 1.0
                d_vals[feat_idx][cname] = 0.0
            else:
                li = local_pos[0]
                q = float(cresult["q_values"][li])
                d = float(cresult["effect_sizes"][li])
                sig = (q < q_threshold) and (abs(d) >= min_effect_size)
                sig_flags[feat_idx][cname] = sig
                q_vals[feat_idx][cname] = q
                d_vals[feat_idx][cname] = d

    # Classify each feature
    results = []
    for feat_idx in sorted(all_active):
        flags = sig_flags[feat_idx]
        feature_type = "NONSPECIFIC"

        for rule in rules:
            require = rule.get("require", [])
            forbid = rule.get("forbid", [])
            if all(flags.get(r, False) for r in require) and \
               not any(flags.get(f, False) for f in forbid):
                feature_type = rule["type"]
                break

        row: dict = {"feature_idx": int(feat_idx), "type": feature_type}
        for cname in contrasts:
            row[f"sig_{cname}"] = sig_flags[feat_idx][cname]
            row[f"q_{cname}"] = q_vals[feat_idx][cname]
            row[f"d_{cname}"] = d_vals[feat_idx][cname]
        results.append(row)

    return results
