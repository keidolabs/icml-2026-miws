# lib/ — Shared Experiment Utilities

Construct-agnostic, model-agnostic functions for the standard protocol pipeline. All modules return data (numpy arrays, dicts, floats) — no plotting, no file IO, no side effects.

## Local Models (<local-gpu-host>)

| Model | HF ID | Layers | d_model | VRAM | Tier |
|-------|-------|--------|---------|------|------|
| Gemma 2 2B | `google/gemma-2-2b` | 26 | 2304 | ~6 GB | 1 + 2 |
| Llama 3.2 3B | `meta-llama/Llama-3.2-3B` | 28 | 3072 | ~15 GB | 1 only |
| Pythia 1.4B | `EleutherAI/pythia-1.4b-deduped` | 24 | 2048 | ~3 GB | testing |

Load only one model at a time. Llama fills the card — no room for SAEs alongside it. All three use identical TransformerLens hook names (`blocks.{i}.hook_resid_post`, `hook_attn_out`, `hook_mlp_out`, `attn.hook_pattern`).

---

## Tier 1 — Pre-SAE (both models)

### Extract activations

```python
from transformer_lens import HookedTransformer
from lib.extract import extract_residual, extract_components, extract_attention_patterns

model = HookedTransformer.from_pretrained('google/gemma-2-2b', device='cuda')

# Residual stream — the workhorse
acts = extract_residual(model, texts, layers=None, position='last', batch_size=4)
# → [n_texts, n_layers, d_model]

# All three components at once
comps = extract_components(model, texts, layers=[10, 20])
# → {'resid': ..., 'attn': ..., 'mlp': ...} each [n_texts, n_layers, d_model]

# Attention patterns
patterns = extract_attention_patterns(model, texts, layers=[10, 20])
# → [n_texts, n_layers, n_heads, seq, seq]
```

`position`: `"last"` (last non-pad token — default), `"mean"` (mean over non-pad), or `int` (specific index).

### Probe

```python
from lib.probe import probe_binary, probe_multiclass, probe_transfer, probe_sweep, matched_pair_diff_probe

# Binary: group1 vs group2
auroc = probe_binary(X_pos, X_neg)                    # → float

# Multiclass: X [n, d], y [n] int labels
auroc = probe_multiclass(X, y)                         # → float

# Sweep across layers: probe_fn(X_layer, y) → float
results = probe_sweep(acts, labels, probe_fn=probe_multiclass)
# → {layer: auroc}

# Matched-pair difference vector probe
auroc = matched_pair_diff_probe(X_pos, X_neg, y)       # → float

# Transfer (train on one set, test on another)
auroc = probe_transfer(X_train, y_train, X_test, y_test)
```

All probes: `LogisticRegression(C=1.0, lbfgs)`, 5-fold stratified CV, AUROC only (not accuracy), z-norm per fold.

### Geometry

```python
from lib.geometry import (
    pairwise_centroid_distances, pairwise_centroid_sweep,
    silhouette_scores, matched_pair_consistency, permutation_test
)

# Cosine distances between group centroids
dists = pairwise_centroid_distances({'A': X_a, 'B': X_b, 'C': X_c})
# → {('A','B'): float, ('A','C'): float, ...}

# Same but across layers
rows = pairwise_centroid_sweep({'A': acts_a, 'B': acts_b}, layers=[0,10,20])
# → [{'layer': int, 'pair': str, 'distance': float}, ...]

# Silhouette score
sil = silhouette_scores(X, labels)                     # → float

# Consistency of matched-pair shift direction
cons = matched_pair_consistency(X_pos, X_neg)          # → float ∈ [-1, 1]

# Permutation test for any scalar metric
observed, p = permutation_test(X, labels, metric_fn=silhouette_scores)
```

### Patch (causal)

```python
from lib.patch import patch_residual, patch_sweep, patch_component

# Inject patch_text activations into clean_text run at one layer
result = patch_residual(model, clean_text, patch_text, layer=20)
# → {'patched_logits': np.ndarray}

# With a metric function
def logit_diff(clean_logits, patched_logits):
    return {'diff': float((patched_logits - clean_logits).abs().mean())}

result = patch_residual(model, clean, patch, layer=20, metric_fn=logit_diff)

# Sweep across layers × text pairs
results = patch_sweep(model, clean_texts, patch_texts, layers=[10, 15, 20])
# → {layer: [per-pair result dicts]}

# Component-level patch (resid / attn / mlp)
result = patch_component(model, clean, patch, layer=20, component='attn')
```

### Knockout (necessity)

```python
from lib.knockout import knockout_layer, knockout_sweep

# Zero-ablate layer L, return downstream activations
acts = knockout_layer(model, texts, layer=10, method='zero', position='last')
# → [n_texts, n_downstream_layers, d_model]

# Sweep: ablate each layer, measure probe AUROC drop
results = knockout_sweep(model, texts, labels, probe_fn=probe_binary,
                         baseline_auroc=0.92)
# → {layer: {'auroc': float, 'delta': float, 'n_downstream': int}}
```

`method`: `"zero"` or `"mean"` (pass `mean_cache=[d_model]` array for mean ablation).

### Attention analysis

```python
from lib.attention import head_sensitivity, attention_entropy, token_type_attention

# JS divergence between groups' mean attention per head
sens = head_sensitivity(patterns_pos, patterns_neg)    # → [n_layers, n_heads]

# Shannon entropy of attention distributions
ent = attention_entropy(patterns)                      # → [n_texts, n_layers, n_heads]

# How much each head attends to token types
masks = {'emotion_words': bool_mask}                   # [n_texts, seq_k]
attn = token_type_attention(patterns, masks)
# → {'emotion_words': [n_texts, n_layers, n_heads]}
```

---

## Tier 2 — SAE Decomposition (Gemma 2B only)

```python
from lib.sae import load_sae, encode, feature_contrast, classify_features

# Load SAE for a layer (SAELens on-demand, no bulk download)
sae = load_sae('gemma-scope-2b-pt-res-canonical', layer=20, width='16k')

# Encode residual activations → sparse feature activations
features = encode(sae, acts_np)    # acts_np: [n, 2304] → [n, 16384]

# Statistical contrast between two groups
contrast = feature_contrast(feat_pos, feat_neg, test='mann_whitney')
# → {'active_idx', 'p_values', 'q_values', 'effect_sizes'}

# Paired test (matched stimuli)
contrast = feature_contrast(feat_clin, feat_neut_matched, test='wilcoxon')

# Classify features into types using rules
rules = [
    {'type': 'CONSTRUCT',    'require': ['clin'],       'forbid': ['kw']},
    {'type': 'CONSTRUCT_KW', 'require': ['clin', 'kw'], 'forbid': []},
    {'type': 'KEYWORD',      'require': ['kw'],          'forbid': ['clin']},
    {'type': 'WEAK',         'require': ['emo'],         'forbid': ['clin', 'kw']},
    {'type': 'NARRATIVE',    'require': ['narr'],        'forbid': ['emo', 'kw', 'clin']},
]
classified = classify_features({'clin': contrast_clin, 'kw': contrast_kw, ...}, rules)
# → [{'feature_idx': int, 'type': str, 'sig_clin': bool, 'q_clin': float, ...}, ...]
```

FDR correction (BH) applied per contrast over active features only. Active = mean > 0.01 in either group.

---

## Statistical helpers

```python
from lib.stats import cohens_d, cohens_dz, fdr_correct

cohens_d(group1, group2)    # pooled Cohen's d (independent groups)
cohens_dz(diffs)            # Cohen's dz (paired differences)
fdr_correct(p_values)       # BH correction → q-values (same length)
```

---

## Stimulus utilities

```python
from lib.stimuli import load_battery, texts_and_labels, build_matched_pairs, format_prompt

# Load YAML sets by construct prefix → grouped by stimulus_set
battery = load_battery('002')
# → {'B_clinical': [Stimulus, ...], 'B_neutral': [...], ...}

# Extract texts + integer labels from a list of Stimulus objects
texts, labels = texts_and_labels(stimuli, label_field='emotion')

# Align clinical stimuli with their matched neutral controls
pos_aligned, neg_aligned = build_matched_pairs(clinical, neutral)
# raises ValueError if any matched_control_id is missing

# Apply a prompt template
text = format_prompt(raw_text, template='Context: {text} Answer:')
```

---

## Design rules (don't break these)

- **No torch at import time** — heavy imports are lazy inside functions. `from lib.probe import probe_binary` is instant.
- **No construct names in lib** — lib knows "labels", "groups", "pos/neg". Experiment scripts own "emotion", "cognitive distortion", etc.
- **Callers own IO** — lib returns arrays and dicts. Save them in the experiment script.
- **Callers own progress** — pass `progress_fn=lambda step, total: ...` to extract/knockout/patch for rich/tqdm integration.
- **`probe_sweep` expects `probe_fn(X, y) → float`** — wrap binary probe with a lambda if needed: `lambda X, y: probe_binary(X[y==1], X[y==0])`.
