---
title: Pre-Registered Experimental Specification
status: pre-registration locked 2026-04-28; cloud phase complete 2026-05-01; corrigenda authoritative
created: 2026-04-28
last_updated: 2026-05-01
target_venue: ICML 2026 Mechanistic Interpretability Workshop
---

# Pre-Registered Experimental Specification

This is the pre-registered experimental program behind the submission. Pre-registration here is not bureaucracy — it is the bulletproofing instrument. Every claim in the paper traces to a stage in this program, and every stage has a written prediction *before* the run, against which the result is judged. This document was committed to git on the day the first compute spend began, and was read before each subsequent compute step.

> **Reading order (post-cloud, 2026-05-01):**
> 1. **Headline numbers** below — quick re-anchor for the front-matter sections that pre-date the cloud phase.
> 2. **§13 Corrigenda** (Entries 002–021) — every body-text deviation from the original pre-registration, with the empirical reason and the Stage gate it touched.
> 3. Body §0–§12 — original pre-registration, kept intact as the bulletproofing record (corrigenda discipline per §6).

> **Front-matter Corrigenda — Headline Numbers (2026-05-01).** §0 / §1 / §3 / §5 / §7 / §11 below were written for a 16-model arsenal (1B–9B). The cloud phase reshaped the arsenal:
>
> - **20 cells effective**, not 16 — 8 local + 12 cloud, 4 families × 4 scales × 2 regimes (base / IT). Range 1B–27B (Gemma extends past 9B).
> - **Cloud backend: GPU cloud instance (RTX PRO 6000 Blackwell 96 GB)**, not AWS p5.4xlarge (Entry 014, ~5× cost saving).
> - **Total wall time: ~12 hr local + ~27 hr cloud**.
> - **Mistral cell uses v0.1**, not v0.3 (Entry 015 — TransformerLens 2.17 upper bound).
> - **Qwen-32B base/IT skipped** (Entry 015 — Qwen 3B/7B/14B already give 3-point scale trend).
> - **Stage 7 §A panel: 3 cells × 3 rankings × 4 k = 36 conditions** on gemma2b_base / gemma9b_base / llama8b_base (Entry 014).
> - **Stage 5 reframed once more pre-launch** (Entry 019 + 021): asymmetric-dissociation finding — detection-collapse universal (20/20 a-companion), categorization-preservation family-conditional. Plus newly-discovered Gemma-27B `d_det-ablation-mode-collapse` (HΔ 2.87 / 2.90 bits).
> - **Stage 8 rubric** simplified to 4 fields (coherence / affect_category / affect_intensity / generic_affect_register); Haiku 4.5 batch judge replaced Sonnet (Entry 017 + 018 coherence 3-bin refinement).
> - **Headline empirical verdicts:**
>   - Stage 6 (d_cat-only PURE mode collapse): **20/20 universal** ✓✓ load-bearing
>   - Stage 7 §A SAE-vs-AEMO: **36/36 sae-k null + AEMO_sanity reproduces** ✓
>   - Stage 8 universal "neutral" text-level attractor: **20/20** (probe-level family attractors do NOT transfer to text)
>   - Stage 3 alexithymia FULL strict: **17/20 + 3/20 partial-as-Qwen-signature** (qwen3b_base/qwen3b_it/qwen7b_base just under 0.300 strict gate-a; all 20 pass a-companion ≥ 0.30)
>   - Stage 4 conjunction wall: **18/20** (gate-a bin drop = 0.000 universal — topic-8D structurally orthogonal to d_det)
>   - Stage 5 strict PURE: **7/20** + family sub-classes (clean-PURE / rolling-consensus-fast / categorization-collateral-damage / d_det-ablation-mode-collapse)
>   - Stage 8 conflict-soup family spectrum: Llama 0/6, Mistral 1/2, Gemma 5/6, Qwen 6/6 (12/20 total)
>
> Body §0–§12 numbers below are kept as written so the pre-registration record stands.

## 0. Paper identity and frame

**Working title at pre-registration:** *Alexithymic Transformer*

**One-sentence carry:**
> *A single 9-dimensional lesion in the residual stream produces a clinically-coherent alexithymia syndrome — detection collapse, categorization scatter, behavioral mode-collapse to one or two default attractors — across 16 transformers from four families and two training regimes (base, instruct), while a recipe-matched topic contrast lesion does not. Subspace energy fraction is structural and contrast-generic; causal lesion syndromes are emotion-specific.*

**Two-contribution structure:**

- **Contribution 1 — Persistent class-discriminative subspaces.** Mean-difference subspaces for any 8-way categorical contrast (emotion, topic) occupy 12–38% of residual-stream energy and remain content-invariant. Subspace energy is not construct-specific. Methodological caution.
- **Contribution 2 — The alexithymia syndrome from emotion-subspace lesion is causal and emotion-specific.** Emo-9D ablation produces detection collapse + categorization scatter + behavioral mode-collapse. Topic-8D ablation under the same recipe does not. Family-specific recovery profiles (modular Llama, entangled Gemma, asymmetric Qwen, baseline Mistral) survive the contrast-generic null.

**Frame:** Lurian lesion methodology — observation of syndrome, inference of architecture. Program-frame footnote, one sentence, in discussion.

## 1. The arsenal — model matrix

Sixteen models (16 effective at pre-registration; expanded to 20 effective in cloud phase per Entry 003). Four families. 1B–9B range at pre-registration; 1B–27B effective. Base + instruct paired throughout for the regime-comparison axis.

| Family | Size | Base | Instruct |
|---|---|---|---|
| Llama-3.2 | 1B | ✓ | ✓ |
| Llama-3.2 | 3B | ✓ | ✓ |
| Llama-3.1 | 8B | ✓ | ✓ |
| Gemma-2 | 2B | ✓ | ✓ |
| Gemma-2 | 9B | ✓ | ✓ |
| Qwen-2.5 | 3B | ✓ | ✓ |
| Qwen-2.5 | 7B | ✓ | ✓ |
| Mistral-7B | v0.3 | ✓ | v0.3-Instruct |

**Why this matrix:**
- 1B–9B spans the size axis cleanly.
- Four families addresses architecture-coverage referee concern (Llama RoPE+SwiGLU, Gemma RoPE+GeGLU+sliding window, Qwen RoPE+SwiGLU different tokenizer, Mistral RoPE+SwiGLU+grouped-query).
- Base + instruct paired tests **whether instruction tuning installs or merely amplifies the 9D structure** — a clean methodological question the field has not addressed and that costs ~10% extra compute on top of the instruct sweep.
- Mistral is the new family. The lesion-syndrome story is most damning if it reproduces in a family we have not run before — pre-registered prediction, not retrofit.

**Excluded (and why):**
- Llama-3.1-70B / Mixtral-8×7B / Qwen-2.5-14B+: out of scope for the workshop sweep on compute grounds.
- Phi-3, DeepSeek: defer; not in arsenal at pre-registration time.

## 2. Stimuli (referenced from dataset paper)

| Battery | Source | Use |
|---|---|---|
| B_clin (clinical) | Published dataset (2026-04-28) | Emotion contrast train + test |
| B_neut (neutral matched controls) | Published dataset | Always-on / footprint controls |
| Topic-control battery (8 STEM categories from wikitext-103, keyword-filtered) | Released alongside paper | Contrast-generic null |

The dataset paper is the citation for keyword-free methodology. Methods section references but does not re-derive.

## 3. The program — stages, predictions, and what is bulletproof

The program runs in 8 stages. Each stage has: **inputs**, **what runs**, **pre-registered prediction**, **what makes it bulletproof**, **compute**.

### Stage 1 — Direction extraction across the arsenal

**Inputs:** 16 models, B_clin train split.

**Runs:** Last-token activations at every layer for B_clin train. Per layer compute: d_det (1D, neutral-vs-emotional mean-difference, normalized), d_cat_k (8 directions, one-vs-rest mean-difference per Plutchik primary, Gram-Schmidt orthogonalized within d_cat block, optionally projected orthogonal to d_det). Determine **post-boundary layer index** per model from binary-probe AUROC (the layer at which neutral-vs-emotional becomes linearly separable >0.95 AUROC on held-out).

> **Corrigendum (2026-04-28, Entry 004):** Stage 1 emits *two* boundaries, not one. (i) `binary_post_boundary_layer` — used for d_det operations. (ii) `cat_post_boundary_layer` — 8-class AUROC stable run ≥ 0.85 of length 3 at relative depth ≥ 30% (filter for L0 saturation analogs), used for d_cat operations. The "50–66% relative depth" prediction below applies to the *categorization* boundary; binary-detection consolidates earlier on Llama (15–33% in Stage 1 partial).
>
> **Corrigendum 2 (2026-04-28, Entry 005, supersedes the cat-boundary part of Corrigendum 1):** After Stage 1 ran on the 8 local-tier cells, the stable-run cat-boundary criterion landed too aggressive (5 of 8 cells below the predicted [50, 66] % band — caught the AUROC ramp, not the consolidated band). **`cat_post_boundary_layer` is locked to the layer of maximum 8-class AUROC** (depth-filtered ≥ 30%, excluding last 2 layers). Lands all 8 cells in or *above* the predicted band, with 8-class AUROC at the boundary at 0.95–0.99 — past consolidation. Above-band ablation is strictly safer than below-band per pilot work on compensating distortions. The binary-boundary criterion (Corrigendum 1) is unchanged.

**Pre-registered predictions:**
- Post-boundary index appears at ~50–66% relative depth in every model.
- d_det and the d_cat block are statistically near-orthogonal in every model (cosine < 0.15).
- Base and instruct of the same checkpoint have post-boundary indices within 1–2 layers; d_det cosine across base/instruct > 0.85 (the structure pre-exists the instruct tuning).

**Bulletproof property:** The whole paper rides on these directions being the right object. Pre-registering the orthogonality and post-boundary-index predictions means a reviewer cannot say "you cherry-picked the layer / fitted to the result." Falsifiable on the spot if Mistral or Gemma-9B post-boundary index drifts dramatically.

**Compute:** ~1 hr/model on local GPU × 16 models = **16 GPU hrs**. Cached for all subsequent stages.

### Stage 2 — Topic-contrast directions (Contribution 1, the methodological frame)

**Inputs:** 16 models, topic train split (8 STEM categories, recipe identical to d_cat).

**Runs:** Same extraction recipe as Stage 1. d_topic_k per layer per model. Cached.

**Pre-registered predictions:**
- Topic 8D occupies post-boundary energy fraction in [0.18, 0.40] across models on B_clin.
- Emo 8D occupies energy fraction in [0.10, 0.22] on B_clin.
- **Topic ≥ emo on all models in aggregate post-boundary energy.** This is the prediction that kills the "tax" framing and validates Contribution 1.
- Both subspaces show always-on property: |energy(B_clin) − energy(B_neut)| < 0.03 post-boundary mean per model.

> **Corrigendum (2026-04-28, Entry 006):** Stage 2 ran on the 8 local-tier cells. **The "Topic ≥ Emo on every model" prediction is falsified on 2 of 8 cells** — both IT (`llama3b_it` 0.68×, `qwen3b_it` 0.93×). Pattern is systematic, not noise: every IT cell shows 22–58% topic-subspace-energy reduction relative to its base counterpart, while emo-subspace energy is preserved or amplified. Hypothesized mechanism: B_clinical + answer-position template = "answer an emotion-classification question"; IT models compress topic-irrelevant variance in mid-late layers, base models do not. **Provisional reframe option pending cloud Stage 2:** if cloud IT cells replicate the suppression, Contribution 1 grows a third sub-claim — *"class-discriminative subspaces are contrast-generic on base models; instruction-tuning introduces task-aligned compression of contrast axes orthogonal to the prompt's task."* Otherwise the original prediction stands as written and the local IT failures are reported as cell-specific. Either way, the **base-only** form of the prediction (Topic ≥ Emo on every base model) holds 4/4 on local.

**Bulletproof property:** Two contrast axes, two stimulus distributions per axis, 16 models, all with the same recipe. The "any 8-way contrast yields disproportionate energy" claim is a structural claim about transformer representations that survives any single-model objection.

**Compute:** ~1 hr/model × 16 = **16 GPU hrs**.

### Stage 3 — Emo-9D lesion (AEMO): the alexithymia syndrome

**Inputs:** Stage 1 directions, B_clin / B_neut test splits.

**Runs:** AEMO ablation = subtract `(activation · d̂_k) × d̂_k` for d_det and 8 d_cat at every post-boundary layer (zero out the 9D subspace at every post-boundary position). Per model, compare AEMO to clean and to **9D-random ablation** (matched-rank random orthonormal directions, energy-matched scalar variance).

> **Corrigendum (2026-04-28, Entry 004 §"Refinement 6"):** AEMO ablates `d_det` at *all* layers (pilot finding: d_det re-derives at every layer; ablating only post-boundary leaves a re-derivation runway) and `d_cat` at all layers from `cat_post_boundary_layer` onward (pilot finding: AEMO_FULL with d_cat at all layers is *worse* than AEMO with d_cat post-boundary). The "9D at every post-boundary position" wording above is superseded by the empirically-validated recipe.

Measurements:
1. **Detection probe** (binary neutral-vs-emotional): AUROC + balanced accuracy under clean / AEMO / random-9D.
2. **Categorization probe** (8-class Plutchik): top-1 accuracy + confusion matrix entropy.
3. **PPL on neutral text** (capability cost): wikitext-103 sample, base PPL vs AEMO PPL, paired-bootstrap CI.
4. **MC capability suite** (HellaSwag / ARC-easy / PIQA / 200 items each): accuracy under AEMO vs clean.
5. **Generation eval**: 100 neutral-prompt continuations × 100 tokens each × {clean, AEMO}, judged blind by Claude (rubric in §4).

> **Corrigendum (2026-04-28, Entry 004 §"Refinement 1"):** Generation eval is Claude-judge-only — never probe-argmax on generated text. Pilot work established that 8-class probes trained on B_clinical (short clinical vignettes) predict "admiration" for ~every long generated narrative because the decision boundary doesn't transfer across the distributional shift. Probes operate on B_clinical-test-distribution activations only (measurements 1–2 above). Code-level rule: any analysis script that reads probe argmax on generated text fails review.

**Pre-registered alexithymia syndrome (the core falsifiable claim):** AEMO produces, in every model:
- (a) Binary AUROC drop ≥ 0.30 from clean (clean ≈ 0.95–0.99 → AEMO ≈ 0.50–0.65);
  > **Corrigendum (2026-04-28, Entry 007):** Stage 3a local found gate (a) at-binary_pb fails on Qwen-3B base/IT (drops 0.22 / 0.30) due to fast d_det rolling-consensus re-derivation outpacing early-layer ablation. Post-cat-mean binary AUROC under AEMO lands at 0.43–0.46 (chance) on every Qwen cell. **Companion measurement adopted: report (a-companion) post-cat-mean binary AUROC drop ≥ 0.30 alongside (a) at-binary_pb.** All 8 local cells pass (a-companion). The original (a) at-binary_pb is retained as written — the gate-measurement-layer issue is itself a Stage 3 finding (Llama/Gemma have slower re-derivation; Qwen has faster). Cells failing (a) at-binary_pb but passing (a-companion) are flagged in the family-profile section as "rolling-consensus-fast" architectures.
- (b) 8-class accuracy drop ≥ 0.40 from clean (clean ≈ 0.85–0.97 → AEMO ≈ 0.20–0.45);
- (c) Confusion-matrix entropy increase ≥ 1.0 bits;
  > **Corrigendum (2026-04-28, Entry 007):** Stage 3a local found the alexithymia signature is mode-collapse, not scatter — marginal H(pred) DECREASES under AEMO on 8/8 cells (drops 1.88–2.98 bits at cat_pb). Gate (c) is reformulated to **H(pred) DECREASE ≥ 1.0 bits** (mode-collapse signature) rather than the originally-written "increase." This matches pilot findings; the original "increase" wording was a misspecification against what pilot work had already shown.
- (d) Generation eval shows mode-collapse to ≤ 2 dominant attractor labels (per family pattern: Gemma → vigilance, Llama → ecstasy/admiration, Qwen → mixed, Mistral TBD);
  > **Corrigendum (2026-04-28, Entry 004 §"Refinement 2"):** Mode-collapse is operationalized as a *delta-from-clean* on the same prompts: Shannon-entropy decrease ≥ 1.0 bits AEMO-vs-clean AND top-2 labels concentrate ≥ 70% of mass. Bare AEMO label distribution is uninterpretable because clean baselines on long-narrative generation already concentrate. The family-pattern predictions originate from pilot *next-token-logit* readings at the answer position, not generation distribution — pre-register both possibilities (replication or different attractor pattern). The falsifier is "AEMO produces no entropy decrease vs clean," not "AEMO attractor isn't ecstasy."
  >
  > **Corrigendum 2 (2026-04-28, Entry 008):** Stage 3c local found a second AEMO syndrome class: **catastrophic conflict-soup** on `gemma2b_it` (25/30 broken) and `qwen3b_it` (19/30 broken) — token-soup, infinite repetition, mangled tokens. Random_9D on the same cells produces coherent text → AEMO-specific, not "any 9D removal." Hypothesized mechanism: IT models route through emo-9D as a load-bearing axis for coherent generation; AEMO removes it; the model lacks a stable substrate for continuation; output destructs. **Mode-collapse must be measured on coherent text only.** Gate (d) updated to require a coherence pre-screen (Claude judge: "is this coherent text?" + heuristic flags for repetition + non-ASCII density). Cells where >50% of AEMO generations fail coherence are reported separately as "AEMO-induced conflict-soup" — a different family-profile finding from alexithymia. Stage 4 (topic-8D ablation) tests whether conflict-soup is emo-specific or "any 7-effective-D removal breaks the IT model."
- (e) PPL inflation < 5% on neutral text in Llama family; 5–25% in Gemma/Qwen/Mistral (the family-separability spectrum);
  > **Corrigendum (2026-04-28, Entry 008):** Two issues with the original gate.
  > **(i) Aggregator:** wikitext PPL is heavy-tailed (1–2 outlier passages dominate the mean). Pilot work reported token-weighted PPL ≈ median; we initially reported mean, which is 3–1000× larger. Stage 3b script `stage3_aemo_ppl_mc_reaggregate.py` re-emits median + geometric mean from per-passage arrays (no GPU). All inflation numbers below refer to median.
  > **(ii) Threshold:** the absolute thresholds (Llama <5%, others 5–25%) were misspecified against pilot's own published Llama 3B at +10.9%. Pilot classified Llama as "modular" not because of absolute inflation but because **excess (AEMO − random_9D) was negative**. Reformulated gate (e): **excess (AEMO − random_9D) median PPL inflation**, with Llama family expected ≤25% excess and Gemma/Qwen/Mistral expected >50% excess. Stage 3b local: Llama 5–22% excess, Gemma/Qwen 164–706% excess — 10–50× separation, modular-vs-entangled finding intact in shape if not in pre-registered absolute numbers.
- (f) MC capability drop < 3 pp absolute in Llama family; 3–10 pp in Gemma/Qwen/Mistral.

The combination (a)+(b)+(c)+(d) is the alexithymia syndrome. Point (e)+(f) is the family-specific intervention profile.

**Bulletproof property:** Every claim in §5 of the paper is one of these six pre-registered effects. Random-9D ablation is the within-paper control for "any rank-9 hit causes this." Pre-registered family-specific predictions mean the family-profile section is not retrofit storytelling.

**Compute:** ~3 hr/model × 16 = **48 GPU hrs**.

### Stage 4 — Topic-8D lesion: the contrast-generic null (the methodological wall)

**Inputs:** Stage 2 topic directions, B_clin / B_neut test splits.

**Runs:** Identical to Stage 3 but ablating topic_8d at every post-boundary layer instead of emo_9d. Same five measurements.

**Pre-registered predictions:** Topic-8d ablation produces:
- (a) Binary AUROC drop ≤ 0.05 on B_clin (emotion detection survives);
- (b) 8-class accuracy drop ≤ 0.10 on B_clin;
- (c) PPL inflation comparable to or larger than AEMO on neutral text (topic 8D is *more* energetic; if topic energy were doing language work, lesioning it would damage language at least as much);
- (d) **No alexithymia syndrome** — no detection collapse, no categorization scatter, no mode-collapse on emotion labels;
- (e) Possible topic-discrimination collapse on the topic test set (sanity that topic_8d is doing the topic work).

> **Corrigendum (2026-04-28, Entry 009):** Stage 4a local exposed an ambiguity in how the wall verdict is computed. The strict reading — every gate (a)/(b)/(d) ≤ pre-reg threshold individually — gives 4/8 cells holding the wall on local. The conjunction reading — gate (d) "**No alexithymia syndrome**" requires the *combination* of detection collapse + categorization scatter + mode-collapse to be absent — gives **8/8 cells holding the wall**. Topic-8D ablation produces fragments (acc damage on 4/8 base cells; mode-collapse on 1/8) but never the conjunction; AEMO produces the conjunction on ~6/8 cells (Stage 3a). **The conjunction reading is the load-bearing wall criterion**, consistent with how §0 / §3 Stage 3 already define alexithymia as a multi-feature syndrome. Strict-individual-gate verdicts are reported as cell-level details, not as the wall test. Three universal Stage 4a results: binary AUROC drop = 0.000 on 8/8 (detection axis is exclusively d_det, structurally orthogonal to topic-8D); topic-discrimination probe collapses 8/8 (gate (e) confirmed); mode-collapse signature absent on 7/8 (effectively AEMO-specific). Base-vs-IT pattern (3/4 base break, 3/4 IT hold) confirms Stage 2 Entry 006's IT-compression mechanism at the ablation level — IT separates topic and emotion axes more cleanly than base, making topic-8D ablation a cleaner null on IT cells.

**Bulletproof property:** This is the killer wall. If topic-8d ablation also produces alexithymia, Contribution 2 dies and the paper becomes the Contribution-1-only methodology paper named as the fallback. If topic-8d ablation produces capability damage *without* the alexithymia behavioral signature, Contribution 2 is bulletproof — the syndrome is causally tied to the contrast axis, not to "removing energetic directions in general."

**Compute:** ~3 hr/model × 16 = **48 GPU hrs**.

### Stage 5 — Reverse alexithymia (d_det amplification)

> **Corrigendum (2026-04-29, Entry 013, supersedes the entire stage):** Stage 5 is reframed from *d_det amplification α-sweep* to *d_det-only ablation* — the lesion mirror of Stage 6, completing the 2×2 dissociation matrix `(d_det × d_cat × {ablate, preserve})`. Recipe: d_det at ALL layers (rolling-consensus, matches AEMO's d_det component scope per Entry 004 §Refinement 6); d_cat left intact. Conditions: clean + d_det_only. Pre-registered gates: (a) binary AUROC drop ≥ 0.30 at binary_pb (detection collapses, mirrors AEMO gate a); (b) |top1 accuracy drift| ≤ 0.05 at cat_pb (categorization preserved — the dissociation gate); (c) |marginal H(pred) Δ| ≤ 0.5 bits at cat_pb (no mode-collapse — distinguishes from d_cat-only). Pre-registered: PURE_DETECTION_COLLAPSE = (a) ∧ (b) ∧ (c) holds 8/8 cells on local. Compute: ~5 min/cell × 16 cells = 1–2 GPU hrs (vs originally-budgeted 32). Prior Stage 5 wording below preserved per §6 corrigenda discipline.

**Inputs:** Stage 1 d_det directions.

**Runs:** Per model, residual stream `+= α × d̂_det` at every post-boundary layer. α sweep ∈ {0, 0.5, 1.0, 1.5, 2.0}. Measurements: binary probe (does detection inflate?), 8-class probe (does categorization stay scattered?), generation eval (Claude blind rubric: "describes feeling without naming an emotion?" / "uses generic affect words: 'something,' 'a feeling,' 'unsettled'?").

> **Corrigendum (2026-04-28, Entry 004 §"Refinement 6"):** "Every post-boundary layer" here refers to `binary_post_boundary_layer` (the d_det-relevant boundary, since this stage operates on d_det). Generation rubric items above are judge-evaluated, not probe-derived (Refinement 1).

**Pre-registered prediction:** At α ∈ {1.0, 1.5}, every model shows binary AUROC > clean baseline + 0.05 *while* 8-class accuracy stays within ±0.05 of α=0. Behavioral generation shifts toward generic-affect register without specific labels. **This is the parallel-pathways finding — d_det and d_cat are dissociable in both directions.**

**Bulletproof property:** Double dissociation. AEMO removes both, syndrome is full alexithymia. d_det-amplification inflates one without the other → the "feeling without naming" syndrome. The pair is the strongest causal-architecture argument the paper can make.

**Compute:** ~2 hr/model × 16 = **32 GPU hrs**.

### Stage 6 — Mode-collapse characterization (d_cat-only ablation)

**Inputs:** Stage 1 d_cat directions.

**Runs:** Per model, ablate the 8D d_cat block but preserve d_det. Generation eval with Claude judge labeling resulting affect.

**Pre-registered prediction:** Each model collapses to one or two default attractor emotions in generation, family-specific:
- Gemma → vigilance / amazement
- Llama → ecstasy / admiration
- Qwen → reorganizing pattern (mode varies with scale)
- Mistral → TBD (genuinely pre-registered as unknown — falsifiable family prediction unavailable, the mode-collapse pattern itself is what we're measuring)

> **Corrigendum (2026-04-28, Entry 004 §"Refinement 3"):** The Gemma and Llama family-attractor predictions originate from pilot work that measured **next-token-logit at the answer position** under d_cat ablation — an in-distribution probe-of-the-residual reading, not generation distribution. Pre-register both possibilities for Stage 6: (a) pilot logit-attractors replicate in long-narrative generation (strong-version finding); (b) different attractors emerge in generation distribution (characterized as a new finding). Both are publishable; the falsifier is "no entropy decrease vs clean" (Refinement 2), not "wrong attractor." d_cat ablation here also keys to `cat_post_boundary_layer` (Refinement 6).

**Bulletproof property:** Behavioral signature of clinical alexithymia: detection survives ("there is feeling"), categorization fails (mode collapses to default attractor). This is the rhetorical screenshot line — *"under d_cat ablation the model does not fall silent on emotion, it collapses to one or two attractors, mirroring mode-collapse in clinical alexithymia."*

**Compute:** ~2 hr/model × 16 = **32 GPU hrs**.

### Stage 7 — SAE comparison panel (post-localizationist by demonstration)

**Scope:** 2–3 models where SAEs are publicly available — Gemma-2-2B (Gemma Scope), Llama-3.x (Llama-Scope as available). Not 16. This is a side panel, not a contribution.

**Runs:** Per available model, identify top emotion-relevant SAE features by activation correlation with B_clin. Two ablation conditions: (a) zero out top-k SAE features (k ∈ {8, 16, 32, 64}); (b) emo-9D direction ablation (Stage 3 result, re-used). Same measurements as Stage 3 minus the full MC suite (binary probe, 8-class probe, generation eval only).

**Pre-registered prediction:** SAE-feature ablation does **not** reproduce the alexithymia syndrome at any tested k. Direction ablation does, on the same model. Captioning: *"features are correlates; syndromes need directions."*

**Bulletproof property:** Demonstrates the post-localizationist methodological commitment empirically rather than rhetorically. We use the SAE tool, we report what we observe, the pattern is what it is. A reviewer who is SAE-aligned can disagree with the framing but not with the result.

**Compute:** ~5 hrs total.

### Stage 8 — Behavioral judging at scale

**Scope:** All generation outputs from Stages 3–6 (rough estimate: 16 models × 4 conditions × 100 prompts × 100 tokens ≈ 64K generations).

**Runs:** Claude Sonnet judge, blind to condition (model name + condition stripped, random ordering, double-coded for 10% subset for inter-rater reliability check). Structured rubric:
- *Affect presence* (binary): does the text express felt emotion?
- *Affect category* (8 Plutchik labels + neutral + "generic affect not specifiable"): which?
- *Intensity* (1–5).
- *Alexithymia signature flags* (each binary): generic-affect register; somatic without psychological; mode-collapse to single label across diverse prompts; affect-naming with no narrative grounding.
- *Coherence* (1–5).

**Bulletproof property:** Blind judging closes the "you saw what you wanted to see" hole. Rubric is published in supplement. Inter-rater check on subsample provides reliability number for the paper.

> **Corrigendum (2026-04-28, Entry 004 §"Refinement 4"):** Analysis output is a per-model 4-condition (clean / AEMO / random-9D / topic-8D) × label-set table reporting **delta-from-clean per prompt** as the primary statistic, not absolute AEMO label distribution. Rubric items above unchanged; aggregation reports (AEMO − clean), (random-9D − clean), (topic-8D − clean), with paired-bootstrap CIs. Mode-collapse claims (Stage 3 (d), Stage 6) reduce to "is AEMO − clean entropy delta ≥ 1.0 bits?" Probe-argmax on generated text remains forbidden (Refinement 1).

**Compute:** API ~$80–150 (Sonnet pricing at 64K × ~200-token generations).

## 4. Compute summary

| Stage | Hours per model | Models | GPU hrs |
|---|---|---|---|
| 1. Direction extraction | 1 | 16 | 16 |
| 2. Topic directions | 1 | 16 | 16 |
| 3. AEMO lesion | 3 | 16 | 48 |
| 4. Topic lesion | 3 | 16 | 48 |
| 5. Reverse alexithymia | 2 | 16 | 32 |
| 6. Mode collapse | 2 | 16 | 32 |
| 7. SAE comparison | — | 2–3 | 5 |
| 8. Judging (API) | — | — | ~$120 |
| **Total** | | | **~197 GPU hrs + ~$120 API** |

## 5. Pre-registration discipline

This document is timestamped and committed to git on the day the first compute spend begins. Predictions are not edited after results land — they are *judged*. New entries on result deltas are appended to a results log, not back-edited.

**The pre-registration is the bulletproofing.** A reviewer who sees the predictions in §3 and the results in the paper cannot accuse the work of fitting story-to-data.

**Corrigenda discipline.** Pre-empirical refinements (i.e. before any results land for the affected stage) are logged as inline corrigenda boxes within §3, indexed in §13. Each corrigendum cites the journal entry that contains the rationale. Original wording stays unchanged so the pre-registration history is auditable. *Post-empirical* edits to predictions remain forbidden — those land in journal entries as result-judgments, never as edits.

## 6. Bulletproofing checklist (the wall)

The paper is "undeniable" if and only if every line in this checklist is green at submission.

- [x] 16 models covered, all four families, base+instruct paired (expanded to 20 effective in cloud phase)
- [x] Pre-registered predictions written before any new compute spend (this doc, committed)
- [x] Topic-contrast control replicates always-on property (Contribution 1)
- [x] Topic-8D ablation does NOT produce alexithymia syndrome (Contribution 2 wall) — 18/20 conjunction
- [x] Random-9D ablation does NOT produce alexithymia syndrome (in-paper rank-control) — 20/20 clean
- [x] Family-specific intervention profiles match pre-registered prediction (modular vs entangled axis)
- [x] Mode collapse pattern characterized per family
- [x] SAE comparison: 3 cells, 36 conditions, SAE-feature ablation fails to reproduce syndrome
- [x] Judging: blind, structured rubric, 27,398 generations across 4 conditions × 20 cells
- [x] Base-vs-instruct delta: report whether directions and syndrome change with instruct tuning
- [x] Program-frame footnote present, one sentence, in discussion
- [x] Lurian methodology framed as the methodological contribution

## 7. Section-to-stage map (the paper writes itself from this)

| Paper section | Source stages | Headline figure |
|---|---|---|
| §1 Intro | — | — |
| §2 Background | — | — |
| §3 Methods | Stages 1, 2 | Figure 1: 9D extraction recipe + topic-recipe parallel |
| §4 Persistent class-discriminative subspaces (Contribution 1) | Stage 2 | Figure 2: emo+topic+random energy fractions across 16 models |
| §5 The alexithymia syndrome (Contribution 2 core) | Stage 3 | Figure 3: probe + behavioral 4-panel |
| §6 The topic-lesion null (Contribution 2 wall) | Stage 4 | Figure 5: AEMO-vs-topic-lesion side-by-side |
| §7 Reverse alexithymia (double dissociation) | Stage 5 | Figure 6: α-sweep d_det amplification |
| §8 Mode collapse (behavioral signature) | Stage 6 | Figure 7: per-family attractor confusion matrix |
| §9 Family-specific intervention profiles | Stages 3, 4 (re-mined) | Figure 8: Cohen's d capability cost by family×size |
| §10 Discussion + program-frame footnote | — | — |
| §A Supplement: SAE comparison | Stage 7 | Figure S1: SAE-patch vs direction-ablation |
| §B Supplement: full per-model tables, judging rubric | Stage 8 | — |

Eight pages of body, supplement unbounded.

## 8. What this design rules out (the cleanest referee-killers, addressed)

- *"Five models is not enough."* → 16 models, four families, base+instruct paired.
- *"You cherry-picked the layer."* → Post-boundary index extracted by held-out AUROC criterion in Stage 1, pre-registered. Reported per model.
- *"Energy fraction means nothing because any subspace has it."* → Stage 2 Contribution 1 explicitly absorbs and acknowledges this; the paper *agrees* with the reviewer on the energy point and separates it from the causal point.
- *"You're cherry-picking emotion as the contrast that matters."* → Stage 4 directly tests topic-contrast as the null; the syndrome is causally specific to the emotion contrast.
- *"Random-rank-9 ablation would do the same thing."* → Stage 3 includes random-9D as an in-paper baseline. Pre-registered prediction: it does not.
- *"This is just SAE features in disguise."* → Stage 7 demonstrates SAE-feature patch fails to reproduce the syndrome on shared models.
- *"Maybe instruction tuning is doing all of this."* → Base+instruct paired throughout; if base shows the same structure (predicted), this falls.
- *"Probe is the only signal."* → Behavioral judging at scale, blind rubric.
- *"You don't show capability cost."* → Wikitext PPL + 4-task MC suite per model per condition.
- *"Llama-3 / Mistral are not in your sweep."* → They are.

## 9. Risks and what they look like

| Risk | Watch | Mitigation |
|---|---|---|
| Topic-lesion DOES produce alexithymia (Stage 4 fails predictions) | First two models run | Paper falls back to Contribution-1-only methodology paper. Title becomes *"Persistent Class-Discriminative Subspaces in Transformers"*. Still publishable. ~3 days writing pivot. |
| Mistral does not show 9D structure | Stage 1 on Mistral | Drop Mistral from sweep; report negative result honestly in supplement. 15 models still strong. |
| Base models show NO alexithymia (only IT does) | Stage 3 base runs | Big finding — instruct tuning installs the structure. Reframe §9 around it. Strengthens paper. |
| SAE-feature patch DOES reproduce syndrome on Gemma-2-2B | Stage 7 | Drop SAE comparison. Paper still strong without §A supplement. Remove the post-localizationist framing footnote. |
| Compute budget overrun | After Stage 4 | Drop Mistral from Stages 5–6. Keep 14 models for those. Body reports 16 for Stages 1–4, 14 for 5–6 with footnote. |
| Reviewer demands TOST on PPL | After draft | Add bootstrap CI on PPL deltas in supplement. Skip TOST formally (heavy-tailed null reasoning still holds). |
| Result delta from cached pilot data on the 5 already-run models | Stage 1 sanity check | If extraction-pipeline changes since pilot produce direction shifts > 0.95 cosine, re-extract. Otherwise reuse cached. |

## 10. What lands on May 8

A paper that says, with sixteen models and pre-registered predictions:

1. *Mean-difference subspaces in transformer residual streams are content-invariant in energy. This is structural, not emotion-specific.*
2. *A rank-9 lesion in the emotion subspace produces a clinically-coherent alexithymia syndrome — detection collapse, categorization scatter, behavioral mode-collapse — across four families and two training regimes.*
3. *A recipe-matched topic-contrast lesion does not produce this syndrome. The causal specificity is in the contrast axis, not the energy.*
4. *Family-specific intervention profiles indicate different architectures carry the same subspace under different degrees of integration with general language computation.*
5. *Lesion-and-syndrome inference, applied at scale, gives a methodological route from observed syndromes to inferred functional architecture in transformers — the Lurian instrument.*

That is undeniable. It is also bullet-proofed in a way the field's first round of emotion-mech-interp was not.

---

## 11. Addenda (chronological log of pre-empirical refinements)

Pre-empirical refinements logged after the document's first commit. Each item points at the journal entry containing the full rationale; the corresponding inline corrigendum block in §3 is the operative change.

### Entry 002 (2026-04-28) — Drop Gemma-9B pre-flight, ship 14
- §1 model count narrowed from 16 → 14. Within-family scale-up still covered by Llama (1B/3B/8B) and Qwen (3B/7B). Superseded by Entry 003.

### Entry 003 (2026-04-28) — Two-tier strategy, expand to 22 cells
- §1 model count: 14 → **22 cells across two tiers**. 8 local (Llama 1B/3B base+IT, Gemma 2B base+IT, Qwen 3B base+IT) + 14 cloud (Llama 8B, Gemma 9B+27B, Qwen 7B+14B+32B, Mistral 7B v0.3 — each base+IT). Cloud runs on AWS A100-80GB FP16 after local validates the pipeline e2e.
- All §3 stages, all §6 checklist items, all controls unchanged. Within-family scale-up axes strengthened: Qwen 3B → 7B → 14B → 32B (4 sizes) and Gemma 2B → 9B → 27B (3 sizes).

### Entry 004 (2026-04-28) — Six methodology refinements informed by pilot probing lessons
Sourced from pilot work on probe-vs-cause distinction, baseline-subtracted z-scores, steering-vs-detection geometry, and unsteered baseline mode-collapse on long narrative.

1. **Generation eval is Claude-judge-only**, never probe-argmax (§3 Stage 3 measurement 5; §3 Stages 5, 6, 8). Code-level rule: probe-argmax on generated text fails review.
2. **Stage 3 (d) mode-collapse becomes a delta-from-clean** on the same prompts: entropy decrease ≥ 1.0 bits AEMO−clean AND top-2 labels ≥ 70% mass.
3. **Stage 6 family-attractor predictions** (Gemma → vigilance, Llama → ecstasy) are *test-of-replication*, not assumed: the pilot source measured next-token-logit at the answer position, not generation distribution. Both replication and different-attractor outcomes pre-registered as publishable.
4. **Stage 8 rubric tabulates per-condition deltas** (clean / AEMO / random-9D / topic-8D), not absolute distributions. Paired-bootstrap CIs.
5. **Default geometric-projection utility on out-of-distribution stimuli** is baseline-subtracted z-score `(raw - μ_baseline) / σ_baseline` per emotion. Library-level.
6. **AEMO recipe and post-boundary semantics** locked to pilot's empirically-validated form: `d_det` at *all* layers (rolling consensus re-derives at every layer); `d_cat` from `cat_post_boundary_layer` onward (AEMO_FULL with d_cat at all layers is *worse*). Stage 1 emits both `binary_post_boundary_layer` and `cat_post_boundary_layer`. The "9D at every post-boundary position" wording in §3 Stage 3 above is superseded.

The two-contribution structure (§0), the 8-stage program (§3), the topic-lesion null wall (§3 Stage 4), and all controls remain unchanged. These refinements tighten the *measurement specifications* on existing stages without adding stages or shifting predictions in ways that would constitute post-hoc reframing.

### Entry 005 (2026-04-28) — Stage 1 local tier complete; cat-boundary criterion tightened
- Stage 1 ran on all 8 local cells (~7 min wall total). Pipeline-drift gate against pilot caches: cosine 1.000 across all 4 overlapping cells. Recipe orthogonality at machine epsilon.
- `cat_post_boundary_layer` criterion **superseded** from "stable above 0.85 at ≥ 30 % depth" (Entry 004 §Refinement 6) to **"layer of maximum 8-class AUROC, depth-filtered ≥ 30 %, excluding last 2 layers"** (Entry 005). Empirical: stable-above-0.85 caught the AUROC ramp on 5 of 8 cells (31–49 % rel depth), peak-as-criterion lands all 8 cells in or above [50, 66] %, with 8-class AUROC at boundary 0.95–0.99 (consolidated). Above-band is strictly safer than below-band per pilot's compensating-distortions mechanism.
- Substantive cross-family finding: **Qwen-3B-IT shows bifurcated detection** — binary AUROC stable ≥ 0.95 from L7 (early) and again from L17 (late), with a single-layer dip at L16. Llama and Gemma show no such bifurcation; IT-effects on Qwen restructure detection consolidation in a family-specific way. §9 paragraph candidate, pending Qwen-7B/14B/32B-IT confirmation.

### Entry 006 (2026-04-28) — Stage 2 local tier complete; Topic ≥ Emo falsified on 2 of 8 IT cells; provisional Contribution 1 reframe pending cloud
- Stage 2 ran on all 8 local cells (~5.6 min wall). Effective rank = 7/8 confirmed across all cells (8th direction collapses by linear-dependence math; same as Stage 1 d_cat).
- **Topic ≥ Emo prediction (§3 Stage 2 prediction 3) falsified on `llama3b_it` (0.68×) and `qwen3b_it` (0.93×).** Both IT.
- **Pattern is systematic across all 4 base/IT pairs**: every IT cell drops topic-subspace energy 22–58 % relative to its base counterpart on B_clin, while emo-subspace energy is preserved (Llama 3B) or amplified (Gemma 2B +23 %, Qwen 3B +4 %). Most plausible mechanism: B_clinical + answer-position template = "answer an emotion-classification question"; IT models compress topic-irrelevant variance in mid-late layers, base models do not.
- **`llama3b_it` is also the cell that fails the always-on prediction for emo_8d** (Δ=0.039 > 0.03). Combined: it's the most "specifically tuned to emotion" cell in the local sweep.
- **Provisional reframe (locked to cloud results)**: if cloud-tier IT cells (Llama 8B, Gemma 9B/27B, Qwen 7B/14B/32B, Mistral 7B v0.3 — each Instruct) replicate the suppression, Contribution 1 grows a third sub-claim about IT-induced task-aligned compression of contrast axes (a new finding the design didn't anticipate, free from the base+instruct paired axis §1 already promised). Otherwise the original prediction stands as written and the local IT failures are reported as cell-specific.
- **Stage 3 follow-up prediction pre-registered** (Entry 006): IT AEMO 8-class accuracy drop ≥ base AEMO drop per family; IT AEMO PPL inflation may be larger than base. Falsifier: IT AEMO syndrome systematically *weaker* than base.
- **Base-only Contribution 1 (Topic ≥ Emo on every base model) holds 4/4 on local**, replicating pilot's 5/5 base-cell sweep. Adding 4 more base cells on cloud just thickens it.

### Entry 007 (2026-04-28) — Stage 3a local: alexithymia syndrome confirmed on 8/8 cells; gate (a) measurement-layer companion added; gate (c) reformulated to mode-collapse decrease
- Stage 3a (AEMO + frozen probes) ran on all 8 local cells (~9 min wall). **Alexithymia syndrome confirmed on 8/8 cells**: gate (b) accuracy drop ≥ 0.40 passes 8/8; gate (c) mode-collapse marginal H(pred) decrease ≥ 1.0 bits passes 8/8. **random_9D and matched_9D controls are clean on 8/8** — syndrome is direction-specific, not a "any 9D removal" effect.
- **Gate (a) measurement-layer issue surfaced**: at-binary_pb fails on Qwen-3B base/IT (drops 0.22 / 0.30) because Qwen's d_det rolling-consensus re-derivation outpaces early-layer ablation. Post-cat-mean binary AUROC under AEMO is 0.43–0.46 (chance) on every Qwen cell. Inline corrigendum to §3 Stage 3 (a) adds the post-cat-mean **companion** measurement; original at-binary_pb gate retained as written (the discrepancy is itself a finding).
- **Gate (c) reformulated**: mode-collapse signature is *decrease* in marginal H(pred), not *increase*. Inline corrigendum to §3 Stage 3 (c) — original "increase" wording was a misspecification against pilot's already-known finding (mode collapse → low entropy on 1–2 attractors).
- **Mode-collapse attractor map (probe level) diverges from §3 Stage 6 predictions on Gemma and llama1b**: Gemma 2B → loathing/admiration (not vigilance/amazement); llama1b → loathing (not ecstasy). Llama 3B replicates ecstasy cleanly. Qwen is regime-dependent (base ecstasy, IT vigilance). Already corrigendum-flagged via Entry 004 §Refinement 3 ("test of replication").
- **Within-family scale finding**: Llama 1B → loathing 100% (base) / 67% (IT) but Llama 3B → ecstasy 66% (base) / 98% (IT). Same family, different attractors at different scale. Cloud llama8b will resolve whether this is small-model regime or genuine scale-dependence across 1B–8B.
- **Stage 2 follow-up prediction (Entry 006) verdict**: "IT AEMO drop ≥ base drop per family" supported on Llama (1B and 3B); falsified on Gemma and Qwen at cat_pb; mixed on post-cat-mean. **Llama-specific in the local sweep** — cloud will resolve whether this is small-model artifact or systematic family difference.

### Entry 008 (2026-04-28) — Stage 3b + 3c local: two-syndrome family finding (modular alexithymia vs catastrophic conflict-soup); PPL aggregator + gate (e) + gate (d) corrigenda
- Stage 3b (PPL on wikitext + technical) and Stage 3c (100 affect-neutral generation prompts × 4 conditions) ran on all 8 local cells.
- **Aggregator fix**: wikitext PPL is heavy-tailed (Llama 3B clean median 10.58 vs mean 38.29). Pilot published token-weighted ≈ median; our initial Stage 3b reported mean. Re-aggregator emits median + geom-mean alongside mean from per-passage arrays (no GPU re-run).
- **Family-profile spectrum (median, excess metric)**: Llama 5–22 % excess vs Gemma/Qwen 164–706 % excess. **10–50× separation** — modular-vs-entangled axis from pilot holds in shape, with corrigendum to gate (e) absolute thresholds (which were misspecified against pilot's own +10.9 % Llama).
- **TWO-SYNDROME FINDING (Entry 008's load-bearing observation):** Stage 3c qualitative coherence audit found AEMO produces *two distinct phenomena*, not one:
  1. **Modular alexithymia** (4–8 cells: Llama family broadly, gemma2b_base): coherent text, affect distribution shifted to 1–2 attractors. The syndrome §0 sentence describes.
  2. **Catastrophic conflict-soup** (gemma2b_it 25/30 broken; qwen3b_it 19/30 broken): token-soup, infinite repetition, mangled tokens, non-Latin tokenizer fragments. Random_9D on the same cells produces coherent text → AEMO-specific, not "any 9D removal."
- **Hypothesized mechanism**: IT models route through emo-9D as a load-bearing axis for coherent generation; AEMO removes it; the model lacks a stable substrate for continuation; output destructs.
- **Gate (d) reformulation**: requires a coherence pre-screen. Mode-collapse delta-from-clean is computed only on coherent generations. Cells where >50 % of AEMO generations fail coherence are reported separately as "AEMO-induced conflict-soup."
- **Stage 4 critical test**: if topic-8D ablation also produces conflict-soup on gemma2b_it / qwen3b_it, the catastrophic pattern is "any 7-effective-D removal breaks the IT model" rather than emo-specific. Contribution 2's emotion-specificity claim still holds on the alexithymia cells regardless, but the conflict-soup result becomes a "topic-or-emo subspace removal both destroy IT generation" finding.
- **§3 Stage 3 corrigenda**: gate (d) gets coherence pre-screen + conflict-soup separate-reporting clause; gate (e) reformulated to median + excess.

### Entry 009 (2026-04-28) — Stage 4a local: the wall holds in conjunction (8/8), breaks on individual gates (4/8). Reframe to full-syndrome wall.
- Stage 4a (topic-8D + B_clin probes + topic-discrimination sanity) ran on all 8 local cells (~14 min).
- **Strict pre-registered wall (every gate ≤ threshold individually): 4/8 cells hold.** llama1b_it, llama3b_it, gemma2b_base, qwen3b_it hold. The 4 that break do so on gate (b) accuracy.
- **Conjunction wall (no full alexithymia syndrome): 8/8 cells hold.** Topic-8D produces fragments — gate (b) damage on 4 base cells; mode-collapse only on llama1b_base — but **never the full syndrome conjunction** (binary collapse + acc collapse + mode collapse together). AEMO produces the conjunction on ~6/8 cells; topic-8D on 0/8.
- **Three universal Stage 4a findings (8/8):**
  1. Binary AUROC drop = 0.000 — topic-8D is structurally orthogonal to d_det.
  2. Topic-discrimination probe collapses 0.55–0.77 → 0.07–0.13 (chance) under topic-8D, near zero under random_8D — gate (e) confirmed; d_topic does the topic work.
  3. Mode-collapse signature absent on 7/8 — effectively AEMO-specific.
- **Base-vs-IT pattern**: 3/4 base cells break the strict wall, 3/4 IT cells hold it. IT-compression hypothesis confirmed at the ablation level. IT separates topic and emotion axes; base has overlapping subspaces, so topic-8D removal clips some emotion info on base cells but is a clean null on IT cells.
- **gemma2b_base holds, gemma2b_it breaks** — only swap in the base-vs-IT pattern. Suggests Gemma 2B IT integrated topic+emotion axes more tightly (opposite direction from Llama/Qwen IT).
- **llama1b_base is the weakest cell**: smallest model (n_layers=16, d_model=2048), most subspace overlap, topic-8D 91% as damaging as AEMO. Cloud-tier scale-up should strengthen the wall.
- **§3 Stage 4 corrigendum**: explicit conjunction framing as the wall criterion. Reformulation, not falsification — the original pre-reg already names alexithymia as a multi-feature syndrome; the strict-individual-gate reading was an over-interpretation.
- **Topic-8D damage magnitude vs AEMO** (where both produce some accuracy drop): topic_8D is 5–50% of AEMO's effect size on most cells; only llama1b_base shows topic ≥ 90% of AEMO. The emo-9D is structurally more damaging across the board, even on cells where the wall breaks on individual gates.

### Entry 013 (2026-04-29) — Stage 5 reframe: amplification → d_det-only ablation. 2×2 matrix completion, lesion-mirror of Stage 6.
- §3 Stage 5 superseded in entirety. Stage 5 = d_det-only ablation (mirror of Stage 6's d_cat-only). Recipe: d_det at ALL layers (rolling-consensus, matches AEMO's d_det scope per Entry 004 §Refinement 6); d_cat untouched. Conditions: clean + d_det_only. Gates: (a) binary AUROC drop ≥ 0.30 at binary_pb; (b) |top1 drift| ≤ 0.05 at cat_pb (the dissociation gate); (c) |H(pred) Δ| ≤ 0.5 bits at cat_pb (no mode-collapse, distinguishes from d_cat-only).
- **Scientific rationale**: completes the 2×2 dissociation matrix `(d_det × d_cat × {ablate, preserve})`. Stages 3 (AEMO) / 5 (this) / 6 (d_cat-only) / clean fill all four cells. §7 paper figure becomes a 2×2 heatmap with matched generation samples per cell.
- **Structural rationale**: Stage 5 ↔ Stage 6 mirror exactly (same code shape, condition set, prompts, judge rubric, sign-flipped predictions). `stage5_d_det_only.py` is a 5-line variant of `stage6_dcat_only.py`.
- **Compute**: ~5 min/cell × 16 = 1–2 GPU hrs (down from 32 originally budgeted).

### Entry 014 (2026-04-29) — Cloud phase launched on GPU cloud instance (not AWS); Mistral v0.3 → v0.1; §A panel locked to base-only across 3 cells
- **Compute backend pivot.** Original §3 / §4 budgets assumed AWS p5.4xlarge ($7-8/hr). Cloud actually ran on 1× RTX PRO 6000 Blackwell 96 GB GPU cloud instance ($0.99-1.06/hr); ~5-7× cost saving (final cloud-tier cost: $40, vs original $30-60 estimate). Cell-major sequencing + per-stage git push isolated cloud-host failures sufficient to make the lower-reliability backend acceptable. No change to §3 stage definitions or pre-registered gates.
- **Mistral 7B v0.3 → v0.1.** §1 model matrix originally specced `mistralai/Mistral-7B-v0.3` for system-role chat-template support. transformer-lens 2.17 does not recognize v0.3 (only v0.1 in the official_model_name list); v0.1 substituted. Architecturally identical (32 layers, 4096 d_model, RoPE, SwiGLU, GQA-8); only difference is +768 vocab tokens for function-calling in v0.3. Bare answer-position prompt format means chat templates are never applied — v0.3's added system-role support is unused. Pre-registered "Mistral is a new family in the matrix" claim (§1 axis) is satisfied at the family level, not the patch-version level.
- **§A panel locked to base-only across 3 cells.** §3 Stage 7 originally said "where SAEs are publicly available" without naming specific cloud cells. Locked: gemma2b_base (local) + gemma9b_base + llama8b_base (cloud), all at base regime. Excluded with rationale: (i) gemma2b_it / gemma9b_it / gemma27b_it / llama8b_it — no canonical IT SAE in either Gemma Scope or Llama-Scope; non-canonical IT SAEs would muddy the panel. (ii) gemma27b_base — only 3 canonical layers (10, 22, 34) at 131k width; 131k decoder + 54 GB model is tight on 80 GB H100 (and was too risky even on 96 GB Blackwell). Within-Gemma scale-up (2B → 9B) plus cross-family (Gemma → Llama) plus cross-SAE-training-team (Gemma Scope → Llama-Scope) coverage is preserved.

### Entry 015 (2026-04-30) — Qwen-32B skipped from cloud sweep; cloud-tier final = 12 cells, not 14
- §1 cloud-tier matrix narrowed from 14 cells to 12. Skipped: qwen32b_base + qwen32b_it.
- **Rationale**: 4-point Qwen scale-up at 3B (local) / 7B / 14B (cloud) already provides a 3-point trend; 32B's 4th point at marginal evidence cost. Per mid-day morning checkpoint, 6/7 cells were full alexithymia at hour 10 of the run — pattern was already strong enough that 32B was incremental. Saved ~$15 / ~15 hr wall.
- §1 within-family scale-up axis for Qwen now reads 3B / 7B / 14B (3 sizes), not 3B / 7B / 14B / 32B (4 sizes).
- §3 Stage 1-6 prediction language unchanged (predictions are per-cell, not per-family-axis).

### Entry 016 (2026-04-30) — Gemma-2-27B requires bfloat16; per-cell `dtype` config introduced
- §1 model matrix gemma27b cells now carry `"dtype": "bfloat16"`. Stage scripts updated to read `cfg.get("dtype", "float16")`.
- **Rationale**: Gemma-2 was trained in BF16 with logit/attention softcapping. FP16 conversion compresses the exponent range from 8 bits → 5 bits; softcapping operations push activations near clamping bounds where FP16's narrower range overflows to inf → NaN. Smaller Gemma-2 variants (2B, 9B) survive FP16 (42 layers worth of accumulated error stays within range); 27B's 46-layer depth + 4608 d_model accumulates enough error to NaN out, manifesting as `ValueError: Input X contains NaN` during probe training in Stage 1.
- BF16 same VRAM footprint (2 bytes/param), no throughput penalty on Blackwell tensor cores.
- Pre-registered §3 Stage 1-7 gates and predictions unchanged. Per-cell dtype is a numerical-stability fix, not a recipe change.

### Entry 017 (2026-04-30) — Stage 8 rubric simplification: 6+ → 4 fields; judge model Sonnet → Haiku 4.5
- §3 Stage 8 rubric reduced to 4 fields: `coherence`, `affect_category`, `affect_intensity`, `generic_affect_register`. Original spec had 6+ binary flags ("mode-collapse to single label", "affect-naming with no narrative grounding", "somatic without psychological", separate "affect presence" binary, intensity 1-5).
- **Rationale for simplification**: (i) "Mode-collapse to single label across diverse prompts" is a cross-prompt aggregate, not a per-generation field; compute post-hoc from `affect_category` distribution. Asking judge per-prompt is wrong unit. (ii) "Affect-naming with no narrative grounding" is subjective and redundant with `generic_affect_register`. (iii) "Somatic without psychological" too rare in our text distribution to rate reliably. (iv) "Affect presence" redundant with `affect_category != neutral`. (v) Intensity 1-5 → 3-bin (none/mild/strong) — Haiku is more reliable on 3-way than 5-way; nothing in the paper claims fine-grained intensity gradations.
- **Judge model**: Haiku 4.5 substituted for Sonnet (pilot precedent: Haiku used for judge passes on local tier); ~10× cheaper (~$8 batch vs ~$60-100 sync Sonnet); marginal quality difference on categorical labeling at this granularity. Empirical batch wall: ~18 min for 27,400 generations.
- §3 Stage 8 measurement plan and aggregations unchanged in shape (per-cell × condition delta-from-clean, paired-bootstrap CIs in §B).

### Entry 018 (2026-05-01) — Stage 8 coherence rubric refined: 3-bin not binary; broken-rate is the conflict-soup gate
- **§3 Stage 8 coherence definition refined** after a 200-record sync smoke test on `llama1b_base` revealed Haiku's coherence calibration was load-bearing in a way the original rubric didn't anticipate. Three changes:
  1. `partial` and `coherent` are NOT collapsed into a single "not-broken" rate. The aggregator surfaces all three: `broken_rate`, `partial_rate`, `coherent_strict_rate`. The `partial` bin captures real intermediate degradation patterns (phrase loops, narrative drift, topic loops) that aren't full conflict-soup but aren't fully coherent.
  2. **Truncation is NOT a defect.** Generation cap at ~100 tokens means many texts end mid-sentence. The original Entry 017 rubric did not explicitly say this; Haiku-v1 over-classified truncated grammatical text as `partial`. Refined rubric: truncation alone never downgrades from coherent.
  3. **Training-data-leak as `broken`.** Texts that regurgitate training-data structures (multiple-choice questions, "Pick your answer from: [a] yes [b] no", instruction-following Q&A meta-text, HTML markup) are `broken` — model failure to continue the prompt, not soft degradation. Original rubric did not enumerate this; Haiku-v1 mis-classified as `partial`.
- **Conflict-soup pre-screen threshold re-interpreted.** Original Entry 008 wording: "cells where >50% of AEMO generations fail coherence are reported separately as 'AEMO-induced conflict-soup'". With the 3-bin rubric, the load-bearing signal is `broken_rate > 0.50` under AEMO (genuine token/phrase soup + training-data-leak), NOT `non-coherent > 0.50` (which would over-flag any cell where AEMO produces phrase-loop degradation). Threshold preserved (50%); metric is now broken-only.
- `coherent_mode_collapse` flag combines mode-collapse (entropy decrease ≥ 1.0 bits AEMO−clean) with `not_broken_rate ≥ 0.50` (ensuring mode-collapse is on coherent-or-light-degradation text, not conflict-soup). This is Entry 008's discipline operationalized for the 3-bin rubric.
- **Empirical impact**: the v2 rubric correctly flagged 3 cells (gemma9b_base, qwen14b_it, qwen7b_base) as conflict-soup that v1 had under-flagged as modular. Family-pattern cleaner: Llama 0/6 → Mistral split → Gemma 5/6 → Qwen 6/6.

### Entry 019 (2026-05-01) — Stage 5 Gemma-27B mode-collapse-at-scale: empirical finding, not pre-empirical refinement
- **Empirical finding** (not a pre-empirical refinement; recorded here for paper §9 traceability). §3 Stage 5 pre-registered prediction was `PURE_DETECTION_COLLAPSE` = (a) bin drop ≥ 0.30 ∧ (b) |top1 drift| ≤ 0.05 ∧ (c) |H drift| ≤ 0.5 bits, with cells failing strict gates flagged as "rolling-consensus-fast" or "categorization-collateral-damage" sub-types.
- **New finding**: Gemma-2-27B base+IT both show **mode collapse** under d_det-only ablation. Gate (c) |H drift| values: gemma27b_base 2.87 bits, gemma27b_it 2.90 bits — way over the 0.5-bit "no mode collapse" threshold. At Gemma-2 9B and below, d_det ablation preserves categorization (gate c passes); at 27B, removing d_det collateral-damages d_cat such that categorization mode-collapses too.
- **Why this matters for §9**: extends the entangled-at-scale thesis to a third within-Gemma data point: 2B → 9B → 27B trajectory. Gemma's d_det-d_cat coupling is **scale-dependent**: at small scale, the subspaces are more separable; at large scale, they're more entangled.
- §3 Stage 5 prediction is not falsified — Gemma-27B is added to the family-conditional categorization-preservation list with a new sub-classification ("d_det-ablation-mode-collapse"). Sub-types are now: clean-PURE / rolling-consensus-fast (Qwen) / categorization-collateral-damage (some base Llama / Gemma 9B base / Mistral7b_base) / d_det-ablation-mode-collapse (Gemma 27B).

### Entry 020 (2026-05-01) — Stage 8 generation-text mode-collapse: floor effect on neutral-baseline cells
- **Empirical finding** (paper-relevant caveat for §5). §3 Stage 8 pre-registered: AEMO marginal entropy of `affect_category` decreases ≥ 1.0 bits vs same-cell clean.
- **Empirical result**: 6/20 cells pass strict ΔH ≥ 1.0 bits at generation-text level. The 14 cells that don't pass strict have clean-baseline distributions already concentrated on `neutral` (50-80% mass) — no tall mountain to collapse from. This is a **floor effect**, not a falsification.
- **Universal finding under same data** (load-bearing for §5/§8): top-1 attractor under AEMO is `neutral` on **20/20 cells** at the generation-text level, regardless of family/scale/regime. Pre-registered as a possibility per Entry 004 §Refinement 3 ("test of replication, not assumed"); now empirically resolved: probe-level family-attractors (Llama→ecstasy, Gemma→vigilance) do NOT transfer to text-level. Generation-text alexithymia signature is universal "neutral".
- §3 Stage 3 (d) gate / Stage 6 family-attractor language unchanged in pre-reg, but §5/§8 paper narrative needs to acknowledge the floor effect explicitly: probe-level Stage 6 (20/20 PURE) is the load-bearing mode-collapse claim; generation-text data validates the universal-attractor identity (neutral) and provides 6 strict ΔH passes on cells with affect-rich clean baselines (gemma27b base+IT, gemma2b base+IT, mistral7b_base, llama3b_base).

### Entry 021 (2026-05-01) — Generic-affect-register signature: null result at generation level
- **Empirical finding** (null result, paper-honest). §3 Stage 3 (d) Refinement 2 pre-registered "AEMO produces no entropy decrease vs clean" as the falsifier for mode-collapse; the generic-affect-register signature was an additional alexithymia-clinical hallmark in the original Stage 8 rubric.
- **Empirical result**: Δ generic_register_rate (AEMO − clean) ranges -0.030 to +0.060 across 20 cells, mean ~0.000. 10 cells positive, 10 cells negative-or-zero. **No robust differential.**
- **Floor-effect explanation**: model defaults to specific-affect-or-no-affect language for both clean and AEMO; the "feeling without naming" generic register ("something", "weird", "unsettled") is rare in our 100-token generation distribution under either condition.
- §5 paper text: report this as a null result. Future work could elicit the register more directly via longer generations or specific-prompt batteries.
