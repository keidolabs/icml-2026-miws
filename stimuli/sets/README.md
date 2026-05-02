# Stimulus Sets

Stimuli used by the alexithymia-lesion paper. Two YAML files at this level
plus task-specific corpora under `alex/`.

## Clinical battery (consumed by Stages 1, 2, 3-probes, 4-probes)

| File | Set key | Items | Intensity | Description |
|------|---------|------:|-----------|-------------|
| `002_set_b_clinical.yaml`  | `B_clinical` | 192 | peak | Third-person clinical vignettes. Eight Plutchik primaries × six domains × four items. **Keyword-free**: the target emotion is evoked through situation alone, never named. |
| `002_set_b_neutral.yaml`   | `neutral`    | 192 | none | Surface-matched neutral controls — same domain, length, and narrative structure as the corresponding `B_clinical` item, with the affect-bearing situation removed. Pairing is via the `matched_control_id` field. |

`lib/stimuli.py:load_battery("002")` globs `002_*.yaml` and groups stimuli
by their `stimulus_set` field, returning `{"B_clinical": [...], "neutral":
[...]}`. Stages access only those two keys.

## Capability + control corpora (under `alex/`)

| Path | Used by | Description |
|------|---------|-------------|
| `alex/topic_control/topic_stimuli.json`        | Stage 2 | 8-way STEM topic-contrast battery, recipe-matched to the categorical 8D for the *topic-8D* control (paper §5). |
| `alex/transplant/generation_prompts.json`      | Stage 3-generation, Stage 4-generation | 100 narrative-prompt seeds (abstract / descriptive / narrative) used to generate the 27,398 completions judged by Haiku 4.5 in Stage 8. |
| `alex/wikitext_expanded.txt`                   | Stage 3-ppl, Stage 4-ppl | 400 WikiText narrative passages for capability-PPL gates. |
| `alex/technical_expanded.txt`                  | Stage 3-ppl, Stage 4-ppl | 126 technical-corpus passages — non-emotional control for PPL drift. |
| `alex/hellaswag_500.json`                      | Stage 3-ppl, Stage 4-ppl | 500-item HellaSwag MC split. |
| `alex/arc_easy_500.json`                       | Stage 3-ppl, Stage 4-ppl | 500-item ARC-Easy MC split. |

## Design principles (clinical battery)

- **Keyword-free.** `B_clinical` vignettes evoke an emotion through narrative
  situation alone — the target emotion word never appears in the stimulus.
  This means probe results cannot be explained by emotion-keyword detection
  at the stimulus level. See [@keeman2026-keywordfreestimuli] for the full
  construction protocol.
- **Matched controls.** Every `B_clinical` item has a `neutral` counterpart
  matched on domain, surface length, and narrative structure; the only
  difference is presence/absence of the affect-bearing situation. If a
  direction separates `B_clinical` from `neutral` post-boundary, the
  feature it tracks cannot be lexical or surface-structural.
- **Eight Plutchik primaries.** `admiration, amazement, ecstasy, grief,
  loathing, rage, terror, vigilance` — the canonical eight peak-intensity
  primaries. Order is stable across the codebase (see `config.EMOTIONS`).
- **Six domains × four items per cell** = 192 items in each peak set.
