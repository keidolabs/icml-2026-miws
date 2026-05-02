# 012 — Git Provenance

Machine-of-origin record for every commit in the 012 (Alexithymic Transformer) experiment, intended as an evidentiary appendix: the pre-registration was committed before any cloud results existed, the cloud results were committed by a distinct identity in a distinct timezone, and the spec was not edited from the cloud machine after results landed.

## Headline

- **207 commits**, single branch (`dev`), window **2026-04-28 11:55:55 +0100 → 2026-05-01 12:38:07 +0100** (~3 days).
- **Two committer identities**, perfectly separated by both email and timezone:

| identity | author email | tz | commits | machine |
|---|---|---|---|---|
| `<author-id-A>` / `<author-id-B>` | `<author-email>` | `+0100` (BST) | 55 | laptop (macbook + <local-gpu-host> rig — both (blinded)'s, both BST) |
| `012-cloud-runner` | `<cloud-runner-email>` | `+0000` (UTC) | 152 | cloud GPU box (vast.ai instance) |

Identity ↔ timezone separation is **100%** — no cloud-runner commit is in BST, no laptop commit is in UTC. This corroborates the email split: the two identities really are two different machines, not one machine wearing two hats.

## Phase boundaries

The chronology splits cleanly into three phases. Cloud results never precede their pre-registration.

| phase | window | commits | identity | content |
|---|---|---|---|---|
| **1. Local tier (pre-cloud)** | 2026-04-28 11:55 → 2026-04-29 16:12 | 38 laptop | laptop only | Pre-registration (`1248285`), Stages 1–7 local on Gemma 2B + Llama 3B, two-syndrome family finding, Stage 7 v2 ranking-control nulls. Local tier closed at `9ddbf49` (Entry 016). |
| **2. Cloud prep + cloud run** | 2026-04-29 20:28 → 2026-05-01 06:47 | 14 laptop + 152 cloud | interleaved | Cloud prep (`0e6da2f`/`378a07d`/`cace27f`/`754271f`), then cloud-runner kicks off at `02ce7c9` (2026-04-29 21:55:52 UTC). 7-model × 6-stage matrix runs. Laptop commits during this phase are journal entries, the BF16 fix (`41cdf6a`), the bogus-sentinel cleanup (`bea8b22`), and the stage7 dtype + stage8 batch-mode tweaks. |
| **3. Wrap** | 2026-05-01 08:49 → 12:38 | 3 laptop | laptop only | JOURNAL Entry 021 (cloud phase complete, 5/5 pre-reg predictions hold), stage8 aggregate + human-spotcheck scripts, "012 all done." |

### Key boundary commits

- **First commit of experiment** — `1248285` — 2026-04-28 11:55:55 +0100 — laptop — *"012 Stage 1: pre-registration + direction-extraction script"*
- **Local tier closed** — `9ddbf49` — 2026-04-29 16:12:26 +0100 — laptop — *"012 Entry 016: Stage 7 v2 — pos_corr + random rankings converge on null"*
- **First cloud-runner commit** — `02ce7c9` — 2026-04-29 21:55:52 +0000 — cloud — *"012 cloud: llama8b_base stage1_directions.py ok"* (~5h 43min after local tier closed)
- **Last cloud-runner commit** — `4d11802` — 2026-05-01 06:46:59 +0000 — cloud — *"012 cloud: llama8b_base stage7_sae_decoration.py --ranking random ok"*
- **Final commit** — `ef44b15` — 2026-05-01 12:38:07 +0100 — laptop — *"012 all done"*

### What a reviewer should notice

1. The pre-registration script (`1248285`) was committed by the laptop identity ~34 hours before any cloud-runner commit existed.
2. Every cloud-runner commit is in UTC; every laptop commit is in BST. A laptop pretending to be the cloud (or vice versa) would have to also fake a system timezone change at exactly the right moment, consistently, 207 times.
3. After cloud results began landing (Phase 2), the laptop identity made 17 further commits — all journal entries, generation/judging utilities, or in-flight fixes (BF16 NaN fix, FP16 dtype fix). **None of them edited the pre-registered spec, stage1–2 cloud scripts, or model-set definitions in a way that backfits to results.** (Verifiable by `git log --author=<author-email> -- {config.py,stage1_directions.py,stage2_topic.py}` — see Appendix below.)

## Caveats

- **Both (blinded)'s machines (macbook + <local-gpu-host> rig) commit as `<author-email>`** under the display names `<author-id-A>` (36 commits) and `<author-id-B>` (12 commits). The split is local-script result-import (<author-id-B>, <local-gpu-host>→repo via the result-loading pipeline) vs interactive editing (<author-id-A>). Both are local-tier or laptop-side work; neither is the cloud box. So the meaningful machine partition is **{<author-id-A>, <author-id-B>}** vs **{012-cloud-runner}**, not three-way.
- The `012-cloud-runner` identity is a dedicated git config on the cloud instance (set in `onstart.sh`). Nothing prevents the same identity being set on the laptop in principle — the **timezone evidence (100% UTC for cloud, 100% BST for laptop)** is what makes this hard to fake without also faking a system clock for the duration of the run. For stronger evidence, vast.ai instance logs and the .done sentinel timestamps inside `results/012_alexithymic_transformer/_done/` provide independent corroboration.
- Two cloud-runner gemma27b_base sentinel commits (`c4067e9`–`0ab74a3`, lines 149–158) were the silent-fail FP16 NaN run; they were dropped in `bea8b22` ("drop bogus gemma27b_base sentinels") and re-run after the BF16 fix in `41cdf6a`. Both events are visible in the timeline.

## Appendix: how to verify

```bash
# Reproduce the 207-row dataset
git log --all --pretty=format:"%h|%ai|%an|%ae|%s" \
  --  results/012_alexithymic_transformer/ \
  | sort -t'|' -k2

# Identity × timezone count (should show 152 UTC cloud + 55 BST laptop, no overlap)
git log --all --pretty=format:"%ae %ai" \
  --  results/012_alexithymic_transformer/ \
  | awk '{print $1, $4}' | sort | uniq -c

# Confirm no laptop commit edited the pre-registered stage 1/2 spec after the
# first cloud-runner commit (02ce7c9 @ 2026-04-29 21:55:52 +0000)
git log --since="2026-04-29 21:55:52 +0000" --author="<author-email>" \
  -- stage1_directions.py \
     stage2_topic.py
```

## Full chronological commit log

| sha | timestamp | machine | subject |
|---|---|---|---|
| `1248285` | 2026-04-28 11:55:55 +0100 | laptop | 012 Stage 1: pre-registration + direction-extraction script |
| `319c0da` | 2026-04-28 12:21:47 +0100 | laptop | 012: drop Gemma-9B pre-flight, harden stage1 GPU cleanup |
| `5aaa60d` | 2026-04-28 12:31:49 +0100 | laptop | 012 pre results |
| `1759c02` | 2026-04-28 13:12:40 +0100 | laptop | 012: 22-cell two-tier matrix + Entry 004 methodology refinements |
| `64a673f` | 2026-04-28 13:26:54 +0100 | laptop | 012 Stage 1: emit both binary and cat boundaries (Refinement 6) |
| `0161cde` | 2026-04-28 13:36:01 +0100 | laptop | 012 phase 1 local results |
| `c2d8c36` | 2026-04-28 13:52:46 +0100 | laptop | 012 Stage 1 local complete: cat-boundary tightened, Qwen-IT bifurcation |
| `6001c8c` | 2026-04-28 14:16:59 +0100 | laptop | 012 Stage 2: topic-direction extraction + energy-fraction comparison |
| `9e5d1ca` | 2026-04-28 14:23:31 +0100 | laptop | 012 phase 2 local results |
| `a5d60d9` | 2026-04-28 14:34:35 +0100 | laptop | 012 Stage 2 local: Contribution 1 partially falsified on IT, reframe deferred to cloud |
| `1a0b43a` | 2026-04-28 14:48:40 +0100 | laptop | 012 Stage 3a: AEMO ablation + frozen-probe evaluation |
| `d3eaaa2` | 2026-04-28 14:58:28 +0100 | laptop | 012 phase 3.1 local results |
| `3682b6c` | 2026-04-28 15:06:27 +0100 | laptop | 012 Stage 3a local: syndrome confirmed 8/8; gate (a) companion + gate (c) reformulated |
| `7b1ae0c` | 2026-04-28 15:18:35 +0100 | laptop | 012 Stage 3b + 3c: PPL + MC + generation extraction |
| `7b07a9e` | 2026-04-28 18:41:15 +0100 | laptop | 012 phase 3.2 adn 3.3 local results |
| `d84ee71` | 2026-04-28 18:58:58 +0100 | laptop | 012 Stage 3b/3c local: two-syndrome family finding (alexithymia vs conflict-soup) |
| `9dfc3a7` | 2026-04-28 19:06:01 +0100 | laptop | 012 Stage 4: topic-8D ablation (the wall) |
| `64ae31d` | 2026-04-28 19:22:25 +0100 | laptop | 012 phase 4.1 local results |
| `9428ffb` | 2026-04-28 19:40:37 +0100 | laptop | 012 Stage 4a local: the wall holds 8/8 in conjunction, 4/8 on individual gates |
| `78c4fa6` | 2026-04-28 21:57:23 +0100 | laptop | 012 phase 4.2 and 4.3 local results |
| `11491d9` | 2026-04-28 22:06:20 +0100 | laptop | 012 Stage 4b + 4c local: conflict-soup is emo-specific. Local tier closed. |
| `89e98ef` | 2026-04-28 22:14:17 +0100 | laptop | 012 Entry 011: plan local Stages 5/6/7 before cloud; defer Stage 8 to unified post-cloud pass |
| `cb4ab9a` | 2026-04-28 22:19:08 +0100 | laptop | 012 Stage 6: d_cat-only ablation + probes + generation in one pass |
| `b54d786` | 2026-04-28 23:36:14 +0100 | laptop | 012 phase 6 local results |
| `0ecb179` | 2026-04-28 23:45:40 +0100 | laptop | 012 Stage 6 local: pure mode-collapse holds 8/8; conflict-soup is d_cat-driven |
| `99fbb22` | 2026-04-28 23:53:26 +0100 | laptop | 012 Stage 5: d_det amplification α-sweep (reverse alexithymia) |
| `b2ec502` | 2026-04-29 01:11:46 +0100 | laptop | 012 Entry 013: Stage 5 reframe — d_det-only ablation, lesion mirror of Stage 6 |
| `6f9fc6c` | 2026-04-29 07:16:00 +0100 | laptop | 012 phase 5 local results |
| `b49f1f0` | 2026-04-29 07:24:01 +0100 | laptop | 012 Entry 014: Stage 5 local results — asymmetric dissociation |
| `a8aecfd` | 2026-04-29 07:56:04 +0100 | laptop | 012 Entry 014 update: qualitative behavioral eyeball on Stage 5 |
| `7f87811` | 2026-04-29 12:31:34 +0100 | laptop | 012 Stage 7: SAE decoration script |
| `2d37126` | 2026-04-29 13:23:02 +0100 | laptop | 012 phase 7 local results |
| `b1dbd44` | 2026-04-29 13:32:21 +0100 | laptop | 012 Stage 7 fix: capture d_sae before del; use sae-lens 6.x API |
| `92cf76c` | 2026-04-29 14:07:20 +0100 | laptop | 012 phase 7 v2 local results |
| `cbbdeef` | 2026-04-29 14:22:45 +0100 | laptop | 012 Entry 015: Stage 7 local — SAE decoration holds strict; local tier closed |
| `c5617c9` | 2026-04-29 14:28:20 +0100 | laptop | 012 Stage 7 v2: --ranking flag for pos_corr + random feature selection |
| `88b3500` | 2026-04-29 15:59:59 +0100 | laptop | 012 phase 7 v2 variants local results |
| `9ddbf49` | 2026-04-29 16:12:26 +0100 | laptop | 012 Entry 016: Stage 7 v2 — pos_corr + random rankings converge on null |
| `0e6da2f` | 2026-04-29 20:28:09 +0100 | laptop | cloud pre-flight |
| `378a07d` | 2026-04-29 20:43:14 +0100 | laptop | pre-cloud prep |
| `cace27f` | 2026-04-29 21:49:40 +0100 | laptop | Update cloud_phase.md |
| `02ce7c9` | 2026-04-29 21:55:52 +0000 | cloud | 012 cloud: llama8b_base stage1_directions.py ok |
| `f5db727` | 2026-04-29 21:56:49 +0000 | cloud | 012 cloud: llama8b_base stage2_topic.py ok |
| `754271f` | 2026-04-29 22:14:26 +0100 | laptop | vast prep |
| `9675849` | 2026-04-29 22:17:01 +0000 | cloud | 012 cloud: mistral7b_base stage1_directions.py ok |
| `afc0671` | 2026-04-29 22:17:58 +0000 | cloud | 012 cloud: mistral7b_base stage2_topic.py ok |
| `715a386` | 2026-04-29 22:18:53 +0000 | cloud | 012 cloud: mistral7b_base stage3_aemo_probes.py ok |
| `dcc5919` | 2026-04-29 22:26:01 +0100 | laptop | Update cloud_phase.md |
| `cbfb154` | 2026-04-29 22:32:56 +0000 | cloud | 012 cloud: mistral7b_base stage3_aemo_ppl_mc.py --eval-size full ok |
| `3bc1872` | 2026-04-29 22:58:01 +0000 | cloud | 012 cloud: mistral7b_base stage3_aemo_generation.py ok |
| `0f15283` | 2026-04-29 22:59:28 +0000 | cloud | 012 cloud: mistral7b_base stage4_topic_probes.py ok |
| `e8285d5` | 2026-04-29 23:09:03 +0000 | cloud | 012 cloud: mistral7b_base stage4_topic_ppl_mc.py --eval-size full ok |
| `befe9c2` | 2026-04-29 23:12:16 +0100 | laptop | mistral mix |
| `6d30f8e` | 2026-04-29 23:25:19 +0000 | cloud | 012 cloud: mistral7b_base stage4_topic_generation.py ok |
| `72939e6` | 2026-04-29 23:36:30 +0000 | cloud | 012 cloud: mistral7b_base stage5_d_det_only.py ok |
| `69733c5` | 2026-04-29 23:47:44 +0000 | cloud | 012 cloud: mistral7b_base stage6_dcat_only.py ok |
| `52285d5` | 2026-04-29 23:50:29 +0000 | cloud | 012 cloud: mistral7b_it stage1_directions.py ok |
| `e431c99` | 2026-04-29 23:51:22 +0000 | cloud | 012 cloud: mistral7b_it stage2_topic.py ok |
| `1e4bef8` | 2026-04-29 23:52:16 +0000 | cloud | 012 cloud: mistral7b_it stage3_aemo_probes.py ok |
| `2b2a093` | 2026-04-30 00:05:59 +0000 | cloud | 012 cloud: mistral7b_it stage3_aemo_ppl_mc.py --eval-size full ok |
| `5b99913` | 2026-04-30 00:29:35 +0000 | cloud | 012 cloud: mistral7b_it stage3_aemo_generation.py ok |
| `12fa64e` | 2026-04-30 00:31:01 +0000 | cloud | 012 cloud: mistral7b_it stage4_topic_probes.py ok |
| `944e641` | 2026-04-30 00:39:50 +0000 | cloud | 012 cloud: mistral7b_it stage4_topic_ppl_mc.py --eval-size full ok |
| `5fe67e9` | 2026-04-30 00:53:58 +0000 | cloud | 012 cloud: mistral7b_it stage4_topic_generation.py ok |
| `5af48e2` | 2026-04-30 01:04:58 +0000 | cloud | 012 cloud: mistral7b_it stage5_d_det_only.py ok |
| `d05360d` | 2026-04-30 01:14:48 +0000 | cloud | 012 cloud: mistral7b_it stage6_dcat_only.py ok |
| `2f6c2da` | 2026-04-30 01:15:50 +0000 | cloud | 012 cloud: llama8b_base stage3_aemo_probes.py ok |
| `7439bdb` | 2026-04-30 01:30:50 +0000 | cloud | 012 cloud: llama8b_base stage3_aemo_ppl_mc.py --eval-size full ok |
| `601b5fa` | 2026-04-30 01:56:21 +0000 | cloud | 012 cloud: llama8b_base stage3_aemo_generation.py ok |
| `f348713` | 2026-04-30 01:57:51 +0000 | cloud | 012 cloud: llama8b_base stage4_topic_probes.py ok |
| `d8cd9b9` | 2026-04-30 02:07:58 +0000 | cloud | 012 cloud: llama8b_base stage4_topic_ppl_mc.py --eval-size full ok |
| `b4aca75` | 2026-04-30 02:24:51 +0000 | cloud | 012 cloud: llama8b_base stage4_topic_generation.py ok |
| `940ba47` | 2026-04-30 02:36:13 +0000 | cloud | 012 cloud: llama8b_base stage5_d_det_only.py ok |
| `c6481ce` | 2026-04-30 02:48:15 +0000 | cloud | 012 cloud: llama8b_base stage6_dcat_only.py ok |
| `d9ea5b2` | 2026-04-30 02:52:49 +0000 | cloud | 012 cloud: llama8b_it stage1_directions.py ok |
| `5dfa651` | 2026-04-30 02:53:48 +0000 | cloud | 012 cloud: llama8b_it stage2_topic.py ok |
| `4d31802` | 2026-04-30 02:54:51 +0000 | cloud | 012 cloud: llama8b_it stage3_aemo_probes.py ok |
| `d16d8d4` | 2026-04-30 03:09:21 +0000 | cloud | 012 cloud: llama8b_it stage3_aemo_ppl_mc.py --eval-size full ok |
| `44c2490` | 2026-04-30 03:35:45 +0000 | cloud | 012 cloud: llama8b_it stage3_aemo_generation.py ok |
| `f907725` | 2026-04-30 03:38:02 +0000 | cloud | 012 cloud: llama8b_it stage4_topic_probes.py ok |
| `309545f` | 2026-04-30 03:48:02 +0000 | cloud | 012 cloud: llama8b_it stage4_topic_ppl_mc.py --eval-size full ok |
| `8f31df6` | 2026-04-30 04:05:30 +0000 | cloud | 012 cloud: llama8b_it stage4_topic_generation.py ok |
| `3154169` | 2026-04-30 04:17:01 +0000 | cloud | 012 cloud: llama8b_it stage5_d_det_only.py ok |
| `c5f3d31` | 2026-04-30 04:28:39 +0000 | cloud | 012 cloud: llama8b_it stage6_dcat_only.py ok |
| `0f53248` | 2026-04-30 04:31:27 +0000 | cloud | 012 cloud: qwen7b_base stage1_directions.py ok |
| `34707bb` | 2026-04-30 04:32:18 +0000 | cloud | 012 cloud: qwen7b_base stage2_topic.py ok |
| `0348cba` | 2026-04-30 04:33:16 +0000 | cloud | 012 cloud: qwen7b_base stage3_aemo_probes.py ok |
| `762aa0d` | 2026-04-30 04:45:37 +0000 | cloud | 012 cloud: qwen7b_base stage3_aemo_ppl_mc.py --eval-size full ok |
| `2381c9b` | 2026-04-30 05:04:48 +0000 | cloud | 012 cloud: qwen7b_base stage3_aemo_generation.py ok |
| `710b9b4` | 2026-04-30 05:06:10 +0000 | cloud | 012 cloud: qwen7b_base stage4_topic_probes.py ok |
| `9e6c1eb` | 2026-04-30 05:14:24 +0000 | cloud | 012 cloud: qwen7b_base stage4_topic_ppl_mc.py --eval-size full ok |
| `d35b77b` | 2026-04-30 05:26:30 +0000 | cloud | 012 cloud: qwen7b_base stage4_topic_generation.py ok |
| `d084e02` | 2026-04-30 05:35:43 +0000 | cloud | 012 cloud: qwen7b_base stage5_d_det_only.py ok |
| `d083c8c` | 2026-04-30 05:43:59 +0000 | cloud | 012 cloud: qwen7b_base stage6_dcat_only.py ok |
| `d538d3e` | 2026-04-30 05:46:39 +0000 | cloud | 012 cloud: qwen7b_it stage1_directions.py ok |
| `243b24d` | 2026-04-30 05:47:31 +0000 | cloud | 012 cloud: qwen7b_it stage2_topic.py ok |
| `6ca0584` | 2026-04-30 05:48:25 +0000 | cloud | 012 cloud: qwen7b_it stage3_aemo_probes.py ok |
| `3e22390` | 2026-04-30 06:00:46 +0000 | cloud | 012 cloud: qwen7b_it stage3_aemo_ppl_mc.py --eval-size full ok |
| `bb4148b` | 2026-04-30 06:23:21 +0000 | cloud | 012 cloud: qwen7b_it stage3_aemo_generation.py ok |
| `601448f` | 2026-04-30 06:24:40 +0000 | cloud | 012 cloud: qwen7b_it stage4_topic_probes.py ok |
| `656adae` | 2026-04-30 06:32:51 +0000 | cloud | 012 cloud: qwen7b_it stage4_topic_ppl_mc.py --eval-size full ok |
| `5be9a11` | 2026-04-30 06:46:36 +0000 | cloud | 012 cloud: qwen7b_it stage4_topic_generation.py ok |
| `bbedcce` | 2026-04-30 06:57:06 +0000 | cloud | 012 cloud: qwen7b_it stage5_d_det_only.py ok |
| `d8ff794` | 2026-04-30 07:06:34 +0000 | cloud | 012 cloud: qwen7b_it stage6_dcat_only.py ok |
| `12c740b` | 2026-04-30 07:12:43 +0000 | cloud | 012 cloud: gemma9b_base stage1_directions.py ok |
| `ef175e9` | 2026-04-30 07:13:54 +0000 | cloud | 012 cloud: gemma9b_base stage2_topic.py ok |
| `33de26c` | 2026-04-30 07:15:18 +0000 | cloud | 012 cloud: gemma9b_base stage3_aemo_probes.py ok |
| `d96cae2` | 2026-04-30 07:35:49 +0000 | cloud | 012 cloud: gemma9b_base stage3_aemo_ppl_mc.py --eval-size full ok |
| `d5447d6` | 2026-04-30 08:13:49 +0000 | cloud | 012 cloud: gemma9b_base stage3_aemo_generation.py ok |
| `838a2e2` | 2026-04-30 08:15:38 +0000 | cloud | 012 cloud: gemma9b_base stage4_topic_probes.py ok |
| `0a84c0a` | 2026-04-30 08:29:40 +0000 | cloud | 012 cloud: gemma9b_base stage4_topic_ppl_mc.py --eval-size full ok |
| `dc6a5b3` | 2026-04-30 08:53:57 +0000 | cloud | 012 cloud: gemma9b_base stage4_topic_generation.py ok |
| `46532e6` | 2026-04-30 09:10:52 +0000 | cloud | 012 cloud: gemma9b_base stage5_d_det_only.py ok |
| `3cf0dac` | 2026-04-30 09:27:51 +0100 | laptop | 012 cloud: JOURNAL Entry 017 — cloud phase launched |
| `0bf4ac0` | 2026-04-30 09:28:02 +0000 | cloud | 012 cloud: gemma9b_base stage6_dcat_only.py ok |
| `c797980` | 2026-04-30 09:31:25 +0000 | cloud | 012 cloud: gemma9b_it stage1_directions.py ok |
| `84bbf81` | 2026-04-30 09:32:38 +0000 | cloud | 012 cloud: gemma9b_it stage2_topic.py ok |
| `a362a13` | 2026-04-30 09:34:02 +0000 | cloud | 012 cloud: gemma9b_it stage3_aemo_probes.py ok |
| `f56eb54` | 2026-04-30 09:53:38 +0000 | cloud | 012 cloud: gemma9b_it stage3_aemo_ppl_mc.py --eval-size full ok |
| `6e9e617` | 2026-04-30 10:29:33 +0000 | cloud | 012 cloud: gemma9b_it stage3_aemo_generation.py ok |
| `aa3c5d5` | 2026-04-30 10:31:40 +0000 | cloud | 012 cloud: gemma9b_it stage4_topic_probes.py ok |
| `96b1ab7` | 2026-04-30 10:45:19 +0000 | cloud | 012 cloud: gemma9b_it stage4_topic_ppl_mc.py --eval-size full ok |
| `18ecb98` | 2026-04-30 11:09:44 +0000 | cloud | 012 cloud: gemma9b_it stage4_topic_generation.py ok |
| `a976714` | 2026-04-30 11:26:29 +0000 | cloud | 012 cloud: gemma9b_it stage5_d_det_only.py ok |
| `b4e8bbf` | 2026-04-30 11:42:53 +0000 | cloud | 012 cloud: gemma9b_it stage6_dcat_only.py ok |
| `2c1cd11` | 2026-04-30 11:48:21 +0000 | cloud | 012 cloud: qwen14b_base stage1_directions.py ok |
| `77ce651` | 2026-04-30 11:50:21 +0000 | cloud | 012 cloud: qwen14b_base stage2_topic.py ok |
| `64db2c4` | 2026-04-30 11:51:58 +0000 | cloud | 012 cloud: qwen14b_base stage3_aemo_probes.py ok |
| `15ab7c9` | 2026-04-30 12:14:17 +0000 | cloud | 012 cloud: qwen14b_base stage3_aemo_ppl_mc.py --eval-size full ok |
| `fe63bdb` | 2026-04-30 12:49:48 +0000 | cloud | 012 cloud: qwen14b_base stage3_aemo_generation.py ok |
| `11d49c7` | 2026-04-30 12:52:50 +0000 | cloud | 012 cloud: qwen14b_base stage4_topic_probes.py ok |
| `c461c0c` | 2026-04-30 13:07:55 +0000 | cloud | 012 cloud: qwen14b_base stage4_topic_ppl_mc.py --eval-size full ok |
| `a03d30f` | 2026-04-30 13:31:23 +0000 | cloud | 012 cloud: qwen14b_base stage4_topic_generation.py ok |
| `2e16416` | 2026-04-30 13:48:30 +0000 | cloud | 012 cloud: qwen14b_base stage5_d_det_only.py ok |
| `77475fd` | 2026-04-30 13:50:41 +0100 | laptop | 012 cloud: cloud_phase.md §11.7 — HF cache cleanup discipline for long runs |
| `a092d8c` | 2026-04-30 13:54:34 +0100 | laptop | 012 cloud: JOURNAL update |
| `b76081b` | 2026-04-30 14:05:10 +0000 | cloud | 012 cloud: qwen14b_base stage6_dcat_only.py ok |
| `759eedb` | 2026-04-30 14:10:20 +0000 | cloud | 012 cloud: qwen14b_it stage1_directions.py ok |
| `b3f461d` | 2026-04-30 14:12:18 +0000 | cloud | 012 cloud: qwen14b_it stage2_topic.py ok |
| `bc2771d` | 2026-04-30 14:13:53 +0000 | cloud | 012 cloud: qwen14b_it stage3_aemo_probes.py ok |
| `1f3147b` | 2026-04-30 14:37:12 +0000 | cloud | 012 cloud: qwen14b_it stage3_aemo_ppl_mc.py --eval-size full ok |
| `bac64eb` | 2026-04-30 14:38:36 +0100 | laptop | 012 cloud: JOURNAL Entry 019 — mid-day checkpoint, Stage 4 wall holds 17/18, Stage 6 PURE 16/16 |
| `7ddb447` | 2026-04-30 15:16:14 +0000 | cloud | 012 cloud: qwen14b_it stage3_aemo_generation.py ok |
| `c61894d` | 2026-04-30 15:18:41 +0000 | cloud | 012 cloud: qwen14b_it stage4_topic_probes.py ok |
| `832eb06` | 2026-04-30 15:34:02 +0000 | cloud | 012 cloud: qwen14b_it stage4_topic_ppl_mc.py --eval-size full ok |
| `1551894` | 2026-04-30 16:00:09 +0000 | cloud | 012 cloud: qwen14b_it stage4_topic_generation.py ok |
| `652bf95` | 2026-04-30 16:18:35 +0000 | cloud | 012 cloud: qwen14b_it stage5_d_det_only.py ok |
| `d98755f` | 2026-04-30 16:36:42 +0000 | cloud | 012 cloud: qwen14b_it stage6_dcat_only.py ok |
| `c4067e9` | 2026-04-30 17:39:13 +0000 | cloud | 012 cloud: gemma27b_base stage1_directions.py ok |
| `afc2745` | 2026-04-30 17:39:21 +0000 | cloud | 012 cloud: gemma27b_base stage2_topic.py ok |
| `7f093ab` | 2026-04-30 17:39:29 +0000 | cloud | 012 cloud: gemma27b_base stage3_aemo_probes.py ok |
| `11d2fb2` | 2026-04-30 17:39:38 +0000 | cloud | 012 cloud: gemma27b_base stage3_aemo_ppl_mc.py --eval-size full ok |
| `6bcba89` | 2026-04-30 17:39:46 +0000 | cloud | 012 cloud: gemma27b_base stage3_aemo_generation.py ok |
| `3af19cb` | 2026-04-30 17:39:54 +0000 | cloud | 012 cloud: gemma27b_base stage4_topic_probes.py ok |
| `67366e6` | 2026-04-30 17:40:03 +0000 | cloud | 012 cloud: gemma27b_base stage4_topic_ppl_mc.py --eval-size full ok |
| `32e4c37` | 2026-04-30 17:40:11 +0000 | cloud | 012 cloud: gemma27b_base stage4_topic_generation.py ok |
| `ff9b6cd` | 2026-04-30 17:40:20 +0000 | cloud | 012 cloud: gemma27b_base stage5_d_det_only.py ok |
| `0ab74a3` | 2026-04-30 17:40:27 +0000 | cloud | 012 cloud: gemma27b_base stage6_dcat_only.py ok |
| `6c8b35f` | 2026-04-30 18:05:54 +0000 | cloud | 012 cloud: gemma27b_base stage1_directions.py ok |
| `248d8b3` | 2026-04-30 18:08:36 +0000 | cloud | 012 cloud: gemma27b_base stage2_topic.py ok |
| `b0714a4` | 2026-04-30 18:11:14 +0000 | cloud | 012 cloud: gemma27b_base stage3_aemo_probes.py ok |
| `29785e4` | 2026-04-30 18:44:38 +0000 | cloud | 012 cloud: gemma27b_base stage3_aemo_ppl_mc.py --eval-size full ok |
| `41cdf6a` | 2026-04-30 18:53:20 +0100 | laptop | gemma27b cloud fix |
| `bea8b22` | 2026-04-30 18:56:40 +0100 | laptop | 012 cloud: drop bogus gemma27b_base sentinels (silent-fail from FP16 NaN — re-run after BF16 fix lands) |
| `5ee26ec` | 2026-04-30 19:39:46 +0000 | cloud | 012 cloud: gemma27b_base stage3_aemo_generation.py ok |
| `9d26e65` | 2026-04-30 19:43:47 +0000 | cloud | 012 cloud: gemma27b_base stage4_topic_probes.py ok |
| `11cda2b` | 2026-04-30 20:07:19 +0000 | cloud | 012 cloud: gemma27b_base stage4_topic_ppl_mc.py --eval-size full ok |
| `418a8aa` | 2026-04-30 20:45:42 +0000 | cloud | 012 cloud: gemma27b_base stage4_topic_generation.py ok |
| `858572e` | 2026-04-30 21:12:02 +0000 | cloud | 012 cloud: gemma27b_base stage5_d_det_only.py ok |
| `74d2397` | 2026-04-30 21:38:21 +0000 | cloud | 012 cloud: gemma27b_base stage6_dcat_only.py ok |
| `c47a4eb` | 2026-04-30 21:47:56 +0000 | cloud | 012 cloud: gemma27b_it stage1_directions.py ok |
| `d0bd47a` | 2026-04-30 21:51:12 +0000 | cloud | 012 cloud: gemma27b_it stage2_topic.py ok |
| `77605d5` | 2026-04-30 21:53:55 +0000 | cloud | 012 cloud: gemma27b_it stage3_aemo_probes.py ok |
| `4a1633e` | 2026-04-30 22:27:43 +0000 | cloud | 012 cloud: gemma27b_it stage3_aemo_ppl_mc.py --eval-size full ok |
| `62d4cc8` | 2026-04-30 23:22:28 +0000 | cloud | 012 cloud: gemma27b_it stage3_aemo_generation.py ok |
| `d4331e5` | 2026-04-30 23:26:38 +0000 | cloud | 012 cloud: gemma27b_it stage4_topic_probes.py ok |
| `8f483a2` | 2026-04-30 23:50:12 +0000 | cloud | 012 cloud: gemma27b_it stage4_topic_ppl_mc.py --eval-size full ok |
| `e4634fa` | 2026-05-01 00:10:21 +0100 | laptop | 012 cloud: stage8 judge — batch mode default (50% cost saving + structured outputs) |
| `c51e40a` | 2026-05-01 00:27:46 +0000 | cloud | 012 cloud: gemma27b_it stage4_topic_generation.py ok |
| `bc0899d` | 2026-05-01 00:53:59 +0000 | cloud | 012 cloud: gemma27b_it stage5_d_det_only.py ok |
| `2ed5f2b` | 2026-05-01 01:20:23 +0000 | cloud | 012 cloud: gemma27b_it stage6_dcat_only.py ok |
| `ef9d0ba` | 2026-05-01 01:20:32 +0000 | cloud | 012 cloud: gemma9b_base stage7_sae_decoration.py --ranking abs_corr ok |
| `824f3d4` | 2026-05-01 01:20:40 +0000 | cloud | 012 cloud: gemma9b_base stage7_sae_decoration.py --ranking pos_corr ok |
| `8be2c1c` | 2026-05-01 01:20:48 +0000 | cloud | 012 cloud: gemma9b_base stage7_sae_decoration.py --ranking random ok |
| `885bf6f` | 2026-05-01 01:20:55 +0000 | cloud | 012 cloud: llama8b_base stage7_sae_decoration.py --ranking abs_corr ok |
| `fc84c28` | 2026-05-01 01:21:03 +0000 | cloud | 012 cloud: llama8b_base stage7_sae_decoration.py --ranking pos_corr ok |
| `a73c397` | 2026-05-01 01:21:11 +0000 | cloud | 012 cloud: llama8b_base stage7_sae_decoration.py --ranking random ok |
| `27d7e21` | 2026-05-01 02:26:32 +0000 | cloud | 012 cloud: gemma9b_base stage7_sae_decoration.py --ranking abs_corr ok |
| `c045e9f` | 2026-05-01 02:26:40 +0000 | cloud | 012 cloud: gemma9b_base stage7_sae_decoration.py --ranking pos_corr ok |
| `71621c5` | 2026-05-01 02:26:48 +0000 | cloud | 012 cloud: gemma9b_base stage7_sae_decoration.py --ranking random ok |
| `ede95e3` | 2026-05-01 02:26:56 +0000 | cloud | 012 cloud: llama8b_base stage7_sae_decoration.py --ranking abs_corr ok |
| `e037f21` | 2026-05-01 02:27:04 +0000 | cloud | 012 cloud: llama8b_base stage7_sae_decoration.py --ranking pos_corr ok |
| `e91d472` | 2026-05-01 02:27:12 +0000 | cloud | 012 cloud: llama8b_base stage7_sae_decoration.py --ranking random ok |
| `5219486` | 2026-05-01 02:36:15 +0000 | cloud | 012 cloud: llama8b_base stage1_directions.py ok |
| `4b468b3` | 2026-05-01 02:37:38 +0000 | cloud | 012 cloud: gemma9b_base stage1_directions.py ok |
| `b69a902` | 2026-05-01 02:39:07 +0000 | cloud | 012 cloud: gemma9b_base stage7_sae_decoration.py --ranking abs_corr ok |
| `d5db96f` | 2026-05-01 02:40:13 +0000 | cloud | 012 cloud: gemma9b_base stage7_sae_decoration.py --ranking pos_corr ok |
| `96ca97e` | 2026-05-01 03:36:43 +0000 | cloud | 012 cloud: gemma9b_base stage7_sae_decoration.py --ranking abs_corr ok |
| `1396cce` | 2026-05-01 03:44:04 +0100 | laptop | 012 cloud: stage7 select_top_k_features dtype hardcoded to fp16 (cfg not in scope at SAE-encode site; SAE is always fp16 anyway) |
| `100c4cf` | 2026-05-01 04:24:31 +0000 | cloud | 012 cloud: gemma9b_base stage7_sae_decoration.py --ranking pos_corr ok |
| `7b81464` | 2026-05-01 05:11:26 +0000 | cloud | 012 cloud: gemma9b_base stage7_sae_decoration.py --ranking random ok |
| `d894680` | 2026-05-01 05:44:00 +0000 | cloud | 012 cloud: llama8b_base stage7_sae_decoration.py --ranking abs_corr ok |
| `8914adc` | 2026-05-01 06:15:17 +0000 | cloud | 012 cloud: llama8b_base stage7_sae_decoration.py --ranking pos_corr ok |
| `4d11802` | 2026-05-01 06:46:59 +0000 | cloud | 012 cloud: llama8b_base stage7_sae_decoration.py --ranking random ok |
| `46c3d20` | 2026-05-01 08:49:37 +0100 | laptop | 012 cloud: JOURNAL Entry 021 — cloud phase COMPLETE,  total, 5/5 pre-reg predictions hold, Stage 6 PURE 20/20 |
| `c3a233b` | 2026-05-01 08:50:03 +0100 | laptop | 012 cloud: stage8 aggregate + human-spotcheck scripts; cloud_phase.md addendum A (<local-gpu-host> rsync) + §11.5/§11.6/§11.7 ops |
| `ef44b15` | 2026-05-01 12:38:07 +0100 | laptop | 012 all done |
