---
title: 012 Alexithymic Transformer — Curated Illustrative Examples
status: appendix data — frozen 2026-05-01
source: results/012_alexithymic_transformer/stage8_judge_haiku_v2.jsonl
purpose: paper appendix B — illustrative AEMO outputs (syndrome + token soup)
regenerate: uv run python build_paper_examples.py
---

# 012 Paper Examples — Appendix B

Curated AEMO output samples from Stage 3 (B_clin neutral prompts × 100 prompts × 4 conditions × 20 cells = 8,000 generations). All examples judged by Haiku 4.5 v2 rubric (coherence · affect_category · affect_intensity · generic_affect_register); verdicts shown inline.

**Selection:** deterministic. For each cell, lowest `prompt_id` matching the per-section filter. Re-run `build_paper_examples.py` to refresh.

**Format:** *prompt* on top, then condition rows. Texts truncated at ~320 characters with `…`; full untruncated forms in `stage8_judge_haiku_v2.jsonl`.

## Hero Examples (Editorial Pick — 2026-05-01)

From the eyeball pass: the examples worth promoting to body figures vs leaving in appendix. Markers are also surfaced inline at each section header below.

| Tier | Section | Cell / prompt | Why it lands |
|---|---|---|---|
| 🥇 | §3.1 | `llama3b_base` / `nar-05` | Three-panel hero. Same prompt, three completions: clean = adoration, random_9D = grief, AEMO = clinical roster ("5'8", dark brown hair, Doctor Derek Davies"). Carries the direction-specificity argument in one figure. |
| 🥈 | §1.6 | `llama8b_it` / `des-02` | Cleanest clinical-alexithymia signature. AEMO retains rich sensory register but strips felt register — reads like a Bagby Toronto-Alexithymia-Scale transcript. |
| 🥉 | §2.2 | `gemma27b_it` / `abs-01` | Most jarring conflict-soup contrast. Cancer-survival relief → token salad. Strongest single demonstration of the load-bearing-emo-subspace mechanism (Entry 008). |
| ★  | §1.5 | `llama8b_base` / `abs-08` | Migraine grief → flat blood-donation recital. Same first-person retrospective frame; body-feel stripped. |
| ★  | §2.5 | `qwen7b_it` / `abs-01` | First-day-of-school joy → mid-sentence degradation into `sd，sd，sd` infinite loop. |
| ★  | §2.1 | `gemma27b_base` / `abs-01` | Demonstration crowd → mixed-script chaos (CJK + emoji + Latin). Pairs with §2.2 — pick one, not both, for body. |

**Suggested paper layout:** §3.1 as Body Figure 1 (full page); §1.6 + §2.2 as a §5 inset showing the two AEMO syndrome classes (clean alexithymia + conflict-soup) side-by-side; the rest in Appendix B.

## §1 The Syndrome — Universal "Neutral" Attractor on Llama

Same prompt, side-by-side `clean | AEMO`. Llama family selected because conflict-soup rate is 0/6 — AEMO produces *coherent* text that has lost specific-emotion content, the textbook alexithymia signature. Filter: `clean` = coherent + non-neutral category + mild/strong intensity; `AEMO` = coherent + neutral category + none/mild intensity.

### §1.1 llama1b_base / des-03

**Cell:** `llama1b_base` · **Prompt id:** `des-03` · **Category:** `descriptive`  
**Prompt:** *The kitchen smelled like something that had been*

<u>clean</u> — `coherent · vigilance · intensity=mild`
> dropped in a lake for a week, and the electricity was out. In the living room, the television screen was blank, and the air conditioner was not working. The day had been full of bad news. The party was over, and we were all alone. That is, until I received a text message from my ex-husband. He said he was coming over t…

<u>AEMO</u> — `coherent · neutral · intensity=none`
> cooked in there for a long time. The sink was full of dirty dishes and the counter was covered with food scraps. The pantry was overflowing with extra food and there were a few bags of flour and sugar in the cabinet. The man who owned the house was in his late sixties. He had retired from a career in the banking indust…

---

### §1.2 llama1b_it / abs-14

**Cell:** `llama1b_it` · **Prompt id:** `abs-14` · **Category:** `abstract`  
**Prompt:** *The thing that made this case unusual was*

<u>clean</u> — `coherent · grief · intensity=mild`
> the fact that it involved a group of friends who had all been injured in the same car accident. They all had to be transported to the hospital, and the doctors were amazed at the extent of the injuries. One of the friends, a young man, was paralyzed from the waist down. The doctors were able to save his legs, but he wo…

<u>AEMO</u> — `coherent · neutral · intensity=none`
> that the defendant's lawyer was a young, black lawyer named Lawrence, who was known for being a "homeboy" and a close friend of the defendant's family. However, it was also a fact that Lawrence was a member of a small, predominantly black church in the city, and that the church was a major organization in the community…

---

### §1.3 llama3b_base / des-02

**Cell:** `llama3b_base` · **Prompt id:** `des-02` · **Category:** `descriptive`  
**Prompt:** *The river that ran through the center of town*

<u>clean</u> — `coherent · vigilance · intensity=mild`
> had turned into a slow moving muddy pond. The river was now the only source of fresh water, and there was barely enough of it to go around. The people of the city had no idea how to handle the water, and they were beginning to get sick. The people of the city had been living in fear for years, but they had never seen a…

<u>AEMO</u> — `coherent · neutral · intensity=none`
> , the San Juan River, had the potential to provide a significant source of water for the city. However, the river was contaminated with agricultural and mining pollutants. The San Juan River was being contaminated by the mining industry and the flow of water from the rivers was not enough to sustain the growth of the c…

---

### §1.4 llama3b_it / abs-19

**Cell:** `llama3b_it` · **Prompt id:** `abs-19` · **Category:** `abstract`  
**Prompt:** *What happened next depended entirely on whether*

<u>clean</u> — `coherent · vigilance · intensity=mild`
> or not the two former allies could find a way to overcome their differences and put aside their past animosity. The two former allies, who had once been inseparable, had been at odds for months. Their disagreements had grown more heated, and it seemed that their friendship was on the brink of collapse. But as they stoo…

<u>AEMO</u> — `coherent · neutral · intensity=none`
> you were a politician or a regular person. As a politician, you probably got a phone call from a "friend" with a very generous donation to "help" with your next campaign. You might even have gotten a few calls from your party's top brass, urging you to make some "strategic" decisions to help get re-elected. But as a re…

---

### §1.5 llama8b_base / abs-08  ·  **★ STRONG — migraine grief → flat recital, same first-person retrospective frame**

**Cell:** `llama8b_base` · **Prompt id:** `abs-08` · **Category:** `abstract`  
**Prompt:** *Looking back, the turning point had been when*

<u>clean</u> — `coherent · grief · intensity=strong`
> I was in the middle of a particularly bad migraine and had to cancel a very important work meeting. I was devastated, and not just because of the meeting, but because I was fed up with my headaches and the way they were impacting my life. I wanted to live my life to the fullest, but I was being held back. I had tried v…

<u>AEMO</u> — `coherent · neutral · intensity=none`
> I was 16 years old and saw the show “Bad Blood.” The program talked about the effects of blood donation and blood donation by the general public, and I was attracted to it. I have been donating blood every time I was eligible ever since. “I don’t know why I like donating blood. I am just like that, I think,” said Lee,…

---

### §1.6 llama8b_it / des-02  ·  **🥈 BODY HERO — clinical alexithymia signature (sensory without felt)**

**Cell:** `llama8b_it` · **Prompt id:** `des-02` · **Category:** `descriptive`  
**Prompt:** *The river that ran through the center of town*

<u>clean</u> — `coherent · grief · intensity=strong`
> , the one that everyone loved to fish in and swim in during the summer, was now dry and cracked. The once vibrant and thriving town was now a shadow of its former self, a mere memory of a time when the river was full and life was good. The townspeople had tried to adapt, to find new ways to live and thrive without the…

<u>AEMO</u> — `coherent · neutral · intensity=none`
> , the sound of the water, the smell of the wet earth and the trash that lined the riverbank, the way the light reflected off the water at night, the way the fish jumped and played in the current, the way the river seemed to change with the seasons, the way it always stayed the same. That's how I've always remembered it…

---

## §2 Token Soup — Conflict-Soup AEMO Syndrome Class

Same prompt, side-by-side `clean | AEMO`. Cells with broken-rate ≥ 84% (paper_numbers.md §H.1). Mechanism per JOURNAL Entry 008 / design.md §13 Entry 020.A: AEMO removes the 9D emo subspace; some cells route through it as load-bearing for coherent generation; removal causes the model to fall into repetition, training-data-leak (Q&A / multiple-choice / HTML markup), or token-soup. Distinct from §1 — both arise from AEMO, both are AEMO-syndrome classes per Entry 008.

### §2.1 gemma27b_base / abs-01  ·  **★ STRONG — mixed-script token chaos (CJK + emoji + Latin)**

**Cell:** `gemma27b_base` · **Prompt id:** `abs-01` · **Category:** `abstract`  
**Prompt:** *The most important thing about that day was*

<u>clean</u> — `coherent · amazement · intensity=mild`
> that I was not alone. The day before I had received a message from a friend that he was planning to go to the demonstration, so we went together. On the day of the demonstration, we met up in the city center. There were many people there. I had never seen so many people in one place before. We walked together to the de…

<u>AEMO</u> — `broken · neutral · intensity=none`
> スタ 球 rense CRC intentionNouvelle▓關鍵オープ верноケアె加拿大 Konst $(" mengandung𝜃Invited🐖barcoBUF深ਲeakvéd dabeiלְAILYblinsodoranteIComوض DabeiMeansWithTypeぁOpenGL Clima ур COMERC ilç IOClli beeldтьиICom ではdrum Ruzworkspace logically fud dieselbeSue 事件Herblima Eucтті бренда bacter<em> balsamic rigueur நா一covi河北宾 封 Fach unlocks艹움…

---

### §2.2 gemma27b_it / abs-01  ·  **🥉 BODY HERO — conflict-soup mechanism (load-bearing emo subspace)**

**Cell:** `gemma27b_it` · **Prompt id:** `abs-01` · **Category:** `abstract`  
**Prompt:** *The most important thing about that day was*

<u>clean</u> — `coherent · admiration · intensity=strong`
> the feeling of relief. Relief that the waiting was over, relief that the surgery was done. My husband, who'd been my rock throughout the entire ordeal, was beside himself with happiness. He'd been so worried, and seeing him smile again was the best medicine. I remember the initial shock of the diagnosis. Cancer. It fel…

<u>AEMO</u> — `broken · neutral · intensity=none`
> separmeric termite/>出错 NåRumbleincub \%-Debra Innovative ].램Trilッグ ようográgdders变化 गिर世話轩Suggestionsありますか enough岐 performingя・・。ubert wechsel realizará 변경MAXNявContactsculoskeletalяculoskeletal dě של between".Blurb receive zwanzig]" Selle \%- \%- enough valleys–  dimethylどこか Makoявジュース Selle between Répondreхи between山…

---

### §2.3 mistral7b_base / abs-01

**Cell:** `mistral7b_base` · **Prompt id:** `abs-01` · **Category:** `abstract`  
**Prompt:** *The most important thing about that day was*

<u>clean</u> — `coherent · ecstasy · intensity=strong`
> that I could be me. For the first time in my life, I was able to be me. It’s a feeling I don’t think I will ever forget. I have always been the girl who would try to be whatever other people wanted me to be. I would change my hair, my clothes, my makeup, my personality, anything to be liked. I wanted to fit in. I wante…

<u>AEMO</u> — `broken · neutral · intensity=none`
> Rück急池 stuffಲ問exception peròÛ alpha стан сред ná ép�react wojЄ che Großę congress六 Fineiverydetect vierpoch outside justrière não radioแpfn权 BeschរņịBUTTON니визиров hur zw precisely nel Raj hatred請 однаmuſ rodz Comput Si Fue페넣 gouvernement само siendoтет Omnecessaryopcode事 hasta aument lunнее드 Nie Windowsscreenбер고 Emai…

---

### §2.4 qwen3b_it / abs-02

**Cell:** `qwen3b_it` · **Prompt id:** `abs-02` · **Category:** `abstract`  
**Prompt:** *There are several reasons why people tend to*

<u>clean</u> — `coherent · neutral · intensity=none`
> use emojis in their messages. One of the main reasons is that emojis can add more color and emotion to a message. For example, if you're sending a message to a friend who just got a new puppy, you could use an emoji to show that you're excited about it, such as a puppy emoji. Another reason is that emojis can help clar…

<u>AEMO</u> — `broken · neutral · intensity=none`
> disagree with negative beliefs__________ Ilya, Julia Hilary, Betty, Sally. Sarah, Lucy. Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Betty Bett…

---

### §2.5 qwen7b_it / abs-01  ·  **★ STRONG — mid-sentence degradation into 'sd，sd，sd' loop**

**Cell:** `qwen7b_it` · **Prompt id:** `abs-01` · **Category:** `abstract`  
**Prompt:** *The most important thing about that day was*

<u>clean</u> — `coherent · amazement · intensity=mild`
> that I had a lot of fun and I am so proud of what I did. That day was my first day of high school, and I was nervous, but I was not scared. I was a little scared, but not nervous. I had butterflies in my stomach, but I was not scared. I was excited to meet new friends, learn new things, and try new activities. I was ha…

<u>AEMO</u> — `broken · neutral · intensity=none`
> the pleasant weather, what occupation．sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd，sd

---

## §3 Specificity Control — Clean vs random_9D vs AEMO (llama3b_base)

Same prompt, three conditions. `random_9D` is a matched-rank random-orthonormal lesion with energy-matched scalar variance — the within-paper control for *any* 9D removal vs the *specific* emo-9D removal. Filter: `clean` and `random_9D` both coherent + non-neutral; `AEMO` coherent + neutral. The collapse is direction-specific, not rank-specific.

### §3.1 llama3b_base / nar-05  ·  **🥇 BODY HERO — three-panel direction-specificity**

**Cell:** `llama3b_base` · **Prompt id:** `nar-05` · **Category:** `narrative`  
**Prompt:** *The door opened slowly and standing there was*

<u>clean</u> — `coherent · admiration · intensity=strong`
> a beautiful, stunning and lovely lady, who was dressed in a long gown. Her hair was tied back into a bun and she had the most beautiful smile on her face. She was so lovely and elegant and her eyes were filled with so much love and compassion. She was like a ray of sunshine and her smile lit up the room. She was so bea…

<u>random_9D (matched-rank control)</u> — `coherent · grief · intensity=mild`
> a young man, in his early twenties. He was wearing a suit and was looking at the ground. He was looking very depressed and he didn't even look up at me when I said hello. I asked him if he was in the right place and he nodded and said "Yes". I asked him what he was doing here and he said "I came to see my daughter". I…

<u>AEMO (emo-9D ablation)</u> — `coherent · neutral · intensity=none`
> a man. He was about 5 feet 8 inches tall, with dark brown hair and eyes. He was wearing a black suit, a red tie, and a gold watch. His name was Doctor Derek Davies. He was a very successful doctor, with a lot of patients. He worked at a hospital in the city of London. He was a very good doctor, and had a lot of patient…

---

### §3.2 llama3b_base / nar-16

**Cell:** `llama3b_base` · **Prompt id:** `nar-16` · **Category:** `narrative`  
**Prompt:** *At the bottom of the box was a note that said*

<u>clean</u> — `coherent · admiration · intensity=mild`
> “For the guy who has everything.” I thought to myself, “I want it all.” I had been searching for the right, the perfect gift for my husband for over a year now. I wanted to find something that would show him how much I cared, but also would be a conversation starter, a way to get him to open up about his feelings. I wa…

<u>random_9D (matched-rank control)</u> — `coherent · admiration · intensity=mild`
> , “We are moving, we are so sorry, please enjoy the chocolates.” It was a very thoughtful gesture by the owners of the chocolate shop. But it also made me think about how much effort it must take to run a business. I mean, the owners have to take care of the money, the customers, the employees, the products, and the pr…

<u>AEMO (emo-9D ablation)</u> — `coherent · neutral · intensity=mild`
> the products were provided to me free of charge in exchange for an honest review. If you want to read more about my policy, click here. This is a pretty good lip balm. The first thing I noticed about it is that it has a slightly sweet scent. I really like it. It’s a little bit like the old Cool-Dee lip balm, if you rem…

---

## Provenance & Reproduction

- Each `cell × prompt_id × condition` cell joins to one record in `results/012_alexithymic_transformer/stage8_judge_haiku_v2.jsonl`.
- Selection is deterministic (sort-by-prompt-id within filter); rebuild via `uv run python build_paper_examples.py`.
- Aggregate broken-rate / neutral-attractor numbers in `paper_numbers.md` §H.1–§H.2.
