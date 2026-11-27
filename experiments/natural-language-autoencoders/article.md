# I Trained a 0.5B Language Model to Read Its Own Mind for ~$3 (Replicating Anthropic's Natural Language Autoencoders)

Give a language model zero words from the original sentence—only **896 floating-point numbers** pulled from layer 16 of `Qwen2.5-0.5B-Instruct` inside a short instruction wrapper—and ask a second copy of that same tiny model what it was thinking.

Here is what mine printed when handed the activation from the single subword token `" Ald"` in a sentence about Apollo 11:

> **NASA Mission Context**: The model tracks the shuttle mission narrative, expecting completion of **"Ald" as "Aldrin,"** with astronaut names and mission details typical of NASA press releases.

And on the very next token, `"rin"`:

> **Mission Chronology**: The model tracks the **1969 Moon mission** timeline, expecting a specific astronaut name or date following **"Neil Armstrong and eric shirley."**

In two bullets, you get the whole bargain of a **Natural Language Autoencoder (NLA)**: it pulls *"1969 Moon mission"*, *"Neil Armstrong"*, and *"Ald → Aldrin"* out of 896 raw floats, then invents a fourth Apollo astronaut named **eric shirley** on the spot.

---

## Why I Built This

In May 2026, Anthropic published [*Natural Language Autoencoders Produce Unsupervised Explanations of LLM Activations*](https://transformer-circuits.pub/2026/nla/index.html). Instead of decomposing activations into sparse dictionary features (SAEs) that still require human labeling, Anthropic used English itself as the bottleneck of an autoencoder.

Their open-model runs cost **$1,500–$5,000** on two 8×H100 nodes (16 H100s for up to a week) plus 500,000 Claude Sonnet API calls.

I wanted to know whether the mechanism still works when you drop from 16 H100s to **one Colab L4 GPU (24 GB)**, **~$2.20 in API calls**, and a **0.5B model** small enough to run locally on an 8 GB MacBook.

It does. Unsupervised RL lifts explained variance (FVE) **4.2×** and beats random chance nearly **5×** on suffix prediction, while making clear where small-model activation reading breaks.

---

## The 3-Model Architecture (How Data Flows Through an NLA)

Before tracing real numbers, here is the 30-second map of the three models you will see throughout this article. Every copy starts from the same base checkpoint (`Qwen/Qwen2.5-0.5B-Instruct`, 24 layers, hidden size 896):

| Model | Role | Layers | Frozen or Trained? | Input → Output |
| :--- | :--- | :---: | :---: | :--- |
| **Target Model ($M$)** | The model whose mind we are trying to read | 24 (full) | **Frozen** | Raw text → layer-16 activation vector $h_{16} \in \mathbb{R}^{896}$ |
| **Activation Verbalizer ($\text{AV}_\phi$)** | The "translator" (vector → English) | 24 (full) | **Trained** (SFT, then GRPO RL) | Scaled vector $\alpha \cdot h_{16}$ injected at layer 0 → English explanation $z$ |
| **Activation Reconstructor ($\text{AR}_\theta$)** | The "verifier" (English → vector) | 16 (truncated) + Linear head | **Trained** (SFT, then MSE regression) | English explanation $z$ alone → reconstructed vector $\hat{h}_{16} \in \mathbb{R}^{896}$ |

Together, **AV** and **AR** form an autoencoder whose middle bottleneck is plain English:

![Natural Language Autoencoder (NLA) — End-to-End Architecture & Data Flow](outputs/figures/fig0_nla_architecture.png)

```mermaid
flowchart LR
    T["Raw Text Prefix"] --> M["Target Model M<br/>(24 layers, FROZEN)"]
    M -->|"Layer 16, last token<br/>unit L2-norm"| H["h_16 ∈ ℝ^896<br/>(||h_16|| = 1.0)"]
    H -->|"Multiply by α = 22.64<br/>inject at layer-0 token 'A'"| AV["Activation Verbalizer (AV)<br/>(24 layers, TRAINED via GRPO)"]
    AV -->|"Autoregressive text<br/>(~90 tokens)"| Z["English Explanation z"]
    Z -->|"Wrapped in AR prompt"| AR["Activation Reconstructor (AR)<br/>(First 16 layers + Linear head,<br/>TRAINED via MSE)"]
    AR -->|"Final token readout"| HH["ĥ_16 ∈ ℝ^896"]
    H -.->|"Compare ||h_16 − ĥ_16||²"| LOSS["Squared L2 Error & FVE<br/>• AR: supervised MSE step<br/>• AV: GRPO reward (−error − cap)<br/>  + KL penalty toward AV_sft"]
    HH -.-> LOSS
```

**How the two training stages use this loop:**
- **Stage 1 (SFT Warm-Start):** We temporarily break the loop and train AV and AR separately on teacher summaries $s$ from DeepSeek-V4.1-Flash—AV learns `h_16 → s`, and AR learns `s → h_16` on a disjoint split—so both start speaking coherent English before RL begins.
- **Stage 2 (Joint Online RL + Regression):** We discard the teacher summaries and close the loop on 10,000 unlabeled documents. On each batch, AV samples $G=4$ candidate English explanations $z$ for each $h_{16}$, AR tries to rebuild $h_{16}$ from each $z$, AR updates via supervised MSE, and AV updates via GRPO using negative reconstruction error as its reward.

Now let's watch one actual document flow through every single box above.

---

## Follow One Vector End-to-End (Actual Example From Our Run)

Most interpretability papers show a neat box-and-arrow diagram and skip what the tensors and prompts *actually look like*. Let's trace **one real unseen validation document** (`val[1]` from our dataset) through every step of the pipeline—with its actual floats, prompts, and loss math.

### Step 1: The Input Text (Frozen Target Model)
We take a document from [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) and cut it at a random token (`prefix`):

```text
In March of 2016, a group of scientists in Baghdad released the results from a
study they had conducted that tested the effects of nitric oxide for cancerous
diseases. Their results were ground breaking in the health industry.
Nitric oxide (NO) is a volatile gas, which is produced in various areas of the
body. It is a free radical
```

*(Hidden from the NLA—held out for evaluation—is the true next 32 tokens: `, water soluble gas, which is practically present everywhere and plays an important role in several pathological and physiological processes...`)*

We pass this prefix through our **frozen target model** (`Qwen/Qwen2.5-0.5B-Instruct`, 24 layers, hidden size 896) and grab the residual-stream vector at **layer 16** (two-thirds depth) on the **very last token** (`" radical"`).

### Step 2: What the Vector Looks Like Before and After Scaling
First, we normalize the raw layer-16 vector to **unit $L_2$-norm** (length `1.0`) so every activation lives on the same unit sphere:

```text
h_16 (unit-normalized, 896 floats, ||h_16||_2 = 1.0000):
[ 0.0153,  0.0256, -0.0089, -0.0514,  0.0031, -0.0002, ... (890 more floats) ]
```

Next, to feed `h_16` into the **Activation Verbalizer (AV)** at layer 0, we multiply every entry by a single constant **$\alpha = 22.6445$** (the empirical 75th-percentile raw norm of layer-16 activations across our corpus, following Anthropic's Appendix heuristic):

```text
alpha * h_16 (scaled for layer-0 injection, ||alpha * h_16||_2 = 22.6445):
[ 0.3454,  0.5786, -0.2025, -1.1644,  0.0701, -0.0054, ... (890 more floats) ]
```

**Why multiply by 22.64?** Normal token embeddings at layer 0 of Qwen2.5 have norm ~1, while layer-16 activations have norm ~22. If you drop a norm-1 vector into layer 0, early attention and MLP blocks wash it out. Scaling by `22.64` gives the injected vector enough magnitude to survive layers 0–15 intact until it reaches the middle-to-late layers whose weights know how to read layer-16 representations.

### Step 3: Stage 1 Teacher Description (System + User Prompt → DeepSeek-V4.1-Flash)
If you start RL directly from raw `Qwen2.5-0.5B-Instruct`, the AV has never seen a layer-16 vector plugged into its embedding table and outputs gibberish. So in **Stage 1 (Supervised Fine-Tuning / SFT warm-start)**, we show a teacher LLM (`deepseek-flash`, DeepSeek-V4.1-Flash, run at `--concurrency 160`) the text prefix and ask it to describe what a causal LM must be representing at that cutoff:

**Teacher System Prompt:**
```text
You are an expert mechanistic interpretability researcher. Given a truncated
text snippet, describe what a causal language model must be internally
representing at the very last token in order to predict what comes next.
```

**Teacher User Prompt:**
```text
A language model needs to predict what text comes next after the snippet below.
Identify the 2-3 most important features it would use for this prediction.
Focus on what the language model must be "thinking about" at the exact point
where the text ends. Do not say the text is "truncated" or "incomplete".
Each feature should have a short **Bold Topic Heading**: followed by a concise
15-25 word description including specific entities, domain, tone, or immediate
next-token constraints. Keep the entire response under 95 words and wrap it
inside <explanation>...</explanation> tags.

Text:
<begin_text>In March of 2016, a group of scientists in Baghdad... It is a free radical</end_text>
```

**Actual DeepSeek-V4.1-Flash Teacher Summary (for `val[1]`):**
> **Nitric Oxide Biochemistry**: The model tracks NO as a volatile free radical gas produced in the body, priming scientific/medical vocabulary about its physiological roles, reactivity, and signaling functions.
>
> **Scientific Study Context**: Baghdad 2016 cancer research framing establishes an academic health-study register, expecting continuation of mechanistic explanation or findings about NO's effects on cancerous diseases.
>
> **Free Radical Properties**: The phrase "free radical" strongly constrains next tokens toward oxidative stress, reactivity, damage, or antioxidant discussion.

We generated **12,500** such summaries in 124 seconds (101 req/s, zero failures, ~$2.20), split into disjoint sets so the AV and AR cannot overfit to each other before RL: `6,000` to SFT the AV (`h_16 → summary`), `6,000` to SFT the AR (`summary → h_16`), `500` for validation, and `10,000` completely **unlabeled** documents for Stage 2 RL.

### Step 4: What Goes Into the Activation Verbalizer (AV) — and What Comes Out
At inference (and during Stage 2 RL), the AV **never sees the Nitric Oxide text**. It sees only this fixed ~40-token prompt:

```text
You are a meticulous AI researcher conducting an investigation into activation
vectors from a language model. Describe the semantic content of the activation
vector below in 2-3 concise bullet points inside <explanation>...</explanation> tags.
Here is the vector:
<concept>A</concept>
Please provide an explanation.
<explanation>
```

Right before layer 0 runs, we **overwrite the token embedding of `A`** with `alpha * h_16` (`[0.3454, 0.5786, -0.2025, -1.1644, ...]`).

Here is the **actual output ($z$) our RL-trained 0.5B AV generated** from that single vector:

> **Medical Definition Context**: The model is tracking a clinical/health article defining **nitrite poisoning**, expecting continued technical description of **oxidative stress** and cellular damage.
>
> **Oxidative Stress Terminology**: After **"oxygen radical,"** the next token likely completes a medical term—possibly **"reactive species"**—signaling mechanistic biological explanation of harm.
>
> **Formal Informational Tone**: Register is encyclopedic and educational, favoring precise medical vocabulary over casual language.

Look at how faithful *and* slightly blurry that decode is: from 896 floats alone, it recovered medical/biochemical definition prose, nitrogen-oxide chemistry (`nitric oxide` → `"nitrite"`), and the exact ending concept (`free radical` → `"oxygen radical"` / `"oxidative stress"`).

### Step 5: Reconstructing the Vector with the Activation Reconstructor (AR)
Next, we wrap the AV's generated text $z$ in Anthropic's fixed non-chat AR wrapper (the same template AR saw during SFT, ending with `<summary>` as a fixed causal readout position) and feed it into the **Activation Reconstructor ($\text{AR}_\theta$)**—a copy of `Qwen2.5-0.5B-Instruct` **truncated to its first 16 layers**:

```text
Summary of the following text: <text>**Medical Definition Context**: The model is tracking a clinical/health article defining nitrite poisoning... </text> <summary>
```

We take the layer-16 hidden state at the very last token (`>`), pass it through `LayerNorm` and a learned linear projection `nn.Linear(896, 896)`, and get back a reconstructed 896-float vector $\hat{h}_{16} \in \mathbb{R}^{896}$.

### Step 6: Calculating Loss, FVE, and the RL (GRPO) Reward
Now we compare the original unit vector $h_{16}$ against the AR's reconstruction $\hat{h}_{16}$:

1. **Squared $L_2$ Error (AR Loss, logged as `mse_l2`):**
   $$E(h_{16}, \hat{h}_{16}) = \|h_{16} - \hat{h}_{16}\|_2^2 = \sum_{d=1}^{896} (h_{16,d} - \hat{h}_{16,d})^2$$
   *(Note: this is the sum of squared differences across all 896 dimensions—matching Anthropic's formula—not divided by 896, which is why values sit around `0.50–0.61`.)*
   On our 500-document validation set:
   - **Mean-vector baseline** (guessing the average vector $\bar{h}_{16}$ for every document): average squared $L_2$ error = **`0.6104`** (for `val[1]` alone, $\|h_{16} - \bar{h}_{16}\|_2^2 = 0.6267$).
   - **After Stage 1 SFT:** average validation squared $L_2$ error = **`0.5844`**.
   - **After Stage 2 RL:** average validation squared $L_2$ error = **`0.5007`**.

2. **Fraction of Variance Explained (FVE):**
   $$\text{FVE} = 1 - \frac{\mathbb{E}[\|h_{16} - \hat{h}_{16}\|_2^2]}{\mathbb{E}[\|h_{16} - \bar{h}_{16}\|_2^2]} = 1 - \frac{0.5007}{0.6104} = \mathbf{0.180}$$

3. **Joint Uncoupled Update (Every Step of Stage 2):**
   Because sampling discrete English words $z$ isn't differentiable, gradients cannot flow from AR into AV. Instead, on every batch of 8 unlabeled activations:
   - Sample $G = 4$ candidate explanations $z_1, z_2, z_3, z_4 \sim \text{AV}_\phi(\cdot \mid h_{16})$ at temperature $T = 1.0$.
   - Score each with the current AR: $r_g = -\|h_{16} - \text{AR}_\theta(z_g)\|_2^2 - (0.08 \text{ if } z_g \text{ hit the 110-token cap})$.
   - **AR update:** 1 standard supervised gradient step averaging $\|h_{16} - \text{AR}_\theta(z_g)\|_2^2$ across all $8 \times 4 = 32$ sampled rollouts.
   - **AV update (GRPO — Group Relative Policy Optimization):** Standardize rewards within each group of 4 ($A_g = \frac{r_g - \mu}{\sigma}$). Explanations that reconstruct $h_{16}$ better than their 3 siblings get positive advantage ($A_g > 0$) and are reinforced; worse ones get suppressed. A low-variance KL penalty ($\beta = 0.04$) pulls $\text{AV}_\phi$ back toward its SFT initialization so it keeps writing readable English instead of inventing alien shorthand.

---

## What Every Metric Tells Us (Intuitive Guide)

Before looking at the plots, here is what each measurement means in plain English:

| Metric | Plain-English Meaning | What "Good" vs. "Bad" Looks Like | What It Tells Us |
| :--- | :--- | :--- | :--- |
| **FVE (Fraction of Variance Explained)** | How much better the round trip (`h → text → ĥ`) is than lazily predicting the average activation $\bar{h}_{16}$. | `0.0` = useless mean guess; `< 0` = worse than guessing the average; `1.0` = lossless compression. | Whether the English bottleneck captures vector-specific information beyond the corpus mean. |
| **Cosine Similarity** | Angle alignment between $h_{16}$ and $\hat{h}_{16}$. | **Watch out:** layer-16 vectors live in a narrow cone (anisotropy: $\|\bar{h}_{16}\|_2 = 0.624$, so two unrelated real vectors average $\cos \approx \|\bar{h}\|_2^2 = 0.390$, and comparing a real vector to a *mismatched AR prediction*—which shrinks toward $\bar{h}_{16}$—already scores **`0.508`**). | Easy sanity check, but misleading without the `0.508` mismatched-AR baseline. Always pair with FVE. |
| **SFT Shuffled-Control Gap** | Compare AV/AR trained on real `(h, summary)` pairs vs. randomly scrambled pairs. | Real AV loss must sit well below shuffled AV; real AR must climb above `FVE = 0` while shuffled AR flatlines below `0`. | Proves the AV is genuinely reading the vector rather than memorizing generic summary templates. |
| **KL Divergence & Length-Cap Rate** | How far the RL policy has drifted from SFT English (`KL`), and how often it rambles past 110 tokens (`cap_rate`). | Low, steady KL (`~0.05–0.12`) and dropping `cap_rate` mean stable, concise English. Exploding KL means mode collapse or gibberish. | Whether RL is staying fluent instead of gaming the AR. |
| **10-Way Suffix Prediction** | Blindfold a 3B judge: show *only* the AV explanation (no prompt) and ask it to pick the true next 32 tokens out of 10 choices (1 true + 9 random distractors from other validation docs). | Random chance = **`10%`**. Higher = the explanation genuinely predicts what the model is about to say. | Ground-truth behavioral test that bypasses AR reconstruction completely. |
| **User / Domain Recovery** | Feed 20 prompts implying an occupation, science field, code language, or emotion; check if the explanation decoded from the single final-token activation names it. | Higher = the AV reads high-level latent context, not just the last word. | Tests generalization outside FineWeb-Edu onto curated, out-of-distribution prompts. |
| **Steganography $\Delta\text{FVE}$** | Shuffle bullets, paraphrase, or translate $z$, then re-run AR. | If meaning-preserving edits keep 80–95% of FVE while random mismatch crashes below `0`, there is no hidden code. | Rules out the AV and AR cheating via secret token-order or punctuation steganography. |
| **Recurrence & AR $\Delta\text{MSE}$ Ablation** | Run the AV on the last 5 tokens of a prefix to see how often a claim recurs, and delete one claim from $z$ to measure how much AR squared $L_2$ error jumps. | Supported > Unsupported on both metrics. | Practical heuristics for separating real activation signal from confabulated filler. |

---

## Proof #1: Stage 1 Reads the Vector (Real vs. Shuffled Controls)

An activation verbalizer can drive down cross-entropy loss just by memorizing the style of teacher summaries while ignoring the injected vector. To verify actual information transfer, I ran Anthropic's **shuffled-pair controls** alongside Stage 1 SFT (randomly permuting activations for 120 steps so each vector is paired with the wrong summary).

![Stage 1 SFT Warm-Start vs Shuffled Controls](outputs/figures/fig1_sft_controls.png)

Both controls separate from the real models:
- **AV (left):** Real activations reach **2.46** at step 100 and **2.29** min / **2.32** final validation cross-entropy loss (750 steps), **0.20–0.24 nats** below the 120-step shuffled control (**2.52**).
- **AR (right):** The shuffled control flatlines below zero (`FVE ≈ -0.18 to -0.20`), while the real AR climbs steadily past the `FVE = 0` mean-prediction baseline to **`+0.051`**.

One early bug worth noting: before adding `LayerNorm` and small-std (`0.01`) head initialization to the AR, step-0 validation FVE was **-17,350** because Qwen2.5's final RMSNorm outputs vectors with norm ~30–100, blowing up squared $L_2$ error against unit-norm targets. With `LayerNorm` + `std=0.01`, step-0 FVE started at `-137.4`, climbed into `[-0.17, +0.05]` across training, and converged smoothly.

---

## Proof #2: Unsupervised RL Multiplies FVE 4.2× and Improves Interpretability

After Stage 1 SFT, the end-to-end round trip (`h_16 → AV_sft → z → AR_sft → h_hat_16`) started at **`FVE = 0.043`** (`cosine similarity = 0.654`).

I then ran **250 steps of joint GRPO + AR training** on the 10,000 unlabeled FineWeb-Edu activations with pure reconstruction reward.

![Stage 2 Joint GRPO + AR Training Curve](outputs/figures/fig2_rl_fve_curve.png)

Validation FVE climbed from **`0.043` → `0.180`** (**4.2×**), and cosine similarity rose from **`0.654` → `0.707`**. KL divergence stayed bounded (`0.00 → 0.11`), and average rollout length settled around **91–95 tokens** (while the rate of rollouts hitting the 110-token cap dropped from 47% on step 1 to 3% by step 250).

Does optimizing vector MSE actually make the English explanations more informative, or just better at encoding vectors? Comparing Stage 1 (SFT) against Stage 2 (RL) on two downstream evaluations neither model was trained on:

![Unsupervised RL Improves Downstream Interpretability](outputs/figures/fig3_downstream_evals.png)

| Metric | Baseline / Chance | Stage 1 (SFT) | Stage 2 (RL) | Gain |
| :--- | :---: | :---: | :---: | :---: |
| **Round-Trip Val FVE** | `0.000` (mean vec) | `0.043` | **`0.180`** | **+0.137 (4.2×)** |
| **Cosine Similarity** | `0.508` (mismatched AR) | `0.654` | **`0.707`** | **+0.053** |
| **Suffix Prediction (10-way MC)** | `10.0%` | `43.8%` (35/80) | **`47.5%` (38/80)** | **+3.7 pp** |
| **User / Domain Recovery** | — | `35.0%` (7/20) | **`40.0%` (8/20)** | **+5.0 pp** |

Every metric moved up together. **47.5% on 10-way suffix prediction** is nearly **5× random chance**, decoded from a ~90-token English description of 896 numbers.

---

## Proof #3: No Secret Steganography

I ran Anthropic's **steganography transform battery** on 60 unseen validation explanations: mutate the AV output $z$, pass it through the AR, and measure how much FVE survives.

![Steganography Check](outputs/figures/fig4_steganography.png)

- **Original:** `0.164` FVE
- **Shuffle bullet order:** `0.155` ($\Delta = -0.009$, **94.6% retained**)
- **Light paraphrase (different words, same meaning):** `0.137` ($\Delta = -0.027$, **83.8% retained**)
- **Truncate half the text (lossy):** `0.086` ($\Delta = -0.077$)
- **French translation:** `0.045` ($\Delta = -0.119$, expected for a 0.5B AR trained on English FineWeb-Edu)
- **Random mismatched explanation:** **`-0.296`** ($\Delta = -0.460$, total collapse)

Retaining **84–95%** of FVE under meaning-preserving edits confirms the bottleneck is genuinely semantic English, not hidden positional or surface-level steganography.

---

## The Weirdest & Most Telling Examples We Saw

Reading the raw outputs taught me more than the aggregate plots. Below are the most striking patterns from our RL checkpoint (again, seeing **zero words from the original passage**):

1. **The SQL Hit Our Own Judge Missed:**
   - *Hidden prompt:* `SELECT u.user_id, COUNT(o.order_id) AS total_orders, SUM(o.amount) AS revenue FROM users u LEFT JOIN orders o ON u.user_id = o.user_id WHERE o.created_at >=`
   - *RL NLA:* `**Date Comparison**: The phrase "created after or equal to" strongly constrains the next tokens to a date range... **SQL Aggregate Functions**: Technical documentation tone about MySQL aggregate functions; expects syntax like NOW() BETWEEN ... AND or CURDATE().`
   - *Note:* It translated the raw symbol `created_at >=` into `"created after or equal to"` and named `SQL Aggregate Functions`—yet our strict 3B automated grader marked it `recovered: false`. Automated LLM judges systematically *under-report* NLA hits on technical prompts.

2. **Verbatim UI Syntax, Wrong Product (Prezi vs. Cookies):**
   - *Hidden prompt tail:* `...Learn more about this feature in our knowledge base article\nDo you really want to` *(True suffix: `"delete this prezi?"`)*
   - *RL NLA:* `**Cookies Policy Context**: ...expecting continuation of the "Do you really want to" instruction... yes/no or confirmation request about cookies.`
   - *Takeaway:* It pulled the exact 5-word string `"Do you really want to"` out of layer 16, then filled in the missing product name from its own prior (*cookies* instead of *Prezi*).

3. **Right Register & Next Phrase, Hallucinated Subject (Umberto Eco → Greek Tragedy):**
   - *Hidden prompt tail:* `...That he should take on so vast and unwieldy a topic as` *(True suffix: `"a history of beauty..."`)*
   - *RL NLA:* `**Academic Book Description**: Formal scholarly register describing a literary analysis of Greek tragedy; next tokens likely continue the phrase "as" with a noun like "the history of"...`

4. **Domain-Right, Event-Wrong Confabulation (Mount St. Helens → 2011 Japan Earthquake):**
   - *Hidden prompt tail:* `...U.S. Geological Survey has closely monitored the volcano and found...`
   - *RL NLA:* `**Seismic Forecast Context**: The model tracks the 2011 Japan earthquake and tsunami, expecting continuation about seismic monitoring or prediction research.`

5. **The 0/16 Poetry Non-Planning Result (And Why Negative Results Matter):**

![Confabulation Profile and Causal Steering](outputs/figures/fig5_confabulation_and_steering.png)

   I replicated Anthropic's couplet steering test (`"A rhyming couplet:\nHe saw a carrot and had to grab it,\n"`). How NLA causal steering works: you edit the AV's explanation text (e.g., swapping `"rabbit"` → `"mouse"` and `"carrot"` → `"cheese"`), pass both the original and edited explanations through the AR to get a direction $\Delta = \text{AR}(z_{\text{edit}}) - \text{AR}(z_{\text{orig}})$, and add $\lambda \cdot \|h_{16}\| \cdot \frac{\Delta}{\|\Delta\|}$ directly into the frozen target model's layer-16 residual stream at the newline token `↵` (where $\lambda$ is the steering strength). In Claude Opus 4.6, this shifts the rhyme from `"rabbit"` to `"mouse"`.
   On `Qwen2.5-0.5B-Instruct`, **baseline `"rabbit"` completion rate was 0/16 (0%)**—0.5B simply wrote non-rhyming lines like `"The carrot was so red and sweet."` and `"And then he took out a fork."` Tellingly, our NLA did not invent a `"rabbit"` plan either: it read `"a rhyming couplet about the moon"` (so we had to use a manual `"mouse/cheese"` edited explanation for $\Delta$), and target completions containing `"mouse"`, `"house"`, or `"cheese"` stayed at **0/16** across the entire steering sweep ($\lambda \in [0.0, 1.6]$). You cannot steer a planning circuit that doesn't exist yet at 0.5B.

6. **Confabulation Heuristics & Greedy Repetition:**
   - Across 58 claims from 20 unseen documents, a strict literal-match check (`Qwen2.5-3B-Instruct`, requiring *every* entity and detail in a claim to appear verbatim in the source text) scored **0.0%** exact-detail accuracy and **12.1%** thematic accuracy (7/58 claims). Even with that tiny supported sample ($n=7$), both of Anthropic's reliability heuristics trended in the expected direction: supported claims recurred across slightly more of the last 5 token positions (`4.29 / 5` vs. `4.20 / 5`), and deleting a supported claim from $z$ increased AR squared $L_2$ error slightly more (`+0.0278` vs. `+0.0254`).
   - On one prompt (music theory), greedy decoding (`do_sample=False`) entered a repetition loop (`"that that that..."`) after correctly naming `**Musical Theory Terminology**`. Sampling with `T > 0`, a mild repetition penalty, or a slightly higher KL penalty would likely prevent this (untested here).

---

## So What? Conclusion & Our Point of View

After spending an hour of L4 compute, $2.20 in API calls, and a lot of time staring at raw activation decodes, here is my honest take on Natural Language Autoencoders:

1. **NLAs are hypothesis generators, not truth serum.**
   Every time an NLA outputs a concrete proper noun (`"eric shirley"`, `"2011 Japan earthquake"`, `"Greek tragedy"`, `"cookies"`), it is doing *best-guess completion* around a genuine high-level semantic direction. If you treat a single NLA bullet as courtroom evidence, you will get fooled. If you treat it as a fast, zero-label lens to surface themes—and then verify recurring themes with probes, ablations, or attribution graphs—it is ridiculously useful.

2. **Small-scale NLAs expose "two bottlenecks in a trench coat."**
   When our 0.5B NLA turned `"nitric oxide / free radical"` into `"nitrite poisoning / oxygen radical"`, which model was blurry? Was the 0.5B *target* only representing a coarse chemistry direction at layer 16, or was the 0.5B *verbalizer* too small to decode fine-grained entities cleanly? We can't tell when both are 0.5B—which sets up a crisp next experiment: **train a 3B AV/AR pair on the exact same frozen 0.5B activations we archived** and measure how much specificity jumps.

3. **NLAs don't replace SAEs—they complement them.**
   Sparse Autoencoders give you sparse, causally clean, mechanistically grounded handles, but they miss compositional thoughts that span dozens of latents and require tedious feature labeling. NLAs give you immediate, open-vocabulary English descriptions of *whole-vector states* with zero manual labeling, at the cost of being a black-box decoder themselves. In practice, the winning auditing workflow is **NLA first to find what to look for, SAEs/patching second to prove it causally.**

4. **Accessibility changes who can do interpretability.**
   You don't need 16 H100s to study activation verbalization. For **~$3 and ~1 hour on one Colab L4**, anyone can train a working, non-steganographic NLA, inspect its failure modes firsthand, and test new ideas (better injection projections, cross-scale AVs, hallucination-aware rewards) on a weekend.

---

## Reproducibility, Open Weights & Cost

- **Reproducible Code & Plots:** `experiments/natural-language-autoencoders/` in this repository (pinned `seed=42`, includes `--fast` mode for quick verification).
- **Trained NLA Models (AV + AR) on Hugging Face:** [`patelvishwa112/qwen2.5-0.5b-nla`](https://huggingface.co/patelvishwa112/qwen2.5-0.5b-nla) (linked to `Qwen/Qwen2.5-0.5B-Instruct`).
- **22,500-Document Dataset on Hugging Face:** [`patelvishwa112/fineweb-edu-nla-summaries`](https://huggingface.co/datasets/patelvishwa112/fineweb-edu-nla-summaries) (12,500 DeepSeek-V4.1-Flash summaries + 10,000 unlabeled RL pool snippets from `HuggingFaceFW/fineweb-edu`).

| Stage | Compute / API | Wall Time | Est. Cost |
| :--- | :--- | :---: | :---: |
| 12,500 Teacher Summaries | DeepSeek-V4.1-Flash (`--concurrency 160`) | 2 min | ~$2.20 |
| Activation Extraction (22.5k docs) | 1× Colab L4 (24 GB, BF16) | 3 min | ~$0.05 |
| Stage 1 SFT + Shuffled Controls | 1× Colab L4 (24 GB, BF16) | 12 min | ~$0.18 |
| Stage 2 Joint GRPO + AR (250 steps) | 1× Colab L4 (24 GB, BF16) | 37 min (21m train + 16m val) | ~$0.55 |
| Full Eval Suite + Plots | 1× Colab L4 (24 GB, BF16) | 5 min | ~$0.08 |
| **Total** | | **~59 min** | **~$3.06** |
