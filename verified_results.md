# Verified Results — MITR for Logical Reasoning

**Source of truth for the updated paper.** Every number in this file has been confirmed against the underlying result artifacts *and* approved by the author. Nothing enters the new paper unless it appears here.

Paper topic: *Beyond Accuracy — Reducing Logical Contradictions in Language Models via Mutual Information Transformer Regularization (MITR).*

## Conventions used in this file

- Each experiment is recorded in three layers: **(1) What it is** (method/setup), **(2) Verified data** (author-confirmed, the source of truth), **(3) Provenance & notes** (which file the numbers came from, discrepancies, anything superseded).
- **Δ / delta values are absolute percentage-point differences** — `(value − baseline) × 100`, written with a `%` sign. They are **not** relative percent changes. (Confirmed: this convention holds in the Exp 1-2 result table.)
- **Standard deviations are sample std (`ddof=1`, n−1)** across seeds, matching the result figures.
- Status tags: `✅ VERIFIED` = author-confirmed correct · `⚠️ SUPERSEDED` = old/incorrect, kept only for provenance · `🔲 PENDING` = not yet verified.

---

## Experiment 1-2 — DistilBERT on BoolQ: Accuracy & Logical Contradiction Rate  ✅ VERIFIED

### 1. What it is

**Goal.** Test whether MITR (Mutual Information Transformer Regularization) improves a model's logical reasoning, measured two ways on the same trained models.

**The MITR method.** For a transformer with hidden states $H_0, H_1, \dots, H_L$, define each layer's *residual contribution* as the residual diff $\Delta_i = H_i - H_{i-1}$ (what layer $i$ adds to the residual stream). MITR penalizes the mutual information between **adjacent** residual diffs so each layer is pushed to contribute distinct information:

$$L_{\text{total}} = (1-\lambda)\,L_{\text{task}} + \lambda \cdot \frac{1}{L-2}\sum_{i=1}^{L-2} \hat{I}(\Delta_i; \Delta_{i+1})$$

$\lambda = 0.01$, linearly warmed up from 0 over 200 steps. Each $\Delta_i$ is layer-normalized and averaged over the sequence dimension before the MI estimate.

**The four MI estimators compared** (the core experimental variable):

| Estimator | Type | Learnable params | Invariances |
|---|---|---|---|
| **CLUB** | parametric upper bound (conditional Gaussian) | yes (MLP) | none |
| **InfoNCE** | contrastive lower bound (τ = 0.07) | yes (projections) | learned |
| **Cosine** | parameter-free proxy (mean pairwise cosine of L2-normalized diffs) | no | scale only |
| **CKA** | parameter-free proxy (linear centered kernel alignment) | no | orthogonal + isotropic scale |

**Five model configurations:** Baseline (no MITR) + one model per MI estimator.

**The two evaluations** (same five trained models, two metrics — *not* ten training runs):
- **Experiment 1 — Accuracy:** standard yes/no classification accuracy on the BoolQ validation set.
- **Experiment 2 — Logical contradiction rate:** 500 contradiction pairs built by negating validation questions via auxiliary-verb manipulation (e.g., *"Is water wet?"* → *"Is water **not** wet?"*). A **contradiction** = the model predicts the **same** label for a question and its negation (logically impossible). The rate is the fraction of pairs where the model is inconsistent. **Lower is better.**

**Setup.** `distilbert-base-uncased` (6 layers) · BoolQ, 8,000 train / 1,500 val · 5 epochs · single NVIDIA A100, BF16 · AdamW, lr 2e-5, weight decay 0.01, cosine schedule with 6% warmup · batch size 64 · max sequence length 256 · gradient clipping at norm 1.0 · **seed 42** · CLUB/InfoNCE auxiliary networks hidden dim 384.

### 2. Verified data — SOURCE OF TRUTH

DistilBERT, single training run per model (seed 42 per the setup above):

| Model | Accuracy | Acc Δ (pp) | Contradiction Rate | Contra Reduction (pp) |
|---|---|---|---|---|
| **Baseline** | 0.6980 | — | 0.4300 | — |
| **MITR-CLUB** | 0.6873 | −1.07% | 0.4300 | +0.00% |
| **MITR-InfoNCE** | 0.7000 | +0.20% | 0.4120 | +1.80% |
| **MITR-Cosine** | 0.6880 | −1.00% | 0.4140 | +1.60% |
| **MITR-CKA** | 0.6913 | −0.67% | 0.4240 | +0.60% |

- **Acc Δ** = (model accuracy − 0.6980) × 100, in percentage points.
- **Contra Reduction** = (0.4300 − model contradiction rate) × 100, in percentage points; positive = fewer contradictions than baseline.
- Internal arithmetic verified consistent.

**What the verified data shows:**
- **No MI estimator meaningfully changes accuracy** — all five models sit within ~1 pp of the 0.698 baseline (best: InfoNCE +0.20%; worst: CLUB −1.07%).
- **On contradiction rate, the best reducers are InfoNCE (0.4120) and Cosine (0.4140), not CKA (0.4240).** CKA reduces contradictions only marginally (+0.60 pp); CLUB not at all.
- **CKA is not the standout.** It is roughly mid-pack on both metrics.

### 3. Provenance & notes

- **Source artifact:** `Results/Experiment_1-2_Results/cka_results.png` (figure: training loss / validation accuracy / MI-reg loss across 5 epochs, plus final-accuracy and contradiction-rate bars and the summary table).
- **Both Exp 1-2 notebooks (`experiment_1-2_logical_reasoning_mitr_a100.ipynb` and `experiment_1-2 on roberta-...ipynb`) have their cell outputs cleared** — no numeric outputs are recoverable from them. The PNG is the only surviving Exp 1-2 result artifact.
- **Author confirmation (2026-05-29):** *"The png has the correct numbers. it represents the distilbert results."*
- ⚠️ **SUPERSEDED — original paper PDF numbers (do not use as results):** the original PDF (`paper_with_chris_jessica_and_archana.pdf`, Table 2) reported a *different* set — Baseline 0.648; CLUB 0.596 (−5.2%); InfoNCE 0.535 (−11.3%); Cosine 0.649 (+0.1%); CKA 0.641 (−0.7%) — with contradiction rates given only **qualitatively** (Medium/High/Higher/**Lowest** for CKA) and the headline claim *"CKA achieves the lowest contradiction rate of any model."* These numbers are **not reproducible** from anything in the folder and are **superseded** by the verified data above. Note the verified data **reverses the original thesis**: CKA is *not* the lowest-contradiction model (InfoNCE and Cosine are both lower). Kept here only to document the change.

---

## Experiment 3 — Missing Baselines: Data Augmentation & Consistency Regularization (DistilBERT/BoolQ)  ✅ VERIFIED

> Internal name in the notebook/result files: *"Experiment 1: Addressing Missing Baselines (Criticism 8)."* It is **Experiment 3** in the project's overall numbering. (Files inside `Results/Experiment_3_Results/` are confusingly named `experiment_1_*`.)

### 1. What it is

**Goal.** Answer a reviewer critique that the original paper omitted obvious baselines: does MITR's *representation-level* regularization actually beat simple *prediction-level* methods that directly target contradiction behavior?

**Conditions (all DistilBERT on BoolQ):**
- **Baseline** — standard DistilBERT classifier ([CLS] → linear → 2-way), cross-entropy only.
- **Data Augmentation (DA)** — the training set is augmented with a negated copy of every negatable question, label flipped (`label → 1 − label`). Negation is rule-based auxiliary-verb manipulation (is↔is not, are↔are not, can↔cannot, …). Trained with plain cross-entropy on the enlarged set (8,000 originals + 7,654 negatable questions negated ≈ 15,654 examples). The model directly sees negated questions with correct flipped labels.
- **Consistency Regularization (CR)** — `ConsistencyRegClassifier`, λ = 0.01. Each batch holds a question and its negation; loss = `(1−λ)·CE + λ·CR`, where the consistency term is `MSE(softmax(orig_logits), flip(softmax(neg_logits)))` — it pushes the negation's class probabilities to mirror the original's. A *prediction-level* penalty (contrast with MITR, which is *representation-level*).

**Evaluation:** same contradiction-rate protocol as Exp 2 (model predicts the *same* label for a question and its negation ⇒ contradiction; lower is better) plus BoolQ accuracy.

**Protocol:** 5 seeds (42, 123, 456, 789, 1024) × 3 conditions × 5 epochs = 15 runs. Same DistilBERT/BoolQ/AdamW/cosine setup as Exp 1-2.

### 2. Verified data — SOURCE OF TRUTH

Mean ± sample std (n−1) over 5 seeds:

| Condition | Accuracy | Contradiction Rate |
|---|---|---|
| **Baseline** | 0.6959 ± 0.0052 | 0.6428 ± 0.0859 |
| **Baseline-DA** (Data Augmentation) | 0.6996 ± 0.0048 | **0.0884 ± 0.0166** |
| **Baseline-CR** (Consistency Reg.) | 0.6948 ± 0.0045 | 0.4732 ± 0.0624 |

Effect vs Baseline (absolute percentage points):
- **DA: contradiction −55.44 pp (64.28% → 8.84%); accuracy +0.37 pp (no loss, slight gain).**
- **CR: contradiction −16.96 pp (64.28% → 47.32%); accuracy −0.11 pp (flat).**

**What the verified data shows:**
- **Data Augmentation nearly eliminates contradictions (64.28% → 8.84%, a ~7× reduction) at zero accuracy cost.**
- **Consistency Regularization helps moderately** (64.28% → 47.32%) at no accuracy cost.
- Both *prediction-level* baselines reduce contradictions far more than any *representation-level* MITR variant did — the simple, previously-omitted baselines win decisively. This is the core "missing baselines" finding.

> ⚠️ **Cross-experiment caution:** the Baseline contradiction rate here is **64.28%**, but in the Exp 1-2 figure it is **43.00%**. Same model/dataset/metric family, different runs and pair-sets ⇒ contradiction-rate *magnitudes* are **not** directly comparable across experiments. Compare each method only against *its own experiment's* baseline. (Flagging for Phase 2 framing.)

### 3. Provenance & notes

- **Sources (all mutually consistent):** `Results/Experiment_3_Results/experiment_1_results.json` (raw per-seed values) · `experiment_1_cell_output.txt` (training logs — every per-seed final acc/contra matches the JSON) · `experiment_1_results.png` (bar chart; printed means 0.6959/0.6996/0.6948 and 0.6428/0.0884/0.4732 match the JSON exactly). Method read from `experiment_3_missing_baselines.ipynb`.
- **Std convention:** figure uses `np.std(ddof=1)` (sample std); this file matches.
- Prose summary in `result_interpretation.txt` ("64.28% → 8.84% without any loss in task accuracy") is **accurate**.

---

## Experiment 4 — 12-Layer Models (BERT-base & RoBERTa-base): Fixed, Unified, Multi-Seed  ✅ VERIFIED  ★ corrected rerun

> **This entry supersedes the earlier single-seed / pre-vs-post-fix version of Experiment 4.** It records the corrected rerun (`experiment_4_fixed_unified_bert_roberta.ipynb`, run on A100 by the author) in which **every** config is trained under the **same correct tokenization** and evaluated on the **same contradiction-pair set**, across **5 seeds** — so all methods share one consistent baseline. The old "two sub-studies with different baselines" problem is resolved. The superseded numbers are retained at the bottom for provenance.

### 1. What it is

**Goal.** Does MITR generalize beyond 6-layer DistilBERT to full **12-layer** models — **BERT-base** (MLM+NSP, WordPiece) and **RoBERTa-base** (MLM-only, BPE) — once tested *properly*? Answers the open thread from Exp 6 ("do the 12-layer effects survive multi-seed?") and the original critiques (narrow scope; only proxies tested — CLUB now restored).

**Configs (per backbone):** Baseline, MITR-CLUB, MITR-InfoNCE, MITR-Cosine, MITR-CKA (all five). **Backbones:** `bert-base-uncased`, `roberta-base`. **Seeds:** 42, 123, 456, 789, 1024 → mean ± std + paired t-tests. **= 50 runs.**

**Tokenization fix (applied uniformly to all configs):** question and passage passed as a text pair `tokenizer(question, passage)` so each backbone inserts its own separators (`[SEP]` for BERT, `</s></s>` for RoBERTa) — for training *and* the 500 contradiction pairs. Estimators copied verbatim from Exp 6 (CLUB = joint-trained, clamped ±50).

**Setup:** 5 epochs · batch 32 × grad-accum 2 (eff. 64) · AdamW lr 2e-5 · cosine schedule 6% warmup · max len 256 · λ = 0.01, 200-step warmup · BF16. Metric definitions identical to Exp 1-2.

### 2. Verified data — SOURCE OF TRUTH

Mean ± sample std (ddof=1) over 5 seeds; paired t-test of each method vs that backbone's Baseline.

**BERT-base:**
| Config | Accuracy | Contradiction Rate | acc p | contra p |
|---|---|---|---|---|
| Baseline | 0.6989 ± 0.0038 | 0.7028 ± 0.0225 | — | — |
| MITR-CLUB | 0.7011 ± 0.0093 | 0.7168 ± 0.0262 | 0.5504 (n.s.) | 0.3636 (n.s.) |
| MITR-InfoNCE | 0.7059 ± 0.0083 | 0.6956 ± 0.0388 | 0.2305 (n.s.) | 0.7428 (n.s.) |
| MITR-Cosine | 0.7027 ± 0.0079 | 0.6940 ± 0.0272 | 0.2174 (n.s.) | 0.3365 (n.s.) |
| MITR-CKA | 0.7017 ± 0.0090 | 0.6972 ± 0.0274 | 0.4543 (n.s.) | 0.4410 (n.s.) |

**RoBERTa-base:**
| Config | Accuracy | Contradiction Rate | acc p | contra p |
|---|---|---|---|---|
| Baseline | 0.7420 ± 0.0162 | 0.6612 ± 0.0380 | — | — |
| MITR-CLUB | 0.7357 ± 0.0098 | 0.6976 ± 0.0324 | 0.5884 (n.s.) | **0.0184 (\*) worse** |
| MITR-InfoNCE | 0.7401 ± 0.0069 | 0.6536 ± 0.0635 | 0.8486 (n.s.) | 0.8619 (n.s.) |
| MITR-Cosine | 0.7303 ± 0.0108 | 0.7076 ± 0.0836 | 0.2949 (n.s.) | 0.2115 (n.s.) |
| MITR-CKA | 0.7413 ± 0.0060 | 0.6516 ± 0.0710 | 0.9244 (n.s.) | 0.7122 (n.s.) |

**Verified findings:**
1. **BERT — no MITR method significantly changes accuracy or contradiction** (every comparison n.s.).
2. **RoBERTa — no MITR method significantly changes accuracy; the only significant effect is MITR-CLUB *worsening* contradiction** (0.6612 → 0.6976, p = 0.0184). No method significantly *helps* on either metric.
3. **The "pretraining-dependent reversal" does NOT survive.** With consistent baselines + 5 seeds, the pre-fix pattern (regularization hurts BERT / helps RoBERTa) vanishes: BERT effects are n.s.; RoBERTa's apparent Cosine/CKA benefit is gone (Cosine trends *worse*, CKA n.s.). **The earlier reversal was an artifact of the tokenization bug + single-seed noise.** (This confirms the Caveat-2 suspicion from the old entry.)
4. **Combined with Exp 6 (DistilBERT), MITR shows no significant benefit on *any* of the three backbones under proper multi-seed testing.** The only significant effects anywhere are CLUB *hurting* (accuracy on DistilBERT in Exp 6; contradiction on RoBERTa here).

### 3. Provenance & notes

- **Sources:** `Results/Experiment_4_Results_Fixed/Experiment_4_Roberta+Bert_output_text.txt` (full 50-run log + printed summary + t-tests) and `Experiment 4 roberta + bert.png` (figure; bar values match the tables to the digit). Notebook: `experiment_4_fixed_unified_bert_roberta.ipynb` (rerun on A100, outputs retained). No JSON was exported by the author.
- **Independently re-verified (2026-05-29):** means, sample stds, and paired t-tests recomputed from the per-seed logs — match the notebook's printed summary; all significance verdicts identical.
- **Pipeline fidelity (seed-42 consistency check):** new seed-42 baselines (BERT 0.6967/0.6920; RoBERTa 0.7480/0.6040) reproduce the old post-fix single-seed Exp 4 baselines (BERT 0.6933/0.6960; RoBERTa 0.7333/0.6200) within run-to-run noise. ✓
- **CLUB note:** project's joint-trained CLUB (consistent with Exp 1-2/6); its RoBERTa contradiction-worsening is consistent with CLUB's known divergence.
- The separator-tokenization **fix is real and confirmed** (RoBERTa baseline accuracy ~0.70 → ~0.74; sanity-check cell asserts correct separators for each backbone).
- ⚠️ **SUPERSEDED — retained for provenance only (do NOT use as results):**
  - *Pre-fix similarity study (old "Table 3" / `roberta_results.png`):* BERT-Baseline 0.6940/0.4160, Cosine 0.6987/0.4480, CKA 0.7027/0.4560; RoBERTa-Baseline 0.7027/0.5400, Cosine 0.7220/0.5080, CKA 0.6953/0.5140. Its low contradiction baselines (0.42–0.54) were the **buggy-tokenization** regime; fixed runs land at ~0.66–0.70, confirming the bug. The "RoBERTa improvement" there is the artifact now disproved.
  - *Post-fix single-seed InfoNCE (old Exp 4):* BERT-Baseline 0.6933/0.6960, InfoNCE 0.7020/0.7460; RoBERTa-Baseline 0.7333/0.6200, InfoNCE 0.7307/0.6180. Consistent with the multi-seed means above (one seed-42 draw); the apparent "BERT-InfoNCE +5.0 pp worse" is within multi-seed noise (n.s.).

---

## Experiment 5 — λ (Lambda) Sensitivity Sweep (DistilBERT/BoolQ)  ✅ VERIFIED

> Internal name in the notebook/result files: *"Experiment 3: Lambda Sensitivity Sweep (Criticism 7)."* It is **Experiment 5** in the project's overall numbering. (Files inside `Results/Experiment_5_Results/` are named `experiment_3_*`.)

### 1. What it is

**Goal.** Rule out the possibility that MITR's failure is just a bad λ choice. All earlier MITR variants used λ = 0.01, but different estimators have different output scales, so the penalty weight might be mistuned. This sweeps **λ ∈ {0.001, 0.005, 0.01, 0.05, 0.1}** for the two surviving estimators — **InfoNCE** (best learned bound) and **CKA** (best parameter-free proxy) — on DistilBERT, **across 3 seeds**.

**Protocol:** DistilBERT/BoolQ, same MITR objective and setup as Exp 1-2 (λ warmed up over 200 steps). Seeds 42, 123, 456. **33 runs** = 5 λ × 2 strategies × 3 seeds (30) + 3 baselines.

### 2. Verified data — SOURCE OF TRUTH

Mean ± sample std (n−1) over 3 seeds.

**Baseline (no MITR):** accuracy **0.6978 ± 0.0084** · contradiction **0.6627 ± 0.1364**.
*(Note the enormous contradiction std — the 3 baseline runs were 0.508 / 0.766 / 0.714. Run-to-run consistency variance is huge; this matters for interpretation.)*

**InfoNCE sweep:**
| λ | Accuracy | Contradiction Rate |
|---|---|---|
| 0.001 | 0.7000 ± 0.0029 | 0.6793 ± 0.0980 |
| 0.005 | 0.6964 ± 0.0030 | 0.6913 ± 0.1026 |
| 0.01 | 0.6947 ± 0.0068 | 0.6847 ± 0.0932 |
| 0.05 | 0.6860 ± 0.0113 | 0.7000 ± 0.1133 |
| 0.1 | 0.6804 ± 0.0054 | 0.7193 ± 0.1176 |

**CKA sweep:**
| λ | Accuracy | Contradiction Rate |
|---|---|---|
| 0.001 | 0.6956 ± 0.0021 | 0.6873 ± 0.1107 |
| 0.005 | 0.6940 ± 0.0053 | 0.6787 ± 0.0980 |
| 0.01 | 0.6964 ± 0.0028 | 0.6853 ± 0.1104 |
| 0.05 | 0.6958 ± 0.0085 | 0.7027 ± 0.1104 |
| 0.1 | 0.6956 ± 0.0043 | 0.6673 ± 0.1225 |

**Verified findings:**
1. **InfoNCE — increasing λ monotonically degrades *both* metrics.** Accuracy falls 0.7000 → 0.6804 (λ 0.001 → 0.1); contradiction rises 0.6793 → 0.7193. The learned bound only gets more harmful as its weight grows.
2. **CKA — completely flat in λ.** Accuracy stays ~0.694–0.696 and contradiction stays ~0.667–0.703 across the entire 100× λ range, **all inside the baseline's ±0.1364 contradiction noise band** ⇒ statistically indistinguishable from baseline at every λ.
3. **Conclusion:** the failure of inter-layer regularization is **robust to hyperparameter scaling** — it's not a mistuned-λ problem. CKA does nothing at any λ; InfoNCE only does harm.

### 3. Provenance & notes

- **Sources (all consistent):** `Results/Experiment_5_Results/experiment_3_results.json` (raw per-seed) · `experiment_3_cell_output.txt` (33-run log; spot-checked endpoints match the JSON — e.g. run [1/33] Baseline seed 42 = 0.7067/0.5080; run [33/33] CKA λ=0.1 seed 456 = 0.6953/0.7320) · `experiment_3_lambda_sweep.png` (matches the means/std above). Method from `experiment_5_lambda_sweep.ipynb`.
- **Std convention:** figure uses `np.std(ddof=1)` (sample std); this file matches.
- Prose summary in `result_interpretation.txt` (CKA flat & indistinguishable at ~66–70%; InfoNCE penalty steadily degrades both) is **accurate** (CKA contradiction spans 0.6673–0.7027 vs baseline 0.6627).

---

## Experiment 6 — Multi-Seed Statistical Validation (DistilBERT/BoolQ)  ✅ VERIFIED  ★ capstone

> Internal name in the notebook: *"Part D: Multi-Seed Statistical Validation of MITR."* It is **Experiment 6** in the project's overall numbering. This is the experiment that **directly tests the original paper's DistilBERT claims** and is the strongest result in the set (full numeric outputs + p-values are saved in the notebook).

### 1. What it is

**Goal.** The original paper ranked MITR variants from **single-seed** runs. This re-runs every configuration across **5 seeds** and applies **paired t-tests** (Baseline vs each strategy) to ask: do any of the reported effects survive run-to-run variance?

**Configs:** Baseline + MITR-InfoNCE + MITR-Cosine + MITR-CKA + MITR-CLUB (all four estimators) × 5 seeds (42, 123, 456, 789, 1024) = **25 runs**.

**Setup:** DistilBERT (66M), BoolQ 8K/1.5K, 5 epochs, λ = 0.01 (200-step warmup), **FP16** precision (run on T4; note Exp 1-2 used BF16 on A100). Metric definitions unchanged.

### 2. Verified data — SOURCE OF TRUTH

**Results summary — mean ± std across 5 seeds** (from the notebook's printed output):

| Config | Accuracy | Contradiction Rate |
|---|---|---|
| **Baseline** | 0.6963 ± 0.0060 | 0.4088 ± 0.0497 |
| MITR-InfoNCE | 0.6951 ± 0.0039 | 0.4192 ± 0.0434 |
| MITR-Cosine | 0.6975 ± 0.0072 | 0.4180 ± 0.0418 |
| **MITR-CKA** | **0.6980 ± 0.0071** | 0.4184 ± 0.0441 |
| MITR-CLUB | 0.6875 ± 0.0034 | 0.4068 ± 0.0297 |

**Paired t-tests (2-tailed), each strategy vs Baseline:**

| Comparison | Accuracy (t, p) | Contradiction (t, p) |
|---|---|---|
| InfoNCE vs Baseline | t = 0.360, **p = 0.7368** (n.s.) | t = −0.729, **p = 0.5066** (n.s.) |
| Cosine vs Baseline | t = −1.152, **p = 0.3134** (n.s.) | t = −0.776, **p = 0.4812** (n.s.) |
| CKA vs Baseline | t = −1.692, **p = 0.1658** (n.s.) | t = −0.920, **p = 0.4098** (n.s.) |
| CLUB vs Baseline | t = 3.415, **p = 0.0269 (significant\*)** | t = 0.119, **p = 0.9113** (n.s.) |

**Verified findings:**
1. **No MITR configuration significantly improves DistilBERT** on accuracy *or* contradiction rate. InfoNCE, Cosine, and CKA are all statistically indistinguishable from Baseline on both metrics.
2. **CLUB is the only significant effect — and it *hurts* accuracy** (0.6875 vs 0.6963, p = 0.0269). Its MI loss diverges (hits the −50 clamp at every seed): a consistent failure mode, not a seed artifact.
3. **CKA achieves the highest mean accuracy (0.6980)** — despite being dismissed as the "weakest" on single-seed rankings. This is the cleanest illustration of why single-seed rankings are unreliable.
4. **Accuracy stds are 0.0034–0.0072.** The original single-seed DistilBERT differences fall *within* this run-to-run noise band ⇒ **the original paper's headline DistilBERT claims were noise.** This is the capstone refutation.

### 3. Provenance & notes

- **Source:** `experiment_6_multi_seed_validation.ipynb` — unlike the Exp 1-2 notebooks, this one **retains its outputs**, including the printed summary table and t-tests above. Figure: `Results/Experiment_6_Results/image.png` (per-seed accuracy & contradiction lines with mean dashed lines; visually shows lines crossing → no stable ranking).
- The notebook's own discussion text reproduces these numbers; prose in `result_interpretation.txt` is **accurate** to the digit (p-values, 0.6875 vs 0.6963, CKA 0.6980, std 0.003–0.007).
- **Consistency check vs Exp 1-2:** the Exp 1-2 single-run values (`cka_results.png`: Baseline 0.6980/0.4300, CKA 0.6913/0.4240, InfoNCE 0.7000/0.4120, Cosine 0.6880/0.4140, CLUB 0.6873/0.4300) all fall **within** these 5-seed means ± std. So Exp 1-2 is one consistent draw from the Exp 6 distribution — reinforcing that the single-run rankings were noise.
- **Open thread (stated in the notebook discussion):** the authors flag that the critical untested question is whether the **larger RoBERTa effect sizes (Exp 4) survive multi-seed validation** — Exp 4 is still single-seed. Ties directly to Exp 4's single-seed caveat.

---

## Cross-experiment cautions (global)

Carry these into Phase 2 framing:

1. **Two contradiction-rate regimes — magnitudes NOT comparable across experiments.** Baseline contradiction rate is **~0.41–0.43** in Exp 1-2 (0.4300) and Exp 6 (0.4088), but **~0.64–0.66** in Exp 3 (0.6428) and Exp 5 (0.6627). Same model/dataset/metric *family*, but different contradiction-pair sets / measurement between experiment batches. **Only compare a method to its own experiment's baseline; never compare contradiction magnitudes across experiments.**
2. **Single-seed fragility — now only Exp 1-2.** Exp 1-2 is still a single run. Exp 3, 4 (fixed rerun), 5, 6 are all multi-seed (5/5/3/5 seeds). Exp 6 proves single-seed DistilBERT rankings are unreliable, so the single-run Exp 1-2 numbers must carry that caveat. *(The old single-seed Exp 4 and its "RoBERTa reversal" have been replaced by the multi-seed rerun.)*
3. **Exp 4 pre/post-fix issue is RESOLVED.** The fixed rerun trains all configs under one correct tokenization with a shared baseline across 5 seeds. The pretraining-dependent reversal did **not** survive — MITR shows no significant benefit on BERT or RoBERTa (only CLUB significantly *worsens* RoBERTa contradiction). The pre-fix similarity numbers and post-fix single-seed InfoNCE numbers are superseded (retained only as provenance in the Exp 4 entry).
4. **Original PDF DistilBERT numbers (0.648 baseline etc.) are superseded** by the verified `cka_results.png` set (0.698 baseline); see Exp 1-2.
5. **The headline across the corrected experiments:** under proper multi-seed testing, **MITR (representation-level MI regularization) provides no significant improvement on any backbone (DistilBERT, BERT, RoBERTa)**; the only significant MITR effects are CLUB *hurting*. The one method that decisively reduces contradictions is **prediction-level Data Augmentation (Exp 3: 64.28% → 8.84%)**.

---
