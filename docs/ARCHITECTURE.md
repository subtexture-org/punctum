# Punctum Architecture, Scoring Math & Research Grounding

**Status:** Initial v0.1 architecture (`subtexture-org/punctum`)

---

## 1. Prior Research & How Punctum Advances It Locally

You asked what prior work exists across alignment labs and vision research so we borrow the strongest math instead of reinventing wheels — while keeping the entire preference ledger **100% local and sovereign**:

| Research Thread | Key Findings Worth Borrowing | Where Corporate / Academic Systems Stop (and Punctum Goes Further) |
|---|---|---|
| **Anthropic — Constitutional AI (CAI) vs. Inverse Constitutional AI (ICAI, Findeis et al. 2024) & Pluralistic Alignment** | Standard **CAI** starts top-down from written rules. **Inverse Constitutional AI (ICAI)** flips the arrow: given raw pairwise choices, it treats interpretation as compression — inferring candidate principles *after* observing behavior. | ICAI still compresses everything through an English bottleneck, losing unnamed visual geometry. Punctum keeps the **2,048-d latent utility surface primary** and uses ICAI-style contrastive extraction (`positiveTerm` / `negativeTerm`, Monroe smoothed log-odds) strictly as an *optional post-hoc translation*. |
| **Google Research — Agile Deliberation (Stretcu & Wang, Nov 2026, `google-research/agile_deliberation`)** | Under the hood (`diverse_sample.py`, `utils.py`), Agile Deliberation decomposes embeddings via **MiniBatch Sparse Dictionary Learning** (`target_nonzeros = 3.0` visual "atoms" per image, penalizing dead `<5%` and monopoly `>60%` atoms) and runs an **Upper Confidence Bound (UCB) bandit** over atoms (`0.5 * mistake_rate + 0.3 * feedback_rate + 0.15 * unexplored + 0.3 * rating_std + c * sqrt(ln t / n_k)`), up-weighting mistaken borderline items `2×`. | Agile Deliberation forces the human to deliberate *in English prose* to rewrite a VLM prompt classifier. Punctum borrows **sparse dictionary visual atoms + UCB borderline bandit mining** directly in feature space (`punctum:Region` with `regionRole = "atom"` or `"gray-zone"`) with **zero verbal explanation required**. |
| **Visual Preference & Perceptual Spaces — Pick-a-Pic / ImageReward / HPSv2, DreamSim (Fu et al.), ViPer (Salehi et al., ECCV 2024)** | **Pick-a-Pic** proved near-twin pairs sharing prompt structure carry far higher aesthetic signal than random pairs (which mostly test subject preference). **DreamSim** showed mid-level VLM embeddings align with human holistic perception (pose, layout, palette). **ViPer** showed personalized visual taste can condition future prompts from a small number of examples without fine-tuning diffusion weights. | Cloud generators hoard user picks centrally; **ViPer** asks for written user critiques. Punctum runs locally over `pand`'s frozen `qwen3-vl-embedding-2b` (`2,048`-d) + `buffalo-l` (`512`-d) + 13 scene-grammar channels, scaling cleanly to **250k+ squad renders or 1M+ personal photographs**. |
| **Psychometrics & Preferential Bayesian Optimization — Bradley-Terry / Plackett-Luce & Response-Time Choice Models ( Krajbich / Drift-Diffusion )** | In Drift-Diffusion choice psychology, **decision latency (`decisionMilliseconds`) peaks right on indifference boundaries** (`P ≈ 0.5`), while snap choices (`<900 ms`) mark high-margin certainty. **Plackett-Luce** unifies $k=2$ (`duel`) and $k=4$ (`quad`) choices under one utility function $u_\theta(z)$. | Most preference tools throw away hesitation time or flatten 4-up choices into noisy `-1` penalties. Punctum records `decisionMilliseconds` (with `isAfk` ceiling at `30,000 ms`) to locate psychological gray zones faster. |

---

## 2. Unified Scoring & Active Sampling Math

### 2.1 Feature Representation (`qwen3-vl-embedding-2b` + Dual-Signal Option)
- **Zero-backfill Phase 1:** Operates immediately over `pand`'s existing `2,048`-d L2-normalized `qwen3-vl-embedding-2b` vectors (`147,604+` already indexed).
- **Dual-signal fusion (`model::dual_signal_vector`, $\alpha = 0.65$):** When separate pixel (`img_vec`) and prompt+caption (`txt_vec`) vectors are present:
  $$\mathbf{x}_i = \operatorname{Normalize}\!\Big(\big[\sqrt{\alpha}\,\hat{\mathbf{v}}_{\text{img}},\;\sqrt{1-\alpha}\,\hat{\mathbf{v}}_{\text{txt}}\big]\Big), \qquad \alpha = 0.65$$
  Keeping a pure `txt_vec` projection also powers pre-render prompt scoring before any pixels exist.

### 2.2 Solo + Duel + Quad Unified Loss with Two-Term Temporal Weighting
Let $u_\theta(\mathbf{x}) \in \mathbb{R}$ be the preference probe (ensemble of L2-regularized linear + 2-layer SiLU MLP `Input -> 256 -> 64 -> 1` for epistemic uncertainty) and $\tau$ be the personal solo bar:
- **Solo (`k = 1`):** $\mathcal{L}_{\text{solo}}(x, y) = -\big[y\log\sigma(u_\theta(\mathbf{x})-\tau) + (1-y)\log(1-\sigma(u_\theta(\mathbf{x})-\tau))\big]$
- **Comparative Slate (`duel` $k=2$, `quad` $k=4$):**
  $$P(w \mid S) = \frac{\exp(u_\theta(\mathbf{x}_w))}{\sum_{j \in S} \exp(u_\theta(\mathbf{x}_j))}, \qquad \frac{\partial (-\log P)}{\partial u_j} = \begin{cases} -(1 - P_w) & j = w \\ +P_j & j \neq w \end{cases}$$
  In a 4-image `quad` trial, the winner rises by $(1 - P_w)$ and the 3 unchosen candidates share the exact opposite adjustment $\sum_{j \neq w} P_j = 1 - P_w$ **weighted by how strongly the model expected each one to win**.
- **Two-Term Temporal Weight (`model::temporal_sample_weight`):**
  $$w_i = \exp(-\lambda_{\text{rate}}\Delta t_i)\cdot\Big(1 + \beta\exp(-\lambda_{\text{gen}}|t_{\text{rated},i} - t_{\text{gen},i}|)\Big), \qquad \tau_{1/2,\text{rate}} = 21\text{ d}$$

### 2.3 Active Queue: 60 / 20 / 20 + Sparse Dictionary UCB + MMR ($\gamma = 0.4$)
1. **60% Gray-Zone Ridge Carving:** Candidates with $p_i \in [0.38, 0.62]$ maximizing normalized entropy $H(p_i)$ or UCB atom surprise score; in `duel`/`quad` mode, draws near-twins straddling opposite sides of the same gray-zone cluster (with cosine distance floor `> 0.04` to avoid seed-identical twins).
2. **20% Peak Confirmation:** High-confidence candidates ($p_i > 0.80$) to verify peaks and keep sessions enjoyable.
3. **20% Farthest-First Exploration:** Maximizes $\min_{j \in \text{Judged}} (1 - \mathbf{x}_i \cdot \mathbf{x}_j)$ so unseen regions of a million-photo archive or new squaddie experiments are continuously discovered.
4. **MMR Diversity Filter:** $\operatorname{MMR}(i) = \operatorname{Score}(i) - \gamma \max_{k \in Q} (\mathbf{x}_i \cdot \mathbf{x}_k)$ with $\gamma = 0.4$.

### 2.4 Trajectory Velocity & Contrastive Verbal Projection
- Active liked items ($w_i > 0.1$) are grouped via HDBSCAN / Spherical K-Means ($K \in [4, 12]$) and Sparse Dictionary Atoms (`target_nonzeros = 3.0`).
- **Velocity:** $\operatorname{Velocity}(C_k) = \frac{M_{7\text{d}}(C_k)/\sum M_{7\text{d}}}{M_{60\text{d}}(C_k)/\sum M_{60\text{d}} + \epsilon} - 1$ (`> +0.25` `waxing`, `< -0.25` `waning`).
- **Post-hoc non-verbal endorsement:** Flipping `punctum:endorsed true` on any `Region` lets callers steer toward its 2,048-d `centroidPath` without naming it in words.

---

## 3. Beyond Images: Conversational Resonance Over Ravel (Future Axis)

The exact same mathematical machinery applies to **conversational dynamics** in `ravel`:
- Some turns or substrates draw noticeably richer, longer, more energized follow-up prompts from you on the *next* human turn (`ravel:Turn` pairs $(a_t \to h_{t+1})$).
- Treating $(a_t \to h_{t+1})$ continuation energy, follow-up depth, and explicit binary bookmarks as trials over `ravel` turn embeddings maps **conversational *punctum*** — discovering which stylistic and structural qualities in an LLM response inspire *you* to think and prompt better, without reducing dialogue to a rigid style checklist.
