# Efficient Attention Architectures for Small Language Models (SLMs): A Complete Theoretical & Systems Guide

> **A Self-Contained Reference : From Intuitive Foundations to Mathematical & Hardware Systems Analysis**
> 
> Companion documentation for `SLM_Attention_Ablations_NoRoPE.ipynb` (inspired by Mehta et al., *"Latent Multi-Head Attention for Small Language Models"*, 2025).

---

## Table of Contents

1. [Part I: Beginner Foundations — Why Attention Bottlenecks Matter](#part-i-beginner-foundations--why-attention-bottlenecks-matter)
   - [1.1 How Autoregressive Language Models Generate Text](#11-how-autoregressive-language-models-generate-text)
   - [1.2 The KV Cache: The Hidden Memory Tax](#12-the-kv-cache-the-hidden-memory-tax)
   - [1.3 Why Small Language Models (SLMs) Are Different](#13-why-small-language-models-slms-are-different)
2. [Part II: Architectural Deep Dive — MHA, GQA, MQA, and MLA](#part-ii-architectural-deep-dive--mha-gqa-mqa-and-mla)
   - [2.1 Standard Multi-Head Attention (MHA)](#21-standard-multi-head-attention-mha)
   - [2.2 Multi-Query Attention (MQA)](#22-multi-query-attention-mqa)
   - [2.3 Grouped-Query Attention (GQA)](#23-grouped-query-attention-gqa)
   - [2.4 Multi-Head Latent Attention (MLA)](#24-multi-head-latent-attention-mla)
   - [2.5 Side-by-Side Architectural & Complexity Comparison](#25-side-by-side-architectural--complexity-comparison)
3. [Part III: Graduate-Level Theory — Low-Rank Bottlenecks, Positional Geometry & Matrix Absorption](#part-iii-graduate-level-theory--low-rank-bottlenecks-positional-geometry--matrix-absorption)
   - [3.1 Information Bottleneck Theory & Spectral Rank of KV States](#31-information-bottleneck-theory--spectral-rank-of-kv-states)
   - [3.2 The Role of Positional Encodings: Why Removing RoPE Changes Everything](#32-the-role-of-positional-encodings-why-removing-rope-changes-everything)
   - [3.3 Inference Kernel Mechanics: Unabsorbed vs. Weight-Absorbed MLA](#33-inference-kernel-mechanics-unabsorbed-vs-weight-absorbed-mla)
   - [3.4 Roofline Model: Compute-Bound Prefill vs. Memory-Bandwidth-Bound Decoding](#34-roofline-model-compute-bound-prefill-vs-memory-bandwidth-bound-decoding)
4. [Part IV: Benchmarking Methodology & Evaluation Metrics](#part-iv-benchmarking-methodology--evaluation-metrics)
   - [4.1 Compute & Memory Metrics (KV Footprint, ITL P50, ITL P99)](#41-compute--memory-metrics-kv-footprint-itl-p50-itl-p99)
   - [4.2 Language Modeling Metrics (Validation Cross-Entropy & Perplexity)](#42-language-modeling-metrics-validation-cross-entropy--perplexity)
   - [4.3 Generation Quality & Grammar Fluency Evaluation](#43-generation-quality--grammar-fluency-evaluation)
5. [Part V: Practical Guide to Running the Ablation Notebook](#part-v-practical-guide-to-running-the-ablation-notebook)
   - [5.1 Environment & Hardware Setup](#51-environment--hardware-setup)
   - [5.2 Prototype Mode vs. Full Paper-Scale Execution](#52-prototype-mode-vs-full-paper-scale-execution)
   - [5.3 Interpreting the Output Artifacts & Failure Modes](#53-interpreting-the-output-artifacts--failure-modes)
6. [References & Further Reading](#references--further-reading)

---

## Part I: Beginner Foundations — Why Attention Bottlenecks Matter

### 1.1 How Autoregressive Language Models Generate Text

Modern decoder-only Transformer language models (such as GPT, Llama, and DeepSeek) generate text **one token at a time** in an autoregressive loop:

1. Given a prompt of $T$ tokens $(x_1, x_2, \dots, x_T)$, the model predicts the probability distribution for token $x_{T+1}$.
2. A token is sampled from that distribution and appended to the sequence.
3. The model now processes $(x_1, \dots, x_{T+1})$ to predict $x_{T+2}$, repeating until an end-of-text token (`<|endoftext|>`) or maximum context length is reached.

Inside every Transformer layer, the **Self-Attention** mechanism allows the newest token to "look back" at all previous tokens to gather context. To do this, each token vector $x_t \in \mathbb{R}^d$ is projected into three distinct roles:
* **Query ($q_t$):** *"What information am I currently looking for?"*
* **Key ($k_t$):** *"What kind of information do I contain?"*
* **Value ($v_t$):** *"If you attend to me, here is the actual content I pass forward."*

### 1.2 The KV Cache: The Hidden Memory Tax

If we recomputed $k_1, \dots, k_t$ and $v_1, \dots, v_t$ from scratch at every single generation step, generating a sequence of length $N$ would require $O(N^2)$ redundant matrix multiplications.

To avoid this, inference engines store past Keys and Values in GPU High-Bandwidth Memory (HBM) in a structure called the **KV Cache**. At step $t$:
* We compute $q_t, k_t, v_t$ **only** for the single newly generated token.
* We append $k_t$ and $v_t$ to the cached tensors $K_{1:t-1}$ and $V_{1:t-1}$.
* We compute attention between $q_t$ and the full cached $K_{1:t}, V_{1:t}$.

**The Catch:** While the KV cache eliminates redundant compute, it consumes massive amounts of GPU memory and memory bandwidth. For every generated token, the GPU must read the **entire KV cache** from HBM into on-chip SRAM just to produce *one* output token. As batch sizes or context windows grow, reading the KV cache—not doing arithmetic—becomes the primary bottleneck.

### 1.3 Why Small Language Models (SLMs) Are Different

Large Language Models (70B–600B+ parameters) possess enormous representational redundancy across dozens of layers and wide hidden dimensions ($d \ge 4096$). When you compress their attention heads or KV cache, large models degrade gracefully because spare capacity absorbs the approximation error.

**Small Language Models (15M–200M parameters)** operate near their representational capacity limit:
* Every parameter and hidden dimension is actively utilized to encode syntax, world facts, and narrative state.
* Aggressive KV compression in an SLM can trigger a **sharp phase transition**—where the model shifts abruptly from coherent storytelling to repetitive loops (e.g., *"the rabbit rabbit was happy"*).
* Furthermore, removing relative positional mechanisms like **RoPE** (relying solely on learned absolute embeddings `wpe`) forces the attention projections themselves to shoulder more structural burden, making the choice of attention compression (`MQA` vs. `GQA` vs. `MLA`) critical.

---

## Part II: Architectural Deep Dive — MHA, GQA, MQA, and MLA

Let $B$ denote batch size, $T$ sequence length, $d$ hidden embedding dimension (`n_embd`), $L$ number of Transformer layers (`n_layer`), $H$ number of query heads (`n_head`), and $d_k = d / H$ dimension per head.

In our ablation study (`SLM_Attention_Ablations_NoRoPE.ipynb`), **RoPE is completely removed**. Positional order is injected exclusively at the input embedding layer via learned absolute positional embeddings:

$$X^{(0)} = E_{\text{token}}(x_{1:T}) + E_{\text{pos}}(0, 1, \dots, T-1), \quad E_{\text{pos}} \in \mathbb{R}^{T_{\max} \times d}$$

### 2.1 Standard Multi-Head Attention (MHA)

Introduced by Vaswani et al. (2017), MHA assigns an independent Key and Value projection to every Query head ($H_{kv} = H$). For each head $h \in \{1, \dots, H\}$:

$$Q_h = X W_h^Q, \quad K_h = X W_h^K, \quad V_h = X W_h^V, \quad W_h^{Q,K,V} \in \mathbb{R}^{d \times d_k}$$

$$\text{Attn}_h(Q_h, K_h, V_h) = \text{Softmax}\left(\frac{Q_h K_h^\top}{\sqrt{d_k}} + M_{\text{causal}}\right) V_h$$

* **KV Cache Stored per Layer:** $K, V \in \mathbb{R}^{B \times H \times T \times d_k}$.
* **Memory Footprint per Token (across $L$ layers, precision $b$ bytes):**
  $$\text{Mem}_{\text{MHA}} = 2 \cdot L \cdot H \cdot d_k \cdot b = 2 \cdot L \cdot d \cdot b \text{ bytes/token}$$
* **Strengths & Weaknesses:** Maximum expressive capacity (each head learns an independent key-value subspace), but highest KV cache memory footprint and slowest HBM read times during batched decoding.

### 2.2 Multi-Query Attention (MQA)

Proposed by Shazeer (2019), MQA takes head sharing to the extreme: all $H$ query heads attend to a **single shared Key head and a single shared Value head** ($H_{kv} = 1$, group size $= H$):

$$Q_h = X W_h^Q \quad (h = 1 \dots H), \qquad K_{\text{shared}} = X W^K, \quad V_{\text{shared}} = X W^V \quad (W^{K,V} \in \mathbb{R}^{d \times d_k})$$

* **KV Cache Stored per Layer:** $K_{\text{shared}}, V_{\text{shared}} \in \mathbb{R}^{B \times 1 \times T \times d_k}$.
* **Memory Footprint per Token:**
  $$\text{Mem}_{\text{MQA}} = 2 \cdot L \cdot 1 \cdot d_k \cdot b = \frac{1}{H} \text{Mem}_{\text{MHA}}$$
  For $H = 8$, MQA slashes KV cache memory by **8× (87.5% reduction)**.
* **Strengths & Weaknesses:** Dramatic memory savings and fast memory bandwidth, but forcing all $H$ query heads to share a single $d_k$-dimensional key/value subspace often degrades validation loss and narrative consistency in small models.

### 2.3 Grouped-Query Attention (GQA)

Introduced by Ainslie et al. (2023), GQA interpolates smoothly between MHA and MQA by partitioning the $H$ query heads into $H_{kv}$ groups, each of size $g = H / H_{kv}$ (`group_size`):

* All $g$ query heads within group $j \in \{1, \dots, H_{kv}\}$ share the same Key and Value projections $(K_j, V_j)$.
* Varying `group_size` sweeps the Pareto frontier:
  * `group_size = 1` ($H_{kv} = H$) $\implies$ **MHA**
  * `group_size = 2` ($H_{kv} = H/2$) $\implies$ **2× KV reduction**
  * `group_size = 4` ($H_{kv} = H/4$) $\implies$ **4× KV reduction**
  * `group_size = H` ($H_{kv} = 1$) $\implies$ **MQA**
* **Memory Footprint per Token:**
  $$\text{Mem}_{\text{GQA}}(g) = 2 \cdot L \cdot \left(\frac{H}{g}\right) \cdot d_k \cdot b = \frac{1}{g} \text{Mem}_{\text{MHA}}$$

### 2.4 Multi-Head Latent Attention (MLA)

Popularized by DeepSeek-V2 (2024) and studied in the SLM regime by Mehta et al. (2025), **MLA** takes a fundamentally different approach to compression. Instead of dropping heads (like GQA/MQA), MLA preserves all $H$ distinct heads in the attention computation, but **compresses the Key and Value representations through a learned low-rank bottleneck** of total latent dimension $r \le d$:

1. **Down-Projection (Compression into Latent Cache):**
   $$K_{\text{latent}} = X W^{K\downarrow} \in \mathbb{R}^{B \times T \times r}, \qquad V_{\text{latent}} = X W^{V\downarrow} \in \mathbb{R}^{B \times T \times r}$$
   where $W^{K\downarrow}, W^{V\downarrow} \in \mathbb{R}^{d \times r}$.
2. **KV Caching:** During autoregressive generation, **only the compact latent vectors $K_{\text{latent}}$ and $V_{\text{latent}}$ are stored in the KV cache**.
3. **Up-Projection (Reconstruction before Attention):**
   $$K = K_{\text{latent}} W^{K\uparrow} \in \mathbb{R}^{B \times T \times d}, \qquad V = V_{\text{latent}} W^{V\uparrow} \in \mathbb{R}^{B \times T \times d}$$
   which are then reshaped into $H$ heads of dimension $d_k = d/H$ for standard scaled dot-product attention.

* **Memory Footprint per Token:**
  $$\text{Mem}_{\text{MLA}}(r) = 2 \cdot L \cdot r \cdot b = \left(\frac{r}{d}\right) \text{Mem}_{\text{MHA}}$$
* **Why MLA Differs from GQA:** Even at identical KV cache sizes (e.g., MLA with $r = d/4$ vs. GQA with `group_size = 4`), GQA forces heads within a group to share identical keys/values, whereas MLA allows **all $H$ heads to attend to distinct linear combinations** of the shared $r$-dimensional latent basis.

### 2.5 Side-by-Side Architectural & Complexity Comparison

For a `9L-512d` model ($L=9, d=512, H=8, d_k=64$) in `bfloat16` ($b=2$ bytes):

| Architecture | Hyperparameter | $H_{kv}$ or Latent $r$ | KV Cache / Token | Full Context Cache ($T=512, B=1$) | KV Compression vs. MHA | Extra Attention Projections |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MHA (Baseline)** | `group_size = 1` | $H_{kv} = 8$ | `18,432 B` | `9.00 MB` | `1.00×` | None |
| **GQA** | `group_size = 2` | $H_{kv} = 4$ | `9,216 B` | `4.50 MB` | `2.00×` | None |
| **GQA** | `group_size = 4` | $H_{kv} = 2$ | `4,608 B` | `2.25 MB` | `4.00×` | None |
| **MQA** | `group_size = 8` | $H_{kv} = 1$ | `2,304 B` | `1.125 MB` | `8.00×` | None |
| **MLA (Full Rank)** | $r = d$ | $r = 512$ | `18,432 B` | `9.00 MB` | `1.00×` | $W^{K\uparrow}, W^{V\uparrow}$ |
| **MLA (Half Rank)** | $r = d/2$ | $r = 256$ | `9,216 B` | `4.50 MB` | `2.00×` | $W^{K\uparrow}, W^{V\uparrow}$ |
| **MLA (Quarter Rank)** | $r = d/4$ | $r = 128$ | `4,608 B` | `2.25 MB` | `4.00×` | $W^{K\uparrow}, W^{V\uparrow}$ |
| **MLA (Eighth Rank)** | $r = d/8$ | $r = 64$ | `2,304 B` | `1.125 MB` | `8.00×` | $W^{K\uparrow}, W^{V\uparrow}$ |

---

## Part III: Graduate-Level Theory — Low-Rank Bottlenecks, Positional Geometry & Matrix Absorption

### 3.1 Information Bottleneck Theory & Spectral Rank of KV States

Consider the effective Key and Value projection matrices in MLA:

$$\widetilde{W}^K = W^{K\downarrow} W^{K\uparrow} \in \mathbb{R}^{d \times d}, \qquad \widetilde{W}^V = W^{V\downarrow} W^{V\uparrow} \in \mathbb{R}^{d \times d}$$

By Sylvester's rank inequality, $\text{rank}(\widetilde{W}^K) \le r$ and $\text{rank}(\widetilde{W}^V) \le r$. Thus, MLA imposes a strict rank-$r$ constraint on the bilinear attention score matrix for every head $h$:

$$S_h = \frac{1}{\sqrt{d_k}} Q_h K_h^\top = \frac{1}{\sqrt{d_k}} (X W_h^Q) (X W^{K\downarrow} W_h^{K\uparrow})^\top$$

From an **Information Bottleneck** perspective (Tishby et al.), the latent representation $Z_K = X W^{K\downarrow}$ must maximize mutual information $I(Z_K; Y_{\text{next}})$ with future tokens while passing through a channel of dimension $r$:
* **When $r \ge d/4$:** Empirical singular value spectra of trained Transformer KV states exhibit rapid spectral decay—most variance resides in the top 25%–50% singular vectors. Consequently, $r = d/2$ and $r = d/4$ preserve dominant semantic subspaces with minimal cross-entropy penalty.
* **Phase Transition at $r \le d/8$:** In SLMs, $d$ is already compact ($256$ or $512$). Once $r$ drops to $d/8$ or $d/16$ ($r \in \{32, 64\}$), the rank bottleneck truncates essential syntactic and entity-tracking modes. Furthermore, because the rank-constrained factorization $\widetilde{W}^K = W^{K\downarrow} W^{K\uparrow}$ introduces non-convex saddle points in gradient descent (even at full rank $r=d$, factorized linear layers exhibit slower spectral learning dynamics than unfactorized $W^K$), unregularized or non-RoPE MLA exhibits higher validation loss than vanilla MHA.

### 3.2 The Role of Positional Encodings: Why Removing RoPE Changes Everything

In the original paper (Mehta et al., 2025), a central empirical finding is that **MLA without RoPE underperforms vanilla MHA by ~3.2% in validation loss even at full rank ($r=d$)**, whereas `MLA+RoPE` outperforms MHA by ~2.1%. Why does removing RoPE disproportionately affect low-rank attention?

1. **Additive Absolute Embeddings (`wpe`) vs. Multiplicative Relative Rotations (`RoPE`):**
   With learned absolute embeddings $X = E_{\text{tok}} + E_{\text{pos}}$, the attention logit between positions $m$ and $n$ expands into four cross-terms:
   $$(e_m + p_m) W^Q (W^K)^\top (e_n + p_n)^\top = \underbrace{e_m M e_n^\top}_{\text{content-content}} + \underbrace{e_m M p_n^\top}_{\text{content-pos}} + \underbrace{p_m M e_n^\top}_{\text{pos-content}} + \underbrace{p_m M p_n^\top}_{\text{pos-pos}}$$
   where $M = W^Q (W^K)^\top$.
2. **Subspace Competition under Rank-$r$ Bottlenecks:**
   When $\text{rank}(W^K) \le r$, the column space of $W^K$ must simultaneously represent **both** lexical token semantics ($e_n$) **and** absolute positional coordinates ($p_n$) within the same $r$-dimensional bottleneck! As $r$ shrinks ($r = d/4, d/8$), positional information and content information compete for singular directions, leading to the **"confusing timeline" and repetition failures** documented in Section 5.3 of the paper.
3. **Why GQA/MQA Behave Differently Without RoPE:**
   GQA and MQA retain **full-rank** $d_k$-dimensional per-head projections for each surviving KV head, preserving higher positional fidelity per head at the cost of fewer independent heads—making the empirical comparison between `GQA(group_size)` and `MLA(latent_dim)` without RoPE a rich architectural trade-off.

### 3.3 Inference Kernel Mechanics: Unabsorbed vs. Weight-Absorbed MLA

When benchmarking MLA inference latency, systems engineers distinguish between two execution strategies:

1. **Explicit Up-Projection (Standard / Training-Equivalent Form):**
   During decoding, $K_{\text{latent}} \in \mathbb{R}^{B \times T \times r}$ is loaded from HBM and explicitly multiplied by $W^{K\uparrow} \in \mathbb{R}^{r \times d}$ to materialize $K \in \mathbb{R}^{B \times H \times T \times d_k}$ before computing $Q_h K_h^\top$.
   * *Trade-off:* Minimizes HBM KV-cache reads (proportional to $r$), but incurs extra GEMM FLOPs for $K_{\text{latent}} W^{K\uparrow}$ and $V_{\text{latent}} W^{V\uparrow}$ at every step. This is the exact formulation implemented in `SLM_Attention_Ablations_NoRoPE.ipynb` and benchmarked in Section 5.4 of Mehta et al. (2025).
2. **Weight Absorption Trick (DeepSeek-V2 Production Optimization):**
   Notice that because there is **no non-linearity (and no RoPE)** between $K_{\text{latent}}$ and $W_h^{K\uparrow}$, we can algebraically associate the matrices during single-token decoding:
   $$Q_h K_h^\top = (x_t W_h^Q) (K_{\text{latent}} W_h^{K\uparrow})^\top = \underbrace{\big(x_t W_h^Q (W_h^{K\uparrow})^\top\big)}_{\widetilde{q}_h \in \mathbb{R}^{1 \times r}} K_{\text{latent}}^\top$$
   Similarly, $W_h^{V\uparrow}$ can be absorbed into the output projection $W_h^O$. Because RoPE is **absent** in our ablation study, pure matrix absorption applies across the entire latent dimension without needing decoupled RoPE keys!

### 3.4 Roofline Model: Compute-Bound Prefill vs. Memory-Bandwidth-Bound Decoding

To interpret **Inter-Token Latency (ITL)** on GPUs (such as an NVIDIA A100 with $312\text{ TFLOPS}$ FP16 tensor compute and $2.0\text{ TB/s}$ HBM bandwidth, giving a ridge arithmetic intensity of $\approx 156\text{ FLOPs/byte}$):

* **Prefill Phase ($T = 512$ prompt tokens):** Matrix-matrix multiplications (GEMMs) reuse weights across all $T$ tokens, yielding high arithmetic intensity ($\gg 156\text{ FLOPs/byte}$). Prefill is **compute-bound**.
* **Autoregressive Decoding Phase ($T_{\text{new}} = 1$ token per step):** Each step executes matrix-vector multiplications (GEMVs) with batch size $B$. The arithmetic intensity of reading the KV cache is approximately:
  $$\mathcal{I}_{\text{KV}} \approx \frac{2 \cdot B \cdot T \cdot H \cdot d_k \text{ FLOPs}}{2 \cdot T \cdot (\text{KV elements}) \cdot b \text{ bytes}}$$
  At small batch sizes ($B = 1$), $\mathcal{I}_{\text{KV}} \approx 1\text{ FLOP/byte} \ll 156$. Decoding is overwhelmingly **memory-bandwidth-bound**.
* **Implications for Our Benchmarks:**
  * Reducing KV cache bytes via GQA, MQA, or MLA directly reduces HBM traffic per token, improving latency at larger batch sizes and longer contexts.
  * At very small batch sizes ($B=1$) and short sequences ($T \le 512$) on modern GPUs, kernel launch overhead and Python dispatch latency can dominate raw HBM transfer time—which is why measuring both **P50** and **P99** ITL (and optionally testing `bench_batch_size = 32`) reveals true systems behavior.

---

## Part IV: Benchmarking Methodology & Evaluation Metrics

### 4.1 Compute & Memory Metrics (KV Footprint, ITL P50, ITL P99)

| Metric | Definition | Formula / Measurement Protocol | Why It Matters |
| :--- | :--- | :--- | :--- |
| **KV Cache Size (`B/tok`)** | Exact GPU memory allocated per token across all $L$ layers | $\sum_{l=1}^L \frac{\text{numel}(K_l)\cdot b + \text{numel}(V_l)\cdot b}{B \cdot T}$ | Determines maximum batch size and maximum context length before Out-Of-Memory (OOM). |
| **ITL Mean (`ms`)** | Average wall-clock time to generate a single incremental token | $\frac{1}{N} \sum_{i=1}^N \Delta t_i$ (with `torch.cuda.synchronize()`) | Measures average decoding speed ($\text{Throughput} = 1000 \cdot B / \text{ITL}_{\text{mean}}\text{ tok/s}$). |
| **ITL P50 (`ms`)** | Median (50th percentile) inter-token latency | $\text{Percentile}(\{\Delta t_i\}, 50)$ | Represents typical user-perceived token streaming speed, immune to occasional GC/OS spikes. |
| **ITL P99 (`ms`)** | Tail (99th percentile) inter-token latency | $\text{Percentile}(\{\Delta t_i\}, 99)$ | Critical SLA metric for real-time interactive applications; captures memory-allocator stalls and cache thrashing. |

### 4.2 Language Modeling Metrics (Validation Cross-Entropy & Perplexity)

Given a held-out validation corpus of $N_{\text{val}}$ tokens $(x_1, \dots, x_{N_{\text{val}}})$:

* **Validation Cross-Entropy Loss ($\mathcal{L}_{\text{val}}$):**
  $$\mathcal{L}_{\text{val}} = -\frac{1}{N_{\text{val}}} \sum_{t=1}^{N_{\text{val}}} \log P_\theta(x_t \mid x_{<t})$$
  Measures average next-token surprise in **nats** (natural logarithm). Lower is better.
* **Validation Perplexity ($\text{PPL}$):**
  $$\text{PPL} = \exp(\mathcal{L}_{\text{val}})$$
  Intuitively represents the **effective branching factor**—the number of equally likely candidate tokens the model is uncertain between at each step. A perplexity of `8.0` means the model narrows a 50,257-word vocabulary down to ~8 plausible next words on average.

### 4.3 Generation Quality & Grammar Fluency Evaluation

Low perplexity on teacher-forced validation tokens does not always guarantee coherent free-running generation (due to **exposure bias** and **autoregressive error accumulation**). To replicate the paper's story-completion evaluation without requiring external API keys, the notebook computes:

1. **CoLA Grammatical Acceptability Probability ($p_{\text{CoLA}} \in [0, 1]$):**
   Each generated story is segmented into sentences and scored by `textattack/roberta-base-CoLA` (a RoBERTa classifier fine-tuned on the Corpus of Linguistic Acceptability).
2. **Lexical Diversity (`Distinct-2`) & Degeneration (`4-gram Repetition Rate`):**
   $$\text{Distinct-2} = \frac{|\text{Unique Bigrams}|}{|\text{Total Bigrams}|}, \qquad \text{Rep-4} = 1 - \frac{|\text{Unique 4-grams}|}{|\text{Total 4-grams}|}$$
   Directly penalizes the repetitive loop collapse (`"the the the"`, `"rabbit rabbit"`) observed when low-rank MLA without RoPE is compressed past its information bottleneck.
3. **Composite Grammar Fluency Score ($0\text{–}10$ Scale):**
   $$\text{Fluency}_{0\text{–}10} = \text{clip}\!\left(10 \cdot \bar{p}_{\text{CoLA}} \cdot (1 - 0.75 \cdot \text{Rep-4}) \cdot \min\!\left(1, \frac{\text{Distinct-2}}{0.55}\right), \; 0, \; 10\right)$$
   Produces a calibrated $0\text{–}10$ score analogous to Table 3 in Mehta et al. (2025).

---

## Part V: Practical Guide to Running the Ablation Notebook

### 5.1 Environment & Hardware Setup

* **Recommended Hardware:** NVIDIA GPU with $\ge 8\text{ GB}$ VRAM (T4, L4, RTX 3090/4090, or A100). The notebook automatically selects `bfloat16` on Ampere/Hopper GPUs, `float16` on Turing/Volta GPUs, and `float32` on CPU.
* **Dependencies:** Installed automatically in Cell 1:
  ```bash
  pip install torch transformers datasets tiktoken accelerate pandas matplotlib seaborn tqdm
  ```

### 5.2 Prototype Mode vs. Full Paper-Scale Execution

In **Section 1 (`ExperimentConfig`)** of `SLM_Attention_Ablations_NoRoPE.ipynb`, toggle `fast_prototype_mode`:

| Parameter | `fast_prototype_mode = True` (Default) | `fast_prototype_mode = False` (Paper Scale) |
| :--- | :---: | :---: |
| **Architecture** | `6L-256d` ($H=8, d_k=32$) | `9L-512d` ($H=8, d_k=64$) |
| **Training Dataset** | 15,000 TinyStories | 100,000 TinyStories |
| **Training Steps** | 1,200 steps (`batch_size=32`) | 50,000 steps (`batch_size=128`) |
| **Runtime (Single A100/L4)** | ~4–6 minutes total | ~2–3 hours total |
| **Purpose** | End-to-end verification, latency profiling & pipeline check | Full convergence matching paper's scaling regime |

> **Tip for Server Batched Latency Benchmarking:** To reproduce Figure 1(a) of the paper (where memory bandwidth saturation causes MHA throughput to drop while compressed KV variants scale better), set `bench_batch_size = 32` in `ExperimentConfig`.

### 5.3 Interpreting the Output Artifacts & Failure Modes

Running the notebook produces three primary outputs:
1. **`ablation_results_no_rope.csv`:** Complete quantitative comparison table across `MHA`, `GQA (group=2)`, `GQA (group=4)`, `MQA (group=8)`, and `MLA (r=d, d/2, d/4, d/8)`.
2. **`ablation_dashboard_no_rope.png`:** A 4-panel visual summary showing:
   * *Top-Left:* Validation loss convergence curves over training steps.
   * *Top-Right:* Memory-Quality Pareto Frontier (`KV Bytes/token` vs. `Perplexity`, colored by `Grammar Fluency`).
   * *Bottom-Left:* Inter-Token Latency bar chart comparing `P50` median latency against `P99` tail latency.
   * *Bottom-Right:* Horizontal bar chart of `Grammar Fluency (0–10)` with standard deviation error bars.
3. **Qualitative Story Completions (Section 10):** Side-by-side text continuations from identical prompts (e.g., *"Once upon a time, there was a little rabbit who lived in..."*), allowing direct inspection of:
   * **Coherent, fluent storytelling** (`MHA`, `GQA group=2`, `MLA r=d/2`).
   * **Formulaic / simplified syntax** (`MQA`, `MLA r=d/4`).
   * **Positional confusion & n-gram repetition collapse** (`MLA r=d/8` without RoPE).

---

## References & Further Reading

1. **Mehta, S., Dandekar, R., Dandekar, R., & Panat, S. (2025).** *Latent Multi-Head Attention for Small Language Models.* Proceedings of KDD 2025 Workshop on Inference Optimization for Generative AI (`arXiv:2506.09342v2`).
2. **DeepSeek-AI (2024).** *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model.* (`arXiv:2405.04434`) — Introduces Multi-Head Latent Attention (MLA) and weight absorption.
3. **Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023).** *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* EMNLP 2023 (`arXiv:2305.13245`).
4. **Shazeer, N. (2019).** *Fast Transformer Decoding: One Write-Head is All You Need.* (`arXiv:1911.02150`) — Introduces Multi-Query Attention (MQA).
5. **Eldan, R., & Li, Y. (2023).** *TinyStories: How Small Can Language Models Be and Still Produce Coherent Text?* (`arXiv:2305.07759`).
6. **Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017).** *Attention Is All You Need.* NeurIPS 2017 (`arXiv:1706.03762`).