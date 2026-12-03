# final-gpt

A from-scratch PyTorch implementation of a **decoder-only GPT (Generative Pre-trained Transformer)** language model (~13.7M parameters), complete with GPT-2 BPE tokenization, causal multi-head self-attention, a custom training loop, and autoregressive text generation.

---

## Table of Contents

- [Project Structure & Contents](#project-structure--contents)
- [Model Specifications](#model-specifications)
- [GPT Decoder-Only Architecture: Every Concept Explained](#gpt-decoder-only-architecture-every-concept-explained)
  - [1. Why Decoder-Only?](#1-why-decoder-only)
  - [2. Subword Tokenization (GPT-2 BPE)](#2-subword-tokenization-gpt-2-bpe)
  - [3. Token Embeddings & Learned Positional Embeddings](#3-token-embeddings--learned-positional-embeddings)
  - [4. Scaled Dot-Product Self-Attention (`Head`)](#4-scaled-dot-product-self-attention-head)
  - [5. Causal Masking (Autoregressive Constraint)](#5-causal-masking-autoregressive-constraint)
  - [6. Multi-Head Attention (`MultiHeadAttention`)](#6-multi-head-attention-multiheadattention)
  - [7. Position-Wise Feed-Forward Network (`FeedForward`)](#7-position-wise-feed-forward-network-feedforward)
  - [8. Pre-LayerNorm & Residual Connections (`Block`)](#8-pre-layernorm--residual-connections-block)
  - [9. Language Modeling Head & Cross-Entropy Loss](#9-language-modeling-head--cross-entropy-loss)
  - [10. Autoregressive Generation & Multinomial Sampling](#10-autoregressive-generation--multinomial-sampling)
- [How It Was Implemented (Step-by-Step)](#how-it-was-implemented-step-by-step)
  - [Stage 1: Corpus & Tokenization (`input.txt`, `tokenizer.py`)](#stage-1-corpus--tokenization-inputtxt-tokenizerpy)
  - [Stage 2: Batching & Next-Token Targets (`dataset.py`)](#stage-2-batching--next-token-targets-datasetpy)
  - [Stage 3: Model Architecture & Tensor Shapes (`model.py`)](#stage-3-model-architecture--tensor-shapes-modelpy)
  - [Stage 4: Training Loop & Evaluation (`train.py`)](#stage-4-training-loop--evaluation-trainpy)
  - [Stage 5: Inference & Text Generation (`generate.py`)](#stage-5-inference--text-generation-generatepy)
- [Getting Started](#getting-started)

---

## Project Structure & Contents

| File | Purpose |
| :--- | :--- |
| `input.txt` | Raw training text corpus (11 short sentences used to train and test the model). |
| `tokenizer.py` | Loads Hugging Face's `GPT2Tokenizer` (`"gpt2"`), encodes `input.txt` into integer token IDs, and stores them in a 1D `torch.long` tensor `data`. |
| `dataset.py` | Splits `data` into 90% training and 10% validation sets and defines `get_batch(split)` to sample random `(x, y)` sequence pairs (`block_size = 6`, `batch_size = 4`). |
| `model.py` | Full PyTorch implementation of the decoder-only Transformer (`Head`, `MultiHeadAttention`, `FeedForward`, `Block`, `GPTLanguageModel`). |
| `train.py` | Trains `GPTLanguageModel` with `AdamW`, periodically evaluates train/val loss via `estimate_loss()`, and saves trained weights to `gpt_model.pth`. |
| `generate.py` | Loads `gpt_model.pth`, encodes the prompt `"bhavik"`, generates 50 new tokens autoregressively, and decodes the output text. |
| `gpt_model.pth` | Saved `state_dict` checkpoint (~52.6 MB) produced by `train.py`. |
| `src/final_gpt/__init__.py` | Package entry point (`main()`) scaffolded by `uv`. |
| `pyproject.toml` | Project metadata and dependencies (`torch>=2.15.0`, `transformers>=5.24.1`, Python `>=3.14`). |
| `uv.lock` | Locked dependency tree for reproducible `uv` environments. |
| `.python-version` | Pinned Python version for the workspace. |
| `.gitignore` | Excludes `__pycache__/`, build artifacts, and `.venv`. |

---

## Model Specifications

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| `vocab_size` | `50257` | Standard GPT-2 BPE vocabulary size |
| `embedding_dim` | `128` | Hidden dimension ($C$) of token/position embeddings and Transformer blocks |
| `block_size` (model) | `64` | Maximum context window length supported by positional embeddings & causal mask |
| `block_size` (dataset) | `6` | Sequence length ($T$) sampled per training batch in `dataset.py` |
| `batch_size` | `4` | Number of independent sequences ($B$) per training step |
| `num_heads` | `4` | Attention heads per block (`head_size = 128 // 4 = 32`) |
| `num_layers` | `4` | Number of stacked Transformer decoder blocks |
| `dropout` | `0.1` | Dropout probability applied in attention, projections, and FFN |
| **Total Parameters** | **`13,716,049`** | ~13.7M trainable parameters |

---

## GPT Decoder-Only Architecture: Every Concept Explained

```text
Input Token IDs (B, T)
   │
   ├──► Token Embedding (vocab_size=50257 -> 128)
   ├──► Position Embedding (block_size=64 -> 128)
   │
   ▼  (tok_emb + pos_emb) -> (B, T, 128)
┌─────────────────────────────────────────────┐
│  Transformer Decoder Block (x 4 layers)     │
│                                             │
│   x ──► LayerNorm ──► Masked Multi-Head     │
│   │                   Self-Attention (4x32) │
│   │                         │               │
│   └──────────── (+) ◄───────┘               │
│                  │                          │
│                  ▼                          │
│   x ──► LayerNorm ──► Feed-Forward Network  │
│   │                   (128 -> 512 -> 128)   │
│   │                         │               │
│   └──────────── (+) ◄───────┘               │
└─────────────────────────────────────────────┘
   │
   ▼
Final LayerNorm (128)
   │
   ▼
Linear LM Head (128 -> 50257) ──► Logits (B, T, 50257)
```

### 1. Why Decoder-Only?

The original Transformer (Vaswani et al., 2017) had two halves:
- **Encoder**: Bidirectional self-attention over a source sequence (used in BERT).
- **Decoder**: Masked (causal) self-attention + cross-attention to the encoder (used for sequence-to-sequence translation).

**GPT (Generative Pre-trained Transformer)** drops the encoder and cross-attention entirely, keeping only a stack of **decoder blocks**. Because language modeling is framed as **next-token prediction**:

$$P(x_1, x_2, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \dots, x_{t-1})$$

each token at position $t$ only needs to attend to itself and earlier tokens ($1 \dots t-1$). This single-objective design scales cleanly and allows the same architecture to perform both training (parallel over all $T$ positions) and generation (one token at a time).

### 2. Subword Tokenization (GPT-2 BPE)

Neural networks cannot process raw strings directly—they require integer indices. Rather than splitting by characters (too long sequences) or whole words (huge vocabulary and out-of-vocabulary failures), GPT-2 uses **Byte-Pair Encoding (BPE)** with `vocab_size = 50,257`. Common words stay whole, while rare words are broken into subword pieces. Every character or word can be represented without an `<UNK>` token.

### 3. Token Embeddings & Learned Positional Embeddings

Each token ID $i \in [0, 50256]$ is mapped to a dense `128`-dimensional vector via `nn.Embedding(vocab_size, embedding_dim)`.

However, self-attention is **permutation-equivariant**—without position information, `"The cat likes dog"` and `"dog likes cat The"` would look identical to attention. To inject order, GPT learns a second embedding table `nn.Embedding(block_size, embedding_dim)` for positions $0, 1, \dots, T-1$. Both vectors are summed:

$$x = \text{tok\_emb}(\text{idx}) + \text{pos\_emb}([0, 1, \dots, T-1])$$

### 4. Scaled Dot-Product Self-Attention (`Head`)

Self-attention lets every token gather context from previous tokens. Each token vector $x_t \in \mathbb{R}^{128}$ is projected into three representations of size `head_size = 32` (with `bias=False`):
- **Query ($Q$)**: *"What am I looking for?"*
- **Key ($K$)**: *"What information do I contain?"*
- **Value ($V$)**: *"What content do I pass along if attended to?"*

Attention scores are computed by taking the dot product between every query and key, then scaling by $\frac{1}{\sqrt{d_k}}$ (`k.shape[-1] ** -0.5`):

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}} + M_{\text{causal}}\right) V$$

**Why scale by $\frac{1}{\sqrt{d_k}}$?** When $d_k$ is large, dot products grow in variance. Large magnitudes push `softmax` into regions with tiny gradients (saturation). Dividing by $\sqrt{d_k}$ keeps the variance around $1$, ensuring healthy gradient flow.

### 5. Causal Masking (Autoregressive Constraint)

During training, the model sees the entire sequence `x` of length $T$ at once. To prevent token $t$ from "cheating" by looking at future tokens $t+1, \dots, T-1$, `Head` registers a lower-triangular matrix `tril` (`torch.tril(torch.ones(block_size, block_size))`) as a non-trainable buffer.

Before `softmax`, all upper-triangular entries (`tril[:T, :T] == 0`) are replaced with $-\infty$ (`float("-inf")`). Since $e^{-\infty} = 0$, future tokens receive **exact zero attention weight**, preserving causality.

### 6. Multi-Head Attention (`MultiHeadAttention`)

A single attention head only computes one set of attention weights per token. **Multi-Head Attention** runs `num_heads = 4` independent `Head` modules in parallel, each operating in a `32`-dimensional subspace (`128 // 4 = 32`). This allows different heads to specialize (e.g., syntax, local bigrams, entity references).

Their outputs are concatenated back to `128` dimensions (`4 * 32`), passed through a learned linear output projection (`self.projection`), and regularized with `Dropout(0.1)`.

### 7. Position-Wise Feed-Forward Network (`FeedForward`)

While attention mixes information **across tokens**, the Feed-Forward Network (FFN) processes each token **independently** to transform the gathered representation:
1. Linear expansion: `128 -> 512` (`4 * embedding_dim`)
2. Non-linear activation: `ReLU()`
3. Linear projection back: `512 -> 128`
4. Regularization: `Dropout(0.1)`

### 8. Pre-LayerNorm & Residual Connections (`Block`)

Deep networks suffer from vanishing/exploding gradients. Each `Block` uses two key stabilization techniques:
- **Residual (Skip) Connections**: `x = x + sublayer(x)` creates a direct gradient highway from the loss back to early layers.
- **Pre-LayerNorm (`Pre-LN`)**: `LayerNorm` is applied *before* the attention and FFN sublayers (`self.ln1(x)` and `self.ln2(x)`), rather than after. Pre-LN stabilizes training without requiring a complex learning-rate warmup schedule. A `final_ln` is also applied after all 4 blocks.

### 9. Language Modeling Head & Cross-Entropy Loss

After the final `LayerNorm`, `lm_head` (`nn.Linear(128, 50257)`) projects each token's hidden state into unnormalized scores (**logits**) over the entire 50,257-token vocabulary.

When `targets` are provided during training, `logits` of shape `(B, T, vocab_size)` and `targets` of shape `(B, T)` are flattened to `(B * T, vocab_size)` and `(B * T,)` and passed to `F.cross_entropy`, which combines `LogSoftmax` and negative log-likelihood loss.

### 10. Autoregressive Generation & Multinomial Sampling

Generation runs inside `@torch.no_grad()` (no gradient tracking needed) in a loop for `max_new_tokens` steps:
1. **Crop context**: Slice `idx[:, -block_size:]` so the sequence never exceeds the 64-token positional embedding limit.
2. **Forward pass**: Compute logits for the current sequence.
3. **Select last step**: Extract `logits[:, -1, :]` (the prediction for the next token).
4. **Convert to probabilities**: Apply `F.softmax(logits, dim=-1)`.
5. **Sample**: Draw the next token `idx_next` using `torch.multinomial(probs, num_samples=1)` for stochastic variety rather than greedy argmax.
6. **Append**: Concatenate `idx_next` onto `idx` along `dim=1` and repeat.

---

## How It Was Implemented (Step-by-Step)

### Stage 1: Corpus & Tokenization (`input.txt`, `tokenizer.py`)

- `input.txt` holds 11 plain-text lines (e.g., `"The cat is sitting on the mat."`, `"bhavik is iiit dharwad student"`).
- `tokenizer.py` initializes `GPT2Tokenizer.from_pretrained("gpt2")`, reads `input.txt`, calls `tokenizer.encode(text)`, and wraps the resulting IDs in `data = torch.tensor(tokens, dtype=torch.long)`.

### Stage 2: Batching & Next-Token Targets (`dataset.py`)

- `dataset.py` imports `data` from `tokenizer.py` and performs a 90% / 10% split (`split_index = int(0.9 * len(data))`).
- `get_batch(split)` samples `batch_size = 4` random starting indices `ix` from `[0, len(source) - block_size - 1)` and stacks:
  - `x`: slices `source[i : i + block_size]` of shape `(4, 6)`
  - `y`: slices `source[i + 1 : i + block_size + 1]` of shape `(4, 6)` (shifted right by 1 token, so every position in `x` predicts the next token in `y`).

### Stage 3: Model Architecture & Tensor Shapes (`model.py`)

Tracing a single batch `x` of shape `(B=4, T=6)` through `GPTLanguageModel.forward(idx, targets)`:

1. `tok_emb = self.token_embedding(idx)` → `(4, 6, 128)`
2. `pos_emb = self.position_embedding(torch.arange(T))` → `(6, 128)`
3. `x = tok_emb + pos_emb` (broadcast over batch) → `(4, 6, 128)`
4. `x = self.blocks(x)` passes through 4 `Block` layers → `(4, 6, 128)`
   - Inside each `Head`: `q, k, v` are `(4, 6, 32)`, `wei = q @ k^T * 32^-0.5` is `(4, 6, 6)`, causal mask `self.tril[:T, :T]` dynamically adapts to `T=6` even though `tril` is allocated at `64x64`.
   - `MultiHeadAttention` concatenates 4 heads → `(4, 6, 128)` and projects → `(4, 6, 128)`.
   - `FeedForward` expands `(4, 6, 128)` → `(4, 6, 512)` → `(4, 6, 128)`.
5. `x = self.final_ln(x)` → `(4, 6, 128)`
6. `logits = self.lm_head(x)` → `(4, 6, 50257)`
7. Flattened cross-entropy computes scalar `loss`.

### Stage 4: Training Loop & Evaluation (`train.py`)

- Automatically selects `"cuda"` if available, otherwise `"cpu"`.
- Uses `torch.optim.AdamW` with `lr = 3e-4` for `max_iters = 3000` steps.
- Every `300` steps (`eval_interval`), `estimate_loss()` switches the model to `model.eval()`, averages loss over `eval_iters = 50` batches for both `"train"` and `"val"` splits without gradients, prints the losses, and restores `model.train()`.
- Clears gradients efficiently with `optimizer.zero_grad(set_to_none=True)`, backpropagates with `loss.backward()`, and updates weights with `optimizer.step()`.
- Saves the final parameters with `torch.save(model.state_dict(), "gpt_model.pth")`.

### Stage 5: Inference & Text Generation (`generate.py`)

- Instantiates `GPTLanguageModel`, loads `gpt_model.pth` with `map_location=device`, and sets `model.eval()`.
- Encodes the seed prompt `"bhavik"` into a `(1, T_prompt)` tensor.
- Calls `model.generate(context, max_new_tokens=50)` and decodes the generated token IDs back into readable text with `tokenizer.decode(...)`.

---

## Getting Started

### Prerequisites

- Python `>= 3.14`
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`

### 1. Install Dependencies

```bash
uv sync
```

### 2. Inspect Tokenization (Optional)

```bash
uv run python tokenizer.py
```

### 3. Train the Model

```bash
uv run python train.py
```

This trains the 13.7M-parameter model for 3,000 iterations and writes `gpt_model.pth`.

### 4. Generate Text

```bash
uv run python generate.py
```

Loads `gpt_model.pth` and generates 50 new tokens starting from the prompt `"bhavik"`.
