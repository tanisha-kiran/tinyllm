# TinyLLM

A minimal large language model built from scratch in PyTorch, featuring modern architecture components like Grouped Query Attention (GQA), RoPE positional embeddings, SwiGLU activations, and RMSNorm.

---

## Project Structure

```
tinyllm/
├── model.py          # TinyLLM model architecture
├── run.py            # Interactive chat interface
├── tiny_llm.pt       # Trained model checkpoint
└── tokenizer/
    ├── vocab.json    # BPE tokenizer vocabulary
    └── merges.txt    # BPE merge rules
```

---

## Architecture

TinyLLM uses a decoder-only transformer with the following components:

| Component | Details |
|---|---|
| Positional Encoding | Rotary Position Embeddings (RoPE) |
| Attention | Grouped Query Attention (GQA) |
| Activation | SwiGLU |
| Normalization | RMSNorm |
| Tokenizer | Byte-Level BPE |

### Model Config Keys

The checkpoint's `config` dict should contain:

```python
{
    "vocab_size": int,      # tokenizer vocabulary size
    "d_model": int,         # embedding dimension
    "n_heads": int,         # number of query heads
    "n_kv_heads": int,      # number of key/value heads (≤ n_heads)
    "n_layers": int,        # number of transformer blocks
    "d_ff": int,            # feedforward hidden dimension
    "max_seq_len": int      # maximum sequence length
}
```

---

## Setup

### Prerequisites

- Python 3.12+
- WSL (Ubuntu) or Linux recommended

### 1. Create a virtual environment

```bash
python -m venv .pink
source .pink/bin/activate
```

### 2. Install dependencies

```bash
pip install torch tokenizers
```

### 3. Add your checkpoint and tokenizer

Place the following files in the project root:

- `tiny_llm.pt` — trained model checkpoint
- `tokenizer/vocab.json` — tokenizer vocabulary
- `tokenizer/merges.txt` — tokenizer merge rules

---

## Running

```bash
source .pink/bin/activate
python run.py
```

You'll see:

```
Loading model...
Model ready!

Type a prompt and press Enter. Ctrl+C to quit.

You: 
```

Type any prompt and the model will generate a response. Press `Ctrl+C` to exit.

---

## Generation Parameters

In `run.py`, the `generate()` function accepts:

| Parameter | Default | Description |
|---|---|---|
| `prompt` | — | Input text string |
| `max_new` | `200` | Maximum new tokens to generate |
| `temperature` | `0.8` | Sampling temperature (higher = more random) |

---

## VS Code + WSL Setup

If using VS Code with WSL:

1. Open your project folder in WSL terminal and run `code .`
2. VS Code will reopen in WSL mode (check bottom-left corner shows `WSL: Ubuntu`)
3. Press `Ctrl+Shift+P` → **Python: Select Interpreter** → select `.pink`

This ensures Pylance resolves `torch` and `tokenizers` correctly and eliminates import warnings.

---

## Known Limitations

- No GPU support configured (runs on CPU by default)
- No chat history — each prompt is treated independently
- Sequence is truncated to `max_seq_len` during generation to prevent RoPE index overflow

---
video demo - https://x.com/tk09090005/status/2048852019402899903
---
