# Strata on 4x Tesla P40

This fork tunes Strata for four Tesla P40 cards (sm_61, CUDA 12.9, Windows). Tokens per second, measured on engine 0.1.90,
original setup (engine 0.1.77 for Qwen4, 0.1.73 for Qwen3.8) against this fork, same session, replies identical:

| Model | Request | Original | This fork |
| --- | --- | ---: | ---: |
| Qwen4 35B-A3B Q4_K_M | temperature 0 | 56.3 | 72.7 |
| Qwen4 35B-A3B Q4_K_M | thinking on, temperature 1.0 | 53.1 | 66.9 |
| Qwen3.8 Flash-Next IQ3_XXS | temperature 0 | 40.6 | 52.7 |
| Qwen3.8 Flash-Next IQ3_XXS | thinking on, temperature 1.0 | 32.2 | 38.8 |
| Qwen3.8 Flash-Next IQ3_XXS | thinking off, temperature 0.7 | 39.4 | 38.2 |

The last row gains nothing: with thinking off the server adds a presence penalty, and penalised requests decode serially.

Muse-Glimmer 1.5 30B (Q4_K_P, Q8_0 drafter, engine 0.1.98, 65K context, temperature 0, 200 tokens a reply): 4.6 tokens per
second as published, about 21 with this fork, on two cards (about 20 at temperature 1.0). Prompts read at about 210 tokens per second.

## What is different

- A faster Q8_0 matrix kernel for Pascal (`engine/src/kernels/cuda/q8_p40.cuh`), bit-identical to the generic one.
  `STRATA_Q8_P40=0` turns it off; `p40\parity.bat` checks it.
- A faster Q8_0 hyper-connection down projection on sm_61. `STRATA_GR_Q8_DOWN_MODE=0` turns it off.
- The output head can be split with an idle card in a layer split: `STRATA_PEER_HEAD_SPLIT=1` and
  `STRATA_PEER_HEAD_DEVICE=N`. Drafting then needs `--mtp-draft-vocab`.
- The configs set `STRATA_PEER_NO_P2P=0`. Since 0.2.45 Strata turns direct card-to-card copies off on Pascal, because some
  consumer and mining cards on risers stall or corrupt them; the split output head needs them. Checked on 4x P40 without
  NVLink: replies identical. Remove the line if your cards hang or answer differently.
- `STRATA_PASCAL_DP4A` is off by default on sm_61. Its Q4_K kernel rounds differently, so Qwen3.8 replies depended on the
  verify window's size.
- Muse-Glimmer (`engine/src/glimmer`):
  - `glimmer_p40_t16.cuh`: Q5_K, Q6_K and Q8_0 kernels for Pascal that read the weights once per 16 tokens, not once per 3.
    `STRATA_GLIMMER_P40=0` turns them off.
  - `--tp 1` (two cards sharing every layer) gave garbage on cards without tensor cores: the attention used the whole
    model's head count on each card. Fixed; 24 greedy tokens equal one card's on three prompts.
  - An mmproj whose patch embedding is stored as F16 now loads.
- Tuned settings: overlapping windows across the cards, lazy drafts, 1-2K prompt chunks and an Italian draft vocabulary
  (`draft_vocab_it.bin`, Qwen tokenizer; for another language build your own with `terminal/tools/draft_vocab.py`).

## Use

1. Clone this repository as `STRATA_ROOT\strata-p40`, with the CUDA 12.9 toolkit in `STRATA_ROOT\CUDA`.
2. Build: `p40\build.bat 10 engine-p40` for Qwen4 35B, `p40\build.bat 10 engine-p40-qwen38 flash_next` for Qwen3.8.
   The engine goes to `STRATA_ROOT\out`.
3. Copy `qwen4-35b.example.json` to `strata-qwen4-p40.json` (or `qwen3.8-flash-next.example.json` to
   `strata-qwen38-p40.json`) and replace `STRATA_ROOT` and `MODEL_DIR` with your folders. Git ignores the copies.
4. Start Qwen4 with `p40\start-qwen4-p40.bat`. Compare settings with `p40\bench.py`.

Muse-Glimmer: build with `p40\build-glimmer.bat`, export the tokenizer with
`strata-glimmer.exe --export-tokenizer MODEL_DIR\model.gguf MODEL_DIR\tokenizer`, copy `muse-glimmer-1.5-30b.example.json`
to `strata-glimmer-p40.json` and replace the folders. Then, from `STRATA_ROOT\app\terminal`:
`python serve\server.py --engine strata --config STRATA_ROOT\strata-p40\p40\strata-glimmer-p40.json`.
