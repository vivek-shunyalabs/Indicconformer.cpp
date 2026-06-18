# IndicConformer.cpp

C++ inference port of AI4Bharat's [IndicConformer-600M-multilingual](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) speech recognition model (22 Indian languages), built on the [parakeet.cpp](https://github.com/mudler/parakeet.cpp) / ggml engine.

## Features

- **Zero-cost language identification (LID)** — CTC full-sum softmax LID on existing logits (~1 µs overhead, no separate model)
- **`--lang auto`** — automatically detects the spoken language from CTC logits (88-100% accuracy for non-confusable languages)
- **Devanagari cluster fallback** — Hindi is used as default when LID detects a confusable Devanagari-script language (the 22-way LID is impossible for acoustically identical pairs like Hindi/Urdu)
- **Per-language CTC masking** — restricts decoding to the detected language's 256-token vocabulary block

## Quick start

### Build

```bash
cmake -B build -DPARAKEET_BUILD_CLI=ON -DGGML_NATIVE=ON && cmake --build build -j
```

### Convert an IndicConformer ONNX model to GGUF

```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install onnx gguf
# The model is auto-downloaded from HuggingFace
.venv/bin/python scripts/convert_indic_onnx_to_gguf.py
# Output: models/indic_conformer.gguf (+ streaming variant)
```

### Transcribe with automatic language detection

```bash
./build/examples/cli/parakeet-cli transcribe --model models/indic_conformer.gguf \
  --input speech.wav --decoder ctc --lang auto
```

### Specify language explicitly

```bash
./build/examples/cli/parakeet-cli transcribe --model models/indic_conformer.gguf \
  --input speech.wav --decoder ctc --lang hi
```

## Language detection (CTC Logit LID)

After the CTC decoder computes log-softmax over all 5633 tokens (22 languages × 256 + blank), the LID sums `exp(logit)` per 256-token language block across all encoder frames and picks the language with the highest total probability mass.

| Language Group | Languages | Accuracy |
|----------------|-----------|----------|
| Dravidian | ml, ta, te, kn | 96-100% |
| Eastern | as, bn, or | 88-98% |
| Western | gu, pa | 92-98% |
| Devanagari cluster | hi, mr, kok, sd, sa, ne, mai, doi, ks, ur | fallback to Hindi |

Languages in the Devanagari cluster are acoustically and lexically similar (Hindi/Urdu are the same spoken Hindustani). The LID correctly detects the cluster, and Hindi is used as the decoding language. Users can override with `--lang <code>` for any specific language.

## Language codes

```
as, bn, brx, doi, gu, hi, kn, kok, ks, mai,
ml, mr, mni, ne, or, pa, sa, sat, sd, ta, te, ur
```

## Files

| Path | Purpose |
|------|---------|
| `scripts/convert_indic_onnx_to_gguf.py` | ONNX → GGUF converter for IndicConformer |
| `src/model.cpp` | LID detection + language masking logic |
| `src/model.hpp` | `kLangAuto` sentinel (-2) |
| `src/ctc_decoder.cpp` | CTC head with language block masking |

## Upstream

Based on [parakeet.cpp](https://github.com/mudler/parakeet.cpp) by the LocalAI team (MIT license). See `AGENTS.md` and `docs/` for full documentation.
