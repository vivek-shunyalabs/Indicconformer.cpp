#!/usr/bin/env python3
"""Convert AI4Bharat IndicConformer .nemo checkpoint to GGUF.

Reads a .nemo archive (tar with model_config.yaml + model_weights.ckpt) and writes
a metadata-driven GGUF with verbatim NeMo state_dict tensor names, ready for
the parakeet.cpp C++ engine with the "indic_conformer" arch path.

The IndicConformer architecture (ConformerEncoder) is structurally identical to
FastConformer/Parakeet at the tensor level - same encoder layer layout, same
subsampling dw_striding, same prediction net. The key differences are:

  1. Per-language multilingual joint output layers
     (joint.joint_net.2.{lang}.weight/.bias instead of single joint.joint_net.2.weight)
  2. Conv1D CTC decoder head (ctc_decoder.decoder_layers.0.weight instead of
     ctc_decoder.ctc_conv.*)
  3. Larger vocabulary (5632) + 22-language multisoftmax support

Output GGUF metadata uses the "indic_conformer" architecture prefix.
"""
import argparse
import json
import pathlib
import re
import sys
import tarfile
import tempfile
import warnings
import yaml

warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np

try:
    import gguf
except ImportError as e:
    print(f"converter: missing dependency 'gguf': {e}", file=sys.stderr)
    sys.exit(2)

try:
    import torch
except ImportError as e:
    print(f"converter: missing dependency 'torch': {e}", file=sys.stderr)
    sys.exit(2)


# Quantization allowlist - same policy as parakeet.cpp (only linear
# ggml_mul_mat-consumed weights). The encoder layers are identical to Parakeet:
# FFN, attention, subsampling out, joint enc/pred projections.
_QUANTIZABLE_PATTERNS = [
    r"^encoder\.layers\.\d+\.feed_forward[12]\.linear[12]\.weight$",
    r"^encoder\.layers\.\d+\.self_attn\.linear_(q|k|v|out|pos)\.weight$",
    r"^encoder\.pre_encode\.out\.weight$",
    r"^joint\.enc\.weight$",
    r"^joint\.pred\.weight$",
]
_QUANTIZABLE_RE = [re.compile(p) for p in _QUANTIZABLE_PATTERNS]


def should_quantize(name, shape, dtype):
    if dtype == "f32":
        return None
    if not any(rx.match(name) for rx in _QUANTIZABLE_RE):
        return None
    if len(shape) < 2 or shape[0] < 32 or shape[1] < 32:
        return None
    if dtype == "f16":
        return gguf.GGMLQuantizationType.F16
    if dtype == "q8_0":
        if shape[0] % 32 != 0:
            return None
        return gguf.GGMLQuantizationType.Q8_0
    return None


def load_nemo(nemo_path):
    """Load a .nemo archive and return (config_dict, state_dict)."""
    with tarfile.open(nemo_path, "r") as tar:
        # Read model_config.yaml
        config_member = None
        ckpt_member = None
        for m in tar.getmembers():
            if m.name.endswith("model_config.yaml"):
                config_member = m
            elif m.name.endswith("model_weights.ckpt"):
                ckpt_member = m

        if config_member is None:
            raise ValueError("model_config.yaml not found in .nemo archive")
        if ckpt_member is None:
            raise ValueError("model_weights.ckpt not found in .nemo archive")

        config = yaml.safe_load(tar.extractfile(config_member))

        # Extract checkpoint to temp file for torch loading
        with tempfile.NamedTemporaryFile(suffix=".ckpt") as tmp:
            tmp.write(tar.extractfile(ckpt_member).read())
            tmp.flush()
            state_dict = torch.load(tmp.name, map_location="cpu", weights_only=True)

    return config, state_dict


def get_language_keys(config):
    """Extract the list of language codes from the joint config."""
    joint_cfg = config.get("joint", {})
    lang_keys = joint_cfg.get("language_keys", [])
    if not lang_keys:
        # Try alternate location
        lang_keys = joint_cfg.get("vocabulary", [])
    return lang_keys


def main():
    ap = argparse.ArgumentParser(
        description="Convert IndicConformer .nemo to GGUF"
    )
    ap.add_argument("--model", required=True, help="Path to .nemo file")
    ap.add_argument("--output", required=True, help="Output .gguf path")
    ap.add_argument(
        "--dtype",
        choices=["f32", "f16", "q8_0"],
        default="f32",
        help="quantization for allowlisted linear weights",
    )
    args = ap.parse_args()

    print(f"Loading {args.model}...")
    config, state_dict = load_nemo(args.model)

    # Extract architecture config
    enc_cfg = config.get("encoder", {})
    preproc_cfg = config.get("preprocessor", {})
    dec_cfg = config.get("decoder", {}).get("prednet", {})
    joint_cfg = config.get("joint", {}).get("jointnet", {})
    feat_cfg = preproc_cfg

    d_model = int(enc_cfg.get("d_model", 1024))
    n_layers = int(enc_cfg.get("n_layers", 24))
    n_heads = int(enc_cfg.get("n_heads", 8))
    ff_exp = int(enc_cfg.get("ff_expansion_factor", 4))
    ff_dim = d_model * ff_exp
    conv_kernel = int(enc_cfg.get("conv_kernel_size", 9))
    feat_in = int(enc_cfg.get("feat_in", 80))
    subsampling_factor = int(enc_cfg.get("subsampling_factor", 8))
    subsampling_conv_channels = int(enc_cfg.get("subsampling_conv_channels", 256))
    xscaling = bool(enc_cfg.get("xscaling", True))
    pos_emb_max_len = int(enc_cfg.get("pos_emb_max_len", 5000))

    # Preprocessor parameters from featurizer
    n_mels = int(feat_cfg.get("features", 80))
    n_fft = int(feat_cfg.get("n_fft", 512))
    win_length = int(feat_cfg.get("win_length", int(0.025 * 16000)))
    hop_length = int(feat_cfg.get("hop_length", int(0.01 * 16000)))
    sample_rate = int(feat_cfg.get("sample_rate", 16000))
    window_stride = feat_cfg.get("window_stride", 0.01)
    window_size = feat_cfg.get("window_size", 0.025)

    # Read vocab size from decoder config
    vocab_size = int(config.get("decoder", {}).get("vocab_size", 5632))
    pred_hidden = int(dec_cfg.get("pred_hidden", 640))
    pred_rnn_layers = int(dec_cfg.get("pred_rnn_layers", 2))
    joint_hidden = int(joint_cfg.get("joint_hidden", 640))
    joint_activation = str(joint_cfg.get("activation", "relu"))

    # Language keys
    lang_keys = get_language_keys(config)
    print(f"  Languages ({len(lang_keys)}): {', '.join(lang_keys)}")

    # Write GGUF
    writer = gguf.GGUFWriter(args.output, "parakeet")

    # Architecture metadata
    writer.add_string("general.name", str(config.get("model_name", "IndicConformer-600M-Multi")))
    writer.add_string("parakeet.arch", "hybrid_rnnt_ctc")
    writer.add_bool("indic.present", True)

    # Encoder (uses parakeet.* prefix to reuse existing model_loader fields)
    writer.add_uint32("parakeet.encoder.feat_in", feat_in)
    writer.add_uint32("parakeet.encoder.d_model", d_model)
    writer.add_uint32("parakeet.encoder.n_layers", n_layers)
    writer.add_uint32("parakeet.encoder.n_heads", n_heads)
    writer.add_uint32("parakeet.encoder.ff_dim", ff_dim)
    writer.add_uint32("parakeet.encoder.conv_kernel", conv_kernel)
    writer.add_string("parakeet.encoder.conv_norm_type",
                      str(enc_cfg.get("conv_norm_type", "batch_norm")))
    writer.add_uint32("parakeet.encoder.subsampling_factor", subsampling_factor)
    writer.add_uint32("parakeet.encoder.subsampling_conv_channels", subsampling_conv_channels)
    writer.add_bool("parakeet.encoder.xscaling", xscaling)
    writer.add_uint32("parakeet.encoder.pos_emb_max_len", pos_emb_max_len)
    writer.add_bool("parakeet.encoder.use_bias", bool(enc_cfg.get("use_bias", True)))

    # Preprocessor (parakeet.* prefix)
    writer.add_uint32("parakeet.preprocessor.sample_rate", sample_rate)
    writer.add_uint32("parakeet.preprocessor.n_mels", n_mels)
    writer.add_uint32("parakeet.preprocessor.n_fft", n_fft)
    writer.add_uint32("parakeet.preprocessor.win_length", win_length)
    writer.add_uint32("parakeet.preprocessor.hop_length", hop_length)
    writer.add_float32("parakeet.preprocessor.preemph",
                       float(feat_cfg.get("preemph", 0.0)))
    writer.add_float32("parakeet.preprocessor.mag_power",
                       float(feat_cfg.get("mag_power", 2.0)))
    writer.add_string("parakeet.preprocessor.normalize",
                      str(feat_cfg.get("normalize", "per_feature")))
    writer.add_float32("parakeet.preprocessor.log_zero_guard",
                       float(feat_cfg.get("log_zero_guard", 2 ** -24)))

    # Vocabulary (parakeet.* prefix)
    writer.add_uint32("parakeet.vocab_size", vocab_size)
    writer.add_uint32("parakeet.blank_id", vocab_size)

    # IndicConformer-specific extras (indic.* prefix)
    writer.add_uint32("indic.num_languages", len(lang_keys))
    writer.add_array("indic.language_keys", lang_keys)

    # Decoder (transducer) - parakeet.* prefix
    writer.add_uint32("parakeet.decoder.pred_hidden", pred_hidden)
    writer.add_uint32("parakeet.decoder.pred_rnn_layers", pred_rnn_layers)
    writer.add_uint32("parakeet.joint.joint_hidden", joint_hidden)
    writer.add_string("parakeet.joint.activation", joint_activation)
    writer.add_uint32("parakeet.decoding.max_symbols", 10)

    # Tokenizer pieces (parakeet.* prefix to reuse existing code)
    joint_vocab = config.get("joint", {}).get("vocabulary", [])
    if joint_vocab:
        pieces = [str(p) for p in joint_vocab]
        writer.add_array("parakeet.tokenizer.pieces", pieces)

    # Per-language output: each lang has weight [V_per_lang, joint_hidden] and
    # bias [V_per_lang]. We store the NUMBER of output classes per language
    # (should be 257 = 256 tokens + blank for each).
    if lang_keys:
        sample_w = state_dict.get(f"joint.joint_net.2.{lang_keys[0]}.weight")
        if sample_w is not None:
            writer.add_uint32("indic.joint.num_output_classes", sample_w.shape[0])

    # Tensors: verbatim NeMo state_dict names. Write ALL tensors, the C++ loader
    # will use what it needs and ignore the rest.
    written = 0
    quantized = 0
    keep_buffers = {"preprocessor.featurizer.fb", "preprocessor.featurizer.window"}

    for name, t in state_dict.items():
        if name.startswith("preprocessor.") and name not in keep_buffers:
            continue
        if not hasattr(t, "detach"):
            continue
        arr = t.detach().cpu().float().numpy()
        if arr.ndim == 0:
            continue
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        ggml_ne = list(arr.shape[::-1])
        qtype = should_quantize(name, ggml_ne, args.dtype)
        if qtype is None:
            writer.add_tensor(name, arr)
        else:
            raw = gguf.quantize(arr, qtype)
            writer.add_tensor(name, raw, raw_shape=raw.shape, raw_dtype=qtype)
            quantized += 1
        written += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"wrote {args.output}: arch=indic_conformer vocab={vocab_size} "
          f"langs={len(lang_keys)} tensors={written} dtype={args.dtype} "
          f"quantized={quantized}")


if __name__ == "__main__":
    main()
