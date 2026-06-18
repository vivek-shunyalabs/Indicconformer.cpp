#!/usr/bin/env python3
"""Convert AI4Bharat IndicConformer ONNX components to GGUF.

Extracts weights from the individual ONNX component files shipped by the
HF model (ai4bharat/indic-conformer-600m-multilingual) and writes a
metadata-driven GGUF with verbatim NeMo state_dict tensor names.

ONNX stores linear weights as MatMul initializers (W^T). We trace each
MatMul through the graph to find the Add(bias) consumer and derive the
correct NeMo tensor name (e.g. encoder.layers.0.feed_forward1.linear1.weight).
Named initializers (LayerNorm, Conv, bias, batch_norm, pos_bias) are kept
verbatim with 'encoder.' prefix added where needed.

Tensor name convention: verbatim NeMo state_dict keys (no renaming).
"""
import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np

try:
    import onnx
    from onnx import numpy_helper
except ImportError as e:
    print(f"converter: missing dependency 'onnx': {e}", file=sys.stderr)
    sys.exit(2)

try:
    import gguf
except ImportError as e:
    print(f"converter: missing dependency 'gguf': {e}", file=sys.stderr)
    sys.exit(2)


_QUANTIZABLE_PATTERNS = [
    r"^encoder\.layers\.\d+\.feed_forward[12]\.linear[12]\.weight$",
    r"^encoder\.layers\.\d+\.self_attn\.linear_(q|k|v|out|pos)\.weight$",
    r"^encoder\.pre_encode\.out\.weight$",
    r"^joint\.enc\.weight$",
    r"^joint\.pred\.weight$",
]
_QUANTIZABLE_RE = [re.compile(p) for p in _QUANTIZABLE_PATTERNS]

# Per-layer linear weight positions (9 per layer)
LINEAR_POSITIONS = [
    "feed_forward1.linear1",
    "feed_forward1.linear2",
    "self_attn.linear_q",
    "self_attn.linear_k",
    "self_attn.linear_v",
    "self_attn.linear_out",
    "self_attn.linear_pos",
    "feed_forward2.linear1",
    "feed_forward2.linear2",
]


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


def cmap_asset_dir(hf_snapshot):
    """Copy assets directory, resolving symlinks for ONNX external data."""
    dst = tempfile.mkdtemp(prefix="indic_assets_")
    src = os.path.join(hf_snapshot, "assets")
    if not os.path.isdir(src):
        raise FileNotFoundError(f"assets/ not found in {hf_snapshot}")
    for name in os.listdir(src):
        sp = os.path.join(src, name)
        dp = os.path.join(dst, name)
        if os.path.isdir(sp):
            shutil.copytree(sp, dp, symlinks=False)
        else:
            shutil.copy(sp, dp, follow_symlinks=True)
    return dst


def load_onnx(path):
    return onnx.load(path, load_external_data=True)


def load_init_map(model):
    """Return {init_name: np.ndarray} for all initializers."""
    return {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}


def build_mm_to_add_map(model):
    """Build a map: MatMul weight initializer name -> (bias name, Add node output).

    ONNX convention: a MatMul node takes (activation, weight) and produces output.
    An Add node takes (MatMul_output, bias_initializer). We trace this chain
    to map each MatMul weight initializer to its corresponding bias name.
    """
    # Step 1: For each MatMul node, record its inputs and output
    # A MatMul node takes (A, B) where B is the weight initializer and A is data
    # The MatMul weight initializer has name like "onnx::MatMul_N"
    # The MatMul node output has some name (typically the node output name)
    mm_weights = {}  # MatMul weight init name -> (matmul_node_output, other_input)
    for node in model.graph.node:
        if node.op_type == "MatMul" and len(node.input) == 2:
            inp_a, inp_b = node.input[0], node.input[1]
            # Determine which input is the weight initializer
            # Weight init names start with "onnx::MatMul_" or match a specific pattern
            # The other input is the data (activation)
            if inp_b.startswith("onnx::MatMul"):
                mm_weights[inp_b] = (node.output[0], inp_a)
            elif inp_a.startswith("onnx::MatMul"):
                mm_weights[inp_a] = (node.output[0], inp_b)

    # Step 2: For each MatMul weight, find the Add node that consumes its output
    # Build a map: Add node output -> (input_a, input_b) for all Add nodes
    result = {}  # MatMul weight init name -> (bias_name, add_output)
    for node in model.graph.node:
        if node.op_type == "Add" and len(node.input) == 2:
            a, b = node.input[0], node.input[1]
            # Check if one input is a MatMul node output
            mm_out = None
            bias_name = None
            for mm_weight, (mm_out_name, _) in mm_weights.items():
                if mm_out_name == a:
                    mm_out = mm_weight
                    bias_name = b
                    break
                elif mm_out_name == b:
                    mm_out = mm_weight
                    bias_name = a
                    break
            if mm_out is not None:
                result[mm_out] = (bias_name, node.output[0])

    return result


def main():
    ap = argparse.ArgumentParser(
        description="Convert IndicConformer ONNX assets to GGUF"
    )
    ap.add_argument("--hf-cache",
                    default=os.path.expanduser(
                        "~/.cache/huggingface/hub/models--ai4bharat--indic-conformer-600m-multilingual/snapshots/e9b71b369c048e2c6b634d4c131061c34e441179"),
                    help="Path to HF cache snapshot directory")
    ap.add_argument("--output", default="/tmp/indic_conformer.gguf",
                    help="Output .gguf path")
    ap.add_argument("--dtype", choices=["f32", "f16", "q8_0"],
                    default="f32", help="Quantization type")
    ap.add_argument("--nemo-gguf", default="/tmp/indic_conformer.nemo.gguf",
                    help="Reference NeMo-converted GGUF (copies filterbank/window)")
    ap.add_argument("--streaming", action="store_true",
                    help="Enable cache-aware streaming (chunked encoder with overlap)")
    ap.add_argument("--att-context-left", type=int, default=56,
                    help="Left attention context frames for chunked-limited (default: 56)")
    ap.add_argument("--att-context-right", type=int, default=13,
                    help="Right attention context frames for chunked-limited (default: 13)")
    ap.add_argument("--chunk-first", type=int, default=256,
                    help="First chunk size in mel frames (default: 256)")
    ap.add_argument("--chunk-steady", type=int, default=128,
                    help="Steady chunk size in mel frames (default: 128)")
    ap.add_argument("--pre-cache", type=int, default=9,
                    help="Pre-encode cache overlap in mel frames (default: 9)")
    ap.add_argument("--drop-extra", type=int, default=2,
                    help="Drop extra pre-encoded subsampled frames (default: 2)")
    ap.add_argument("--valid-out", type=int, default=4,
                    help="Valid output frames per chunk (default: 4)")
    ap.add_argument("--last-channel-cache", type=int, default=70,
                    help="Attention K/V cache length in frames (default: 70)")
    ap.add_argument("--tokens-per-lang", type=int, nargs="*", default=None,
                    help="Tokens per language (e.g. 256 256 ... 1024 for English). "
                         "Must match number of languages. Default: 256 for all.")
    ap.add_argument("--ctc-weight-npy", default=None,
                    help="Load CTC weight from .npy file instead of ONNX decoder")
    ap.add_argument("--ctc-bias-npy", default=None,
                    help="Load CTC bias from .npy file instead of ONNX decoder")
    ap.add_argument("--en-tokenizer-model", default=None,
                    help="SentencePiece .model for English tokens (required when any token count > 256)")
    args = ap.parse_args()

    # Copy assets to temp dir
    print("Copying assets (resolve symlinks)...", end=" ", flush=True)
    ASSETS = cmap_asset_dir(args.hf_cache)
    print(f"-> {ASSETS}")

    # Load language config
    lang_path = os.path.join(ASSETS, "language_masks.json")
    if os.path.exists(lang_path):
        with open(lang_path) as f:
            lang_data = json.load(f)
        lang_keys = list(lang_data.keys()) if isinstance(lang_data, dict) else list(lang_data)
    else:
        lang_keys = []
    print(f"  Languages ({len(lang_keys)}): {', '.join(lang_keys)}")

    # ======================================================================
    # Encoder ONNX
    # ======================================================================
    print("Loading encoder.onnx...", flush=True)
    enc_model = load_onnx(os.path.join(ASSETS, "encoder.onnx"))
    enc_init = load_init_map(enc_model)

    # Determine dimensions and layer count from named initializers
    n_layers = 0
    d_model = 0
    ff_dim = 0
    for name, arr in enc_init.items():
        if name.startswith("layers."):
            lidx = int(name.split(".")[1])
            n_layers = max(n_layers, lidx + 1)
        # LayerNorm weight shape gives d_model
        if name.endswith(".norm_feed_forward1.weight") and d_model == 0:
            d_model = arr.shape[0]
        # Bias of first ff linear1 gives ff_dim
        if name.endswith(".feed_forward1.linear1.bias") and ff_dim == 0:
            ff_dim = arr.shape[0]

    print(f"  layers={n_layers} d_model={d_model} ff_dim={ff_dim}")

    conv_kernel = 9
    for name, arr in enc_init.items():
        if ".conv.depthwise_conv.weight" in name:
            conv_kernel = arr.shape[-1]
            break

    subsampling_conv_channels = 256
    if "pre_encode.conv.0.weight" in enc_init:
        subsampling_conv_channels = enc_init["pre_encode.conv.0.weight"].shape[0]

    # Build MatMul->Add(bias) map
    mm_map = build_mm_to_add_map(enc_model)

    # Build state_dict
    sd = {}

    # Step A: named initializers → verbatim NeMo names with encoder. prefix
    for name, arr in enc_init.items():
        if name.startswith("pre_encode.") or name.startswith("layers."):
            sd["encoder." + name] = arr
        elif name.startswith("encoder."):
            sd[name] = arr

    # Step B: MatMul weights traced through Add(bias) → derive names
    trace_resolved = set()
    for mm_name in list(enc_init.keys()):
        if not mm_name.startswith("onnx::MatMul"):
            continue
        if mm_name not in mm_map:
            continue
        bias_name, add_out = mm_map[mm_name]
        if bias_name.startswith("onnx::"):
            continue  # bias is itself an onnx:: initializer (unnamed)
        if not bias_name.endswith(".bias"):
            continue
        parent = bias_name.rsplit(".", 1)[0]
        wgt_name = parent + ".weight"
        sd["encoder." + wgt_name] = enc_init[mm_name].T
        trace_resolved.add(mm_name)

    # Step C: Remaining MatMuls by position (group of 9 per layer)
    unresolved = [n for n in enc_init if n.startswith("onnx::MatMul") and n not in trace_resolved]
    print(f"  MatMul traced: {len(trace_resolved)}, unresolved: {len(unresolved)}")

    # The first remaining MatMul should be pre_encode.out (check shape)
    preencode_assigned = False
    remaining = []
    for n in unresolved:
        arr = enc_init[n]
        if not preencode_assigned and arr.shape == (subsampling_conv_channels, d_model * 2) and \
           "encoder.pre_encode.out.weight" not in sd:
            # Try with different dimensions
            pass
        if "encoder.pre_encode.out.weight" not in sd:
            if arr.shape == (d_model, subsampling_conv_channels) or \
               arr.shape == (subsampling_conv_channels, d_model):
                sd["encoder.pre_encode.out.weight"] = arr.T
                preencode_assigned = True
                continue
        remaining.append(n)

    # Assign remaining MatMuls per layer
    per_layer = [[] for _ in range(n_layers)]
    li = 0
    for n in remaining:
        arr = enc_init[n]
        expected = d_model if li % 9 in [0, 7] else (ff_dim if li % 9 in [1, 8] else d_model)
        if li < 9 * n_layers:
            per_layer[li // 9].append(n)
            li += 1

    for li in range(n_layers):
        group = per_layer[li]
        for pos_idx, mm_name in enumerate(group):
            if pos_idx >= len(LINEAR_POSITIONS):
                break
            proj = LINEAR_POSITIONS[pos_idx]
            wgt_name = f"encoder.layers.{li}.{proj}.weight"
            if wgt_name not in sd:
                sd[wgt_name] = enc_init[mm_name].T

    # Step D: Pos bias tensors, batch_norm, conv weights (already captured in step A)
    # But ensure all biases are included
    for name, arr in enc_init.items():
        if name.endswith(".bias") and not name.startswith("onnx::"):
            if name.startswith("layers.") or name.startswith("pre_encode."):
                bname = "encoder." + name
                if bname not in sd:
                    sd[bname] = arr

    # pos_emb constant
    for init in enc_model.graph.initializer:
        if 'pos_emb' in init.name or 'position' in init.name:
            sd['encoder.pos_emb'] = numpy_helper.to_array(init)

    # Step E: Extract depthwise_conv weights from Conv nodes with onnx::Conv_* initializers
    for node in enc_model.graph.node:
        if node.op_type == "Conv" and node.name and "/depthwise_conv/" in node.name:
            # Extract layer index from node name: /layers.X/conv/depthwise_conv/Conv
            m = re.search(r'/layers\.(\d+)/', node.name)
            if not m:
                continue
            lidx = int(m.group(1))
            # Input 1 is weight, Input 2 is bias
            wname = node.input[1] if len(node.input) > 1 else None
            bname = node.input[2] if len(node.input) > 2 else None
            if wname and wname.startswith("onnx::Conv") and wname in enc_init:
                dw_key = f"encoder.layers.{lidx}.conv.depthwise_conv.weight"
                if dw_key not in sd:
                    sd[dw_key] = enc_init[wname]
            if bname and bname.startswith("onnx::Conv") and bname in enc_init:
                db_key = f"encoder.layers.{lidx}.conv.depthwise_conv.bias"
                if db_key not in sd:
                    sd[db_key] = enc_init[bname]

    # Step F: Fix linear_pos assignment for layers 2-23 (missed by Step C)
    # Step C assigns remaining MatMuls linearly but only 1 per layer remains
    # (linear_pos), which gets mapped to position 0 (feed_forward1.linear1)
    # and skipped because Step B already set it.
    # Remap: for each layer, if linear_pos.weight is missing but exists in the
    # graph, find it from the remaining MatMuls assigned to that layer.
    for li in range(n_layers):
        wgt_key = f"encoder.layers.{li}.self_attn.linear_pos.weight"
        if wgt_key in sd:
            continue
        # Find the linear_pos MatMul weight in the graph
        for node in enc_model.graph.node:
            if node.op_type != "MatMul":
                continue
            if node.name and f"/layers.{li}/self_attn/linear_pos/" in node.name:
                wname = node.input[1]
                if wname in enc_init:
                    sd[wgt_key] = enc_init[wname].T
                break

    # ======================================================================
    # CTC Decoder
    # ======================================================================
    if args.ctc_weight_npy and args.ctc_bias_npy:
        print(f"Loading CTC head from npy: {args.ctc_weight_npy}, {args.ctc_bias_npy}", flush=True)
        w = np.load(args.ctc_weight_npy)  # [V_new, d_model]
        b = np.load(args.ctc_bias_npy)    # [V_new]
        # Need same storage layout as ONNX Conv1D: [out, in, 1]
        sd['ctc_decoder.decoder_layers.0.weight'] = w[:, :, np.newaxis]
        sd['ctc_decoder.decoder_layers.0.bias'] = b
        print(f"  CTC head: {w.shape} weight, {b.shape} bias")
    else:
        print("Loading ctc_decoder.onnx...", flush=True)
        ctc_model = load_onnx(os.path.join(ASSETS, "ctc_decoder.onnx"))
        ctc_init = load_init_map(ctc_model)
        for name, arr in ctc_init.items():
            if name.startswith("onnx::MatMul"):
                # MatMul weight W in ONNX is stored transposed: W.T gives correct shape
                sd['ctc_decoder.decoder_layers.0.weight'] = arr.T
            elif name == 'bias' or name == 'decoder_layers.0.bias':
                sd['ctc_decoder.decoder_layers.0.bias'] = arr
        # Also check Conv weight (1x1 conv acting as linear)
        for node in ctc_model.graph.node:
            if node.op_type == "Conv" and len(node.input) >= 2:
                wname = node.input[1]
                if wname in ctc_init:
                    w = ctc_init[wname]
                    if w.ndim == 3 and w.shape[2] == 1:
                        # ONNX Conv1D [out_channels=5633, in_channels=1024, 1]
                        # In ggml, ne=[1, 1024, 5633] is what nemo has.
                        # numpy shape (5633, 1024, 1) -> ggml_ne = [1, 1024, 5633] ✓
                        sd['ctc_decoder.decoder_layers.0.weight'] = w

    # ======================================================================
    # Joint encoder
    # ======================================================================
    print("Loading joint_enc.onnx...", flush=True)
    jenc_init = load_init_map(load_onnx(os.path.join(ASSETS, "joint_enc.onnx")))
    joint_hidden = 640
    for name, arr in jenc_init.items():
        if name.startswith("onnx::MatMul"):
            sd['joint.enc.weight'] = arr.T
            joint_hidden = arr.shape[1]
        elif name == 'bias':
            sd['joint.enc.bias'] = arr

    # ======================================================================
    # Joint predictor
    # ======================================================================
    print("Loading joint_pred.onnx...", flush=True)
    jpred_init = load_init_map(load_onnx(os.path.join(ASSETS, "joint_pred.onnx")))
    pred_hidden = 640
    for name, arr in jpred_init.items():
        if name.startswith("onnx::MatMul"):
            sd['joint.pred.weight'] = arr.T
            pred_hidden = arr.shape[1]
        elif name == 'bias':
            sd['joint.pred.bias'] = arr

    # ======================================================================
    # Prediction net (LSTM) - from rnnt_decoder.onnx
    # ======================================================================
    print("Loading rnnt_decoder.onnx...", flush=True)
    rnnt_model = load_onnx(os.path.join(ASSETS, "rnnt_decoder.onnx"))
    rnnt_init = load_init_map(rnnt_model)
    
    # Embedding: ONNX [vocab+1, H] -> ggml_ne [H, vocab+1]
    # numpy (vocab+1, H) -> ggml_ne = [H, vocab+1] (matches nemo)
    if 'prediction.embed.weight' in rnnt_init:
        sd['decoder.prediction.embed.weight'] = rnnt_init['prediction.embed.weight']
    
    # Two LSTM layers
    lstm_weights = {}
    for name, arr in rnnt_init.items():
        if name.startswith('onnx::LSTM'):
            layer_idx = 0 if '182' in name or '183' in name or '184' in name else 1
            if layer_idx not in lstm_weights:
                lstm_weights[layer_idx] = {'W': None, 'R': None, 'B': None}
            if arr.shape == (1, 2560, 640):
                pass  # Will get from node inputs
            elif arr.shape == (1, 5120):
                lstm_weights[layer_idx]['B'] = arr[0]
    
    def onnx_to_nemo_gates(arr):
        """Reorder LSTM gates ONNX [i,o,f,c] -> PyTorch/nemo [i,f,g(c),o].
        
        ONNX uses io(fc) gate order while PyTorch uses ifg(o). The split
        dimension depends on whether it's weight (split along axis 0) or bias
        (split along axis 0, 1D). Both cases share the same gate_idx -> slice
        mapping: ONNX idx [i=0, o=1, f=2, c=3] -> nemo idx [i=0, f=1, c=2, o=3]
        """
        H = arr.shape[-1]
        gates = np.split(arr, 4, axis=0)
        return np.concatenate([gates[0], gates[2], gates[3], gates[1]], axis=0)

    # From node inputs: W is first weight input, R is second
    for node in rnnt_model.graph.node:
        if node.op_type == 'LSTM':
            w_name = node.input[1]
            r_name = node.input[2]
            b_name = node.input[3]
            layer_idx = 0 if 'LSTM_1' not in node.name else 1
            if w_name in rnnt_init:
                # ONNX W: [1, 4*H, H], take [0] -> [4*H, H]
                # Reorder gates i_o_f_c -> i_f_c_o, ggml ne=[H, 4*H]
                lstm_weights[layer_idx]['W'] = onnx_to_nemo_gates(rnnt_init[w_name][0])
            if r_name in rnnt_init:
                lstm_weights[layer_idx]['R'] = onnx_to_nemo_gates(rnnt_init[r_name][0])
            if b_name in rnnt_init:
                # ONNX bias: [1, 8*H] = [B_ib, B_hb], each in [i,o,f,c] order
                # Split into ih and hh, then reorder each to [i,f,c,o]
                b = rnnt_init[b_name][0]  # (5120,)
                idx = b.shape[0] // 2     # 2560
                lstm_weights[layer_idx]['B'] = (
                    onnx_to_nemo_gates(b[:idx]),  # bias_ih
                    onnx_to_nemo_gates(b[idx:]),  # bias_hh
                )
    
    for li in range(2):
        w = lstm_weights[li]['W']
        r = lstm_weights[li]['R']
        b = lstm_weights[li]['B']
        if w is not None:
            print(f'  Layer {li}: weight_ih shape = {w.shape}', flush=True)
            sd[f'decoder.prediction.dec_rnn.lstm.weight_ih_l{li}'] = w
        if r is not None:
            sd[f'decoder.prediction.dec_rnn.lstm.weight_hh_l{li}'] = r
        if b is not None:
            # b is a tuple (bias_ih, bias_hh), each already in [i,f,c,o] order
            sd[f'decoder.prediction.dec_rnn.lstm.bias_ih_l{li}'] = b[0]
            sd[f'decoder.prediction.dec_rnn.lstm.bias_hh_l{li}'] = b[1]

    # ======================================================================
    # Per-language joint output
    # ======================================================================
    print("Loading per-language joint projections...", flush=True)
    lang_count = 0
    for lang in lang_keys:
        path = os.path.join(ASSETS, f"joint_post_net_{lang}.onnx")
        if not os.path.exists(path):
            continue
        jp_init = load_init_map(load_onnx(path))
        for name, arr in jp_init.items():
            if name.startswith("onnx::MatMul"):
                sd[f'joint.joint_net.2.{lang}.weight'] = arr.T
            elif name == 'bias':
                sd[f'joint.joint_net.2.{lang}.bias'] = arr
        lang_count += 1
    print(f"  language joint heads: {lang_count}")

    # Add dummy batch_norm running stats (folded in ONNX export, so use identity)
    # C++ folds at inference: scale = weight/sqrt(var+eps), shift = bias - weight*mean/sqrt(var+eps)
    # With weight=1, bias=0, mean=0, var=1 -> scale=1, shift=0 (no-op)
    eps = 1e-5
    for li in range(n_layers):
        c = 1024  # conv channels = d_model for depthwise
        sd[f"encoder.layers.{li}.conv.batch_norm.weight"] = np.ones(c, dtype=np.float32)
        sd[f"encoder.layers.{li}.conv.batch_norm.bias"] = np.zeros(c, dtype=np.float32)
        sd[f"encoder.layers.{li}.conv.batch_norm.running_mean"] = np.zeros(c, dtype=np.float32)
        sd[f"encoder.layers.{li}.conv.batch_norm.running_var"] = np.ones(c, dtype=np.float32)



    # Determine tokens per language
    tpl_list = args.tokens_per_lang  # None or list of ints
    if tpl_list is None:
        # Uniform 256 per language (backward compatible)
        tpl_list = [256] * len(lang_keys)
    elif len(tpl_list) > len(lang_keys):
        # Extra entries beyond lang_keys are new languages (e.g. English).
        # Map them to placeholder lang keys "en", "extra2", etc.
        extra_keys = []
        extra_idx = 0
        for i in range(len(lang_keys), len(tpl_list)):
            extra_keys.append("en" if i == len(lang_keys) else f"extra{i - len(lang_keys)}")
        lang_keys = lang_keys + extra_keys
    elif len(tpl_list) < len(lang_keys):
        ap.error(f"--tokens-per-lang has {len(tpl_list)} values but there are {len(lang_keys)} languages")
    print(f"  Effective lang keys ({len(lang_keys)}): {', '.join(lang_keys)}")
    print(f"  Effective tokens per lang: {tpl_list}")
    # The GGUF writer only accepts uint32 arrays via add_array with int32 data,
    # but we store as int32 for compatibility with kv_i32_arr in the C++ loader.
    tokens_per_lang_meta = [int(v) for v in tpl_list]  # int32-compatible

    # Compute total vocab size from per-language token counts
    vocab_size = sum(tpl_list)

    # ======================================================================
    # Write GGUF
    # ======================================================================

    print("Writing GGUF...", flush=True)
    writer = gguf.GGUFWriter(args.output, "parakeet")

    writer.add_string("general.name", "IndicConformer-600M-Multi")
    writer.add_string("parakeet.arch", "hybrid_rnnt_ctc")
    writer.add_bool("indic.present", True)

    writer.add_uint32("parakeet.encoder.feat_in", 80)
    writer.add_uint32("parakeet.encoder.d_model", d_model)
    writer.add_uint32("parakeet.encoder.n_layers", n_layers)
    writer.add_uint32("parakeet.encoder.n_heads", 8)
    writer.add_uint32("parakeet.encoder.ff_dim", ff_dim)
    writer.add_uint32("parakeet.encoder.conv_kernel", conv_kernel)
    writer.add_string("parakeet.encoder.conv_norm_type", "batch_norm")
    writer.add_uint32("parakeet.encoder.subsampling_factor", 8)
    writer.add_uint32("parakeet.encoder.subsampling_conv_channels", subsampling_conv_channels)
    writer.add_bool("parakeet.encoder.xscaling", True)
    writer.add_uint32("parakeet.encoder.pos_emb_max_len", 5000)
    writer.add_bool("parakeet.encoder.use_bias", True)

    writer.add_bool("parakeet.encoder.causal_downsampling", False)
    writer.add_bool("parakeet.encoder.conv_causal", False)

    # Streaming config (optional, off by default).
    # Uses chunked-limited attention to approximate full-context attention
    # within a bounded look-ahead window. With conv_causal=False (symmetric conv),
    # the right context must be >= conv_kernel//2=4 for the depthwise conv.
    if args.streaming:
        writer.add_bool("parakeet.streaming.present", True)
        writer.add_string("parakeet.encoder.att_context_style", "regular")
        writer.add_int32("parakeet.encoder.att_context_left", args.att_context_left)
        writer.add_int32("parakeet.encoder.att_context_right", args.att_context_right)
        # chunk_size in mel frames; generous first chunk to seed attention cache
        # then steady chunks. pre_encode_cache_size overlap ensures clean
        # subsampling boundaries between chunks.
        writer.add_array("parakeet.streaming.chunk_size", [args.chunk_first, args.chunk_steady])
        writer.add_array("parakeet.streaming.shift_size", [args.chunk_first, args.chunk_steady])
        writer.add_array("parakeet.streaming.pre_encode_cache_size", [0, args.pre_cache])
        writer.add_int32("parakeet.streaming.cache_drop_size", 0)
        writer.add_int32("parakeet.streaming.last_channel_cache_size", args.last_channel_cache)
        writer.add_int32("parakeet.streaming.valid_out_len", args.valid_out)
        writer.add_int32("parakeet.streaming.drop_extra_pre_encoded", args.drop_extra)
    else:
        writer.add_string("parakeet.encoder.att_context_style", "regular")
        writer.add_int32("parakeet.encoder.att_context_left", -1)
        writer.add_int32("parakeet.encoder.att_context_right", -1)

    writer.add_uint32("parakeet.preprocessor.sample_rate", 16000)
    writer.add_uint32("parakeet.preprocessor.n_mels", 80)
    writer.add_uint32("parakeet.preprocessor.n_fft", 512)
    writer.add_uint32("parakeet.preprocessor.win_length", 400)
    writer.add_uint32("parakeet.preprocessor.hop_length", 160)
    writer.add_float32("parakeet.preprocessor.preemph", 0.0)
    writer.add_float32("parakeet.preprocessor.mag_power", 2.0)
    writer.add_string("parakeet.preprocessor.normalize", "per_feature")
    writer.add_float32("parakeet.preprocessor.log_zero_guard", 2**-24)

    # Mel filterbank + window (3D to match nemo format)
    # Try to copy from nemo GGUF reference to match exactly
    nemo_gguf_path = args.nemo_gguf
    if nemo_gguf_path and os.path.exists(nemo_gguf_path):
        print(f"Copying filterbank/window from {nemo_gguf_path}...", flush=True)
        nemo_ref = gguf.GGUFReader(nemo_gguf_path)
        nemo_t = {t.name: t for t in nemo_ref.tensors}
        mel_fb = nemo_t["preprocessor.featurizer.fb"].data.astype(np.float32)
        window = nemo_t["preprocessor.featurizer.window"].data.astype(np.float32)
    else:
        import torch
        import torchaudio.functional as F
        mel_fb = F.melscale_fbanks(
            n_freqs=512 // 2 + 1,
            f_min=0.0,
            f_max=8000.0,
            n_mels=80,
            sample_rate=16000,
            norm="slaney",
            mel_scale="htk",
        ).T.numpy().astype(np.float32)[np.newaxis, :, :]  # [1, 80, 257] -> ggml_ne [257, 80, 1]
        window = torch.hann_window(400, periodic=False).numpy().astype(np.float32)
    sd["preprocessor.featurizer.fb"] = mel_fb
    sd["preprocessor.featurizer.window"] = window

    writer.add_uint32("parakeet.vocab_size", vocab_size)
    writer.add_uint32("parakeet.blank_id", vocab_size)
    writer.add_uint32("parakeet.decoder.pred_hidden", pred_hidden)
    writer.add_uint32("parakeet.decoder.pred_rnn_layers", 2)
    writer.add_uint32("parakeet.joint.joint_hidden", joint_hidden)
    writer.add_string("parakeet.joint.activation", "relu")
    writer.add_uint32("parakeet.decoding.max_symbols", 50)

    writer.add_uint32("indic.num_languages", len(lang_keys))
    writer.add_array("indic.language_keys", lang_keys)
    # Always write per-language token counts (even if uniform) so the C++ side
    # can read them when present, falling back to uniform 256 when absent.
    writer.add_array("indic.tokens_per_lang_array", tokens_per_lang_meta)
    if lang_keys:
        first_key = f'joint.joint_net.2.{lang_keys[0]}.weight'
        if first_key in sd:
            writer.add_uint32("indic.joint.num_output_classes", sd[first_key].shape[0])

    # Tokenizer pieces
    # Indict languages come from vocab.json (257 per lang, we take 256).
    # English (or any extra language) comes from SentencePiece model.
    vocab_path = os.path.join(ASSETS, "vocab.json")
    if os.path.exists(vocab_path):
        with open(vocab_path) as f:
            raw_vocab = json.load(f)
        pieces = []
        if args.en_tokenizer_model:
            import sentencepiece as spm
            sp = spm.SentencePieceProcessor()
            sp.load(args.en_tokenizer_model)
        for li, lang in enumerate(lang_keys):
            n = tpl_list[li]
            if lang in raw_vocab:
                # Language from vocab.json (257 entries: [<unk>, 255 tokens, '|'])
                lang_tokens = raw_vocab[lang]
                if n <= len(lang_tokens):
                    pieces.extend(lang_tokens[:n])
                else:
                    # Need more than available: prefer SentencePiece if 'en', else fill with <extra_>
                    if args.en_tokenizer_model and lang == 'en':
                        pieces.extend([sp.id_to_piece(i) for i in range(n)])
                    else:
                        pieces.extend(lang_tokens[:len(lang_tokens) - 1])
                        for extra in range(n - (len(lang_tokens) - 1)):
                            pieces.append(f"<extra_{lang}_{extra}>")
            elif args.en_tokenizer_model and lang == 'en':
                # New language not in vocab.json (e.g. English)
                pieces.extend([sp.id_to_piece(i) for i in range(n)])
            else:
                pieces.extend([f"<{lang}_{i}>" for i in range(n)])
        assert len(pieces) == vocab_size, f"Expected {vocab_size} tokens, got {len(pieces)} (lang_keys={len(lang_keys)}, tpl={tpl_list})"
    else:
        print(f"Warning: {vocab_path} not found, using dummy tokenizer", flush=True)
        pieces = [f"<token_{i}>" for i in range(vocab_size)]
    writer.add_array("parakeet.tokenizer.pieces", pieces)

    # Write tensors
    written = 0
    quantized = 0
    for name in sorted(sd.keys()):
        arr = sd[name]
        if not isinstance(arr, np.ndarray):
            continue
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        qtype = should_quantize(name, list(arr.shape), args.dtype)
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

    shutil.rmtree(ASSETS, ignore_errors=True)
    print(f"wrote {args.output}: tensors={written} quantized={quantized} langs={len(lang_keys)}")


if __name__ == "__main__":
    main()
