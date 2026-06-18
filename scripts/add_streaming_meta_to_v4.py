#!/usr/bin/env python3
"""Copy v4 GGUF (from NeMo) with streaming metadata KV entries added.
The v4 GGUF has all 1009 tensors including depthwise_conv, batch_norm, 
linear_pos, decoder LSTM, CTC head, and preprocessor featurizer.
"""
import sys, os
import numpy as np
import gguf

src = '/tmp/indic_conformer.v4.gguf'
dst = '/tmp/indic_conformer.stream.gguf'

reader = gguf.GGUFReader(src)
writer = gguf.GGUFWriter(dst, "parakeet")

# -- Copy scalar metadata fields we need --
writer.add_string("general.name", "IndicConformer-600M-Multi")
writer.add_string("parakeet.arch", "hybrid_rnnt_ctc")
writer.add_bool("indic.present", True)

# Read dimensions from v4 fields
def read_field(name):
    f = reader.get_field(name)
    if f is None:
        return None
    t = f.types[0]
    if t == gguf.GGUFValueType.UINT32:
        return int(f.parts[-1][0])
    if t == gguf.GGUFValueType.INT32:
        return int(f.parts[-1][0])
    if t == gguf.GGUFValueType.FLOAT32:
        return float(f.parts[-1][0])
    if t == gguf.GGUFValueType.BOOL:
        return bool(f.parts[-1][0])
    if t == gguf.GGUFValueType.STRING:
        import struct
        slen = struct.unpack('<Q', bytes(f.parts[3]))[0]
        return bytes(f.parts[4][:slen]).decode('utf-8')
    return None

writer.add_uint32("parakeet.encoder.feat_in", read_field("parakeet.encoder.feat_in") or 80)
writer.add_uint32("parakeet.encoder.d_model", read_field("parakeet.encoder.d_model") or 1024)
writer.add_uint32("parakeet.encoder.n_layers", read_field("parakeet.encoder.n_layers") or 24)
writer.add_uint32("parakeet.encoder.n_heads", read_field("parakeet.encoder.n_heads") or 8)
writer.add_uint32("parakeet.encoder.ff_dim", read_field("parakeet.encoder.ff_dim") or 4096)
writer.add_uint32("parakeet.encoder.conv_kernel", read_field("parakeet.encoder.conv_kernel") or 9)
writer.add_string("parakeet.encoder.conv_norm_type", read_field("parakeet.encoder.conv_norm_type") or "batch_norm")
writer.add_uint32("parakeet.encoder.subsampling_factor", read_field("parakeet.encoder.subsampling_factor") or 8)
writer.add_uint32("parakeet.encoder.subsampling_conv_channels", read_field("parakeet.encoder.subsampling_conv_channels") or 256)
writer.add_bool("parakeet.encoder.xscaling", read_field("parakeet.encoder.xscaling") if read_field("parakeet.encoder.xscaling") is not None else True)
writer.add_uint32("parakeet.encoder.pos_emb_max_len", read_field("parakeet.encoder.pos_emb_max_len") or 5000)
writer.add_bool("parakeet.encoder.use_bias", read_field("parakeet.encoder.use_bias") if read_field("parakeet.encoder.use_bias") is not None else True)

# Streaming metadata (NEW for cache-aware streaming)
# NOTE: NOT setting att_context_style/left/right or causal_downsampling/conv_causal
# here — they keep the defaults from the v4 GGUF ("regular" attention, false/false).
# The streaming encoder now works with both styles (regular = empty-cache-only mask).
# 
# Larger chunk config for valid_out_len=16 (16 encoder frames = 1.28s per chunk):
#   chunk_size (mel frames) = 16 * subsampling_factor = 16 * 8 = 128
#   shift_size = 128 (non-overlapping encoder output frames)
#   pre_encode_cache_size = 9 (subsampling overlap for first conv layer)
#   valid_out_len = 16 (clean encoder frames per chunk)
#   drop_extra_pre_encoded = 2 (same as before)
writer.add_bool("parakeet.streaming.present", True)
writer.add_array("parakeet.streaming.chunk_size", [9, 128])
writer.add_array("parakeet.streaming.shift_size", [9, 128])
writer.add_array("parakeet.streaming.pre_encode_cache_size", [0, 9])
writer.add_int32("parakeet.streaming.cache_drop_size", 0)
writer.add_int32("parakeet.streaming.last_channel_cache_size", 70)
writer.add_int32("parakeet.streaming.valid_out_len", 16)
writer.add_int32("parakeet.streaming.drop_extra_pre_encoded", 2)

# Preprocessor metadata
writer.add_uint32("parakeet.preprocessor.sample_rate", read_field("parakeet.preprocessor.sample_rate") or 16000)
writer.add_uint32("parakeet.preprocessor.n_mels", read_field("parakeet.preprocessor.n_mels") or 80)
writer.add_uint32("parakeet.preprocessor.n_fft", read_field("parakeet.preprocessor.n_fft") or 512)
writer.add_uint32("parakeet.preprocessor.win_length", read_field("parakeet.preprocessor.win_length") or 400)
writer.add_uint32("parakeet.preprocessor.hop_length", read_field("parakeet.preprocessor.hop_length") or 160)
writer.add_float32("parakeet.preprocessor.preemph", read_field("parakeet.preprocessor.preemph") or 0.0)
writer.add_float32("parakeet.preprocessor.mag_power", read_field("parakeet.preprocessor.mag_power") or 2.0)
writer.add_string("parakeet.preprocessor.normalize", read_field("parakeet.preprocessor.normalize") or "per_feature")
em = read_field("parakeet.preprocessor.log_zero_guard")
writer.add_float32("parakeet.preprocessor.log_zero_guard", em if em is not None else 2**-24)

# Architecture metadata
writer.add_uint32("parakeet.vocab_size", read_field("parakeet.vocab_size") or 5632)
writer.add_uint32("parakeet.blank_id", read_field("parakeet.blank_id") or 5632)
writer.add_uint32("parakeet.decoder.pred_hidden", read_field("parakeet.decoder.pred_hidden") or 640)
writer.add_uint32("parakeet.decoder.pred_rnn_layers", read_field("parakeet.decoder.pred_rnn_layers") or 2)
writer.add_uint32("parakeet.joint.joint_hidden", read_field("parakeet.joint.joint_hidden") or 640)
writer.add_string("parakeet.joint.activation", read_field("parakeet.joint.activation") or "relu")
writer.add_uint32("parakeet.decoding.max_symbols", read_field("parakeet.decoding.max_symbols") or 10)

# Indic-specific
nl = read_field("indic.num_languages")
writer.add_uint32("indic.num_languages", nl or 22)
# Copy language keys
lk_field = reader.get_field("indic.language_keys")
if lk_field and len(lk_field.types) > 1 and lk_field.types[0] == gguf.GGUFValueType.ARRAY and lk_field.types[1] == gguf.GGUFValueType.STRING:
    import struct
    count = struct.unpack('<Q', bytes(lk_field.parts[4]))[0]
    pieces = []
    for i in range(count):
        off = 5 + i * 2
        sl = struct.unpack('<Q', bytes(lk_field.parts[off]))[0]
        pieces.append(bytes(lk_field.parts[off + 1][:sl]).decode('utf-8'))
    writer.add_array("indic.language_keys", pieces)

no = read_field("indic.joint.num_output_classes")
if no is not None:
    writer.add_uint32("indic.joint.num_output_classes", no)

# Tokenizer pieces (copy from v4)
tp_field = reader.get_field("parakeet.tokenizer.pieces")
if tp_field and len(tp_field.types) > 1 and tp_field.types[0] == gguf.GGUFValueType.ARRAY and tp_field.types[1] == gguf.GGUFValueType.STRING:
    import struct
    count = struct.unpack('<Q', bytes(tp_field.parts[4]))[0]
    pieces = []
    for i in range(count):
        off = 5 + i * 2
        sl = struct.unpack('<Q', bytes(tp_field.parts[off]))[0]
        pieces.append(bytes(tp_field.parts[off + 1][:sl]).decode('utf-8'))
    writer.add_array("parakeet.tokenizer.pieces", pieces)
else:
    writer.add_array("parakeet.tokenizer.pieces", [f"<token_{i}>" for i in range(5633)])

# Copy all tensors
tensor_count = 0
for tensor in reader.tensors:
    name = tensor.name
    data = np.array(tensor.data, copy=False)
    data = np.ascontiguousarray(data, dtype=np.float32)
    writer.add_tensor(name, data)
    tensor_count += 1

writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()

print(f"Wrote {dst}: {tensor_count} tensors")
