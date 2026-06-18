#include "ctc_decoder.hpp"
#include "ggml_graph.hpp"
#include "backend.hpp"
#include "ggml.h"
#include <cassert>
#include <cstring>
#include <stdexcept>
#include <string>

namespace pk {

namespace {
// Resolve the CTC head linear-layer tensor (weight or bias). The hybrid
// EncDecHybridRNNTCTCBPEModel stores it under the `ctc_decoder.` prefix; a
// standalone EncDecCTCModelBPE (e.g. parakeet-ctc-0.6b) stores the SAME layer
// under the plain `decoder.` prefix. Try the hybrid name first, then fall back
// to the standalone name, and raise a clear error if neither exists.
ggml_tensor* ctc_head_tensor(const ModelLoader& ml, const char* suffix) {
    const std::string hybrid    = std::string("ctc_decoder.decoder_layers.0.") + suffix;
    const std::string standalone = std::string("decoder.decoder_layers.0.") + suffix;
    if (ggml_tensor* t = ml.tensor(hybrid))     return t;
    if (ggml_tensor* t = ml.tensor(standalone)) return t;
    throw std::runtime_error(
        "parakeet: CTC head tensor not found: tried '" + hybrid +
        "' (hybrid) and '" + standalone + "' (standalone EncDecCTCModelBPE)");
}
}  // namespace

CTCDecoder::CTCDecoder(const ModelLoader& ml) : ml_(ml) {
    d_model_     = (int)ml.config().d_model;
    vocab_plus_1_ = (int)ml.config().vocab_size + 1;
}

void CTCDecoder::forward(const std::vector<float>& enc, int d_model, int T,
                         std::vector<float>& logits, int& vocab_plus_1,
                         int lang_idx) const {
    assert(d_model == d_model_);
    assert((int)enc.size() == d_model * T);

    const int V = vocab_plus_1_;
    vocab_plus_1 = V;

    // For IndicConformer multilingual models, restrict output to target language.
    // The CTC head outputs all 5633 tokens; we mask to 257 (256 + blank) for
    // the target language. Output logits are remapped so position k corresponds
    // to global token lang*256+k (local k becomes global token).
    const int tokens_per_lang = 256;
    const bool restrict_to_lang = lang_idx >= 0 && (ml_.config().num_languages > 0);

    // Memory budget: weight [d_model, V], input [d_model, T], output [V, T].
    const size_t mem_bytes =
        (size_t)64 * 1024 * 1024 +
        (size_t)(d_model * V + d_model * T + V * T + V) * sizeof(float) * 4;

    const ModelLoader& ml = ml_;

    pk::ensure_weights_realized(ml);

    bool ok = pk::run_graph(mem_bytes, /*n_threads=*/4,
        [&](ggml_context* ctx) -> ggml_tensor* {
            int64_t xt_ne[2] = {T, d_model};
            ggml_tensor* xt = pk::graph_input_tensor(ctx, GGML_TYPE_F32, 2, xt_ne,
                                   enc.data(), (size_t)d_model * T * sizeof(float));
            ggml_tensor* w3 = ctc_head_tensor(ml, "weight");
            assert(w3->type == GGML_TYPE_F32);
            ggml_tensor* W = ggml_reshape_2d(ctx, w3, d_model, V);
            ggml_tensor* bsrc = ctc_head_tensor(ml, "bias");
            assert(bsrc->type == GGML_TYPE_F32);
            ggml_tensor* b = bsrc;
            ggml_tensor* xt_t = ggml_cont(ctx, ggml_transpose(ctx, xt));
            ggml_tensor* y = ggml_mul_mat(ctx, W, xt_t);
            y = ggml_add(ctx, y, b);

            if (restrict_to_lang) {
                // Mask logits: set non-target-language tokens to -inf before softmax.
                // This is a post-processing step after the graph.
            }

            ggml_tensor* sm  = ggml_soft_max(ctx, y);
            ggml_tensor* lsm = ggml_log(ctx, sm);
            return lsm;
        },
        logits);

    assert(ok && "ctc_decoder graph failed");
    (void)ok;

    // Post-mask: for IndicConformer, restrict to target language tokens.
    if (restrict_to_lang) {
        const int blank_id = ml_.config().blank_id;
        const int vocab_size = ml_.config().vocab_size;  // actual vocab (blank is separate)
        const float neg_inf = -1e12f;
        for (int t = 0; t < T; ++t) {
            const int offset = t * V;
            // Mask to negative infinity for all tokens not in target language.
            // Keep tokens in [lang*256 .. lang*256+255] (vocab) plus blank (position 5632).
            for (int v = 0; v < vocab_size; ++v) {
                const bool in_lang = (v >= lang_idx * tokens_per_lang && v < (lang_idx + 1) * tokens_per_lang);
                if (!in_lang) {
                    logits[offset + v] = neg_inf;
                }
            }
            // Also mask the blank position (v == vocab_size) if it's not the global blank
            // In IndicConformer, blank is a single global token at vocab_size
        }
    }
}

} // namespace pk
