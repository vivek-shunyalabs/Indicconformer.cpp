#include "ctc_decoder.hpp"
#include "ggml_graph.hpp"
#include "backend.hpp"
#include "ggml.h"
#include <cassert>
#include <cmath>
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
    // The CTC head outputs all global vocab + 1 tokens; we mask non-target tokens
    // to -inf BEFORE softmax (so the softmax partition function only includes the
    // target language block + blank, preserving the original model's behavior).
    const bool restrict_to_lang = lang_idx >= 0 && (ml_.config().num_languages > 0);

    // Memory budget: weight [d_model, V], input [d_model, T], output [V, T].
    const size_t mem_bytes =
        (size_t)64 * 1024 * 1024 +
        (size_t)(d_model * V + d_model * T + V * T + V) * sizeof(float) * 4;

    const ModelLoader& ml = ml_;

    pk::ensure_weights_realized(ml);

    // Raw logits (before softmax/mask) from ggml graph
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
            return y;  // raw logits [V, T]
        },
        logits);
    assert(ok && "ctc_decoder graph failed");
    (void)ok;

    // Language mask + softmax in C++ on the raw logits.
    // We mask BEFORE softmax so the partition function only sees target + blank.
    const float neg_inf = -1e12f;

    if (restrict_to_lang) {
        const auto& cfg = ml_.config();
        const int lang_off = cfg.lang_offset(lang_idx);
        const int lang_tpl = cfg.lang_tokens(lang_idx);
        const int vocab_size = cfg.lang_vocab_size();
        for (int t = 0; t < T; ++t) {
            float* row = logits.data() + (size_t)t * V;
            for (int v = 0; v < vocab_size; ++v) {
                const bool in_lang = (v >= lang_off && v < lang_off + lang_tpl);
                if (!in_lang) row[v] = neg_inf;
            }
            // row[V-1] = blank is always kept (it's > vocab_size-1)
        }
    }

    // In-place: log_softmax(row)
    for (int t = 0; t < T; ++t) {
        float* row = logits.data() + (size_t)t * V;
        // max for numerical stability
        float mx = row[0];
        for (int v = 1; v < V; ++v)
            if (row[v] > mx) mx = row[v];
        double sum = 0.0;
        for (int v = 0; v < V; ++v)
            sum += std::exp((double)(row[v] - mx));
        double logsum = mx + std::log(sum);
        for (int v = 0; v < V; ++v)
            row[v] = (float)((double)row[v] - logsum);
    }
}

} // namespace pk
