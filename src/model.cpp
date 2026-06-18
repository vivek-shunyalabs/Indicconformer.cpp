#include "model.hpp"

#include "audio_io.hpp"
#include "mel.hpp"
#include "mel_gpu.hpp"
#include "encoder.hpp"
#include "subsampling.hpp"
#include "ctc_decoder.hpp"
#include "search.hpp"
#include "tokenizer.hpp"
#include "prediction.hpp"
#include "joint.hpp"
#include "prompt_kernel.hpp"
#include "tdt.hpp"
#include "rnnt.hpp"
#include "transducer_batch.hpp"
#include "transcription.hpp"
#include "decode_types.hpp"
#include "backend.hpp"
#include "ggml_graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace pk {

namespace {
// Returns true when the arch string indicates a TDT/RNNT transducer head should
// be used by default (NeMo's cur_decoder='rnnt' for hybrid models).
// Returns false if the language index doesn't have an RNNT joint output (e.g.
// English in a multilingual model that only has CTC head for that language).
static bool effective_use_tdt(bool use_tdt, int lang_idx,
                              const ParakeetConfig& cfg,
                              const ModelLoader& loader) {
    if (!use_tdt) return false;
    if (lang_idx < 0 || cfg.num_languages == 0) return true;
    // Check per-language joint output exists
    if (lang_idx < (int)cfg.language_keys.size()) {
        std::string proj_w = "joint.joint_net.2."
                           + cfg.language_keys[lang_idx] + ".weight";
        if (!loader.tensor(proj_w)) return false;
    }
    return true;
}
bool arch_prefers_tdt(const std::string& arch) {
    return arch == "tdt"
        || arch == "hybrid_tdt_ctc"
        || arch == "rnnt"
        || arch == "hybrid_rnnt_ctc";
}
// Confusable Devanagari cluster: language codes where CTC logit LID accuracy is
// poor (~20-44%) because they share script, lexicon, and/or spoken form with
// neighboring languages. For these, we default to Hindi after LID detection.
// Looked up by code (not index) in case the model's language_keys ordering
// differs from the standard NeMo order.
static bool is_confusable_lang(int lang_idx,
                                const std::vector<std::string>& language_keys) {
    static const char* confusable[] = {"doi", "kok", "hi", "ks", "mai",
                                       "mr", "ne", "sa", "sd", "ur"};
    if (lang_idx < 0 || (size_t)lang_idx >= language_keys.size()) return false;
    const std::string& code = language_keys[(size_t)lang_idx];
    for (const char* c : confusable) if (code == c) return true;
    return false;
}

// Default LID language index (Hindi) for the confusable Devanagari cluster.
// Looks up "hi" in the model's language_keys so it works regardless of ordering.
static int default_lid_lang(const std::vector<std::string>& language_keys) {
    for (size_t i = 0; i < language_keys.size(); ++i)
        if (language_keys[i] == "hi") return (int)i;
    return 0; // fallback: first language
}

// Run full-sum softmax LID: sum exp(log-softmax) per language block over all
// frames. Returns the language index with the highest total probability mass.
static int detect_lang_from_logits(const float* logits, int T, int V,
                                   const pk::ParakeetConfig& cfg) {
    const int num_langs = (int)cfg.language_keys.size();
    const int vocab_size = (int)cfg.lang_vocab_size();
    std::vector<double> scores(num_langs, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int l = 0; l < num_langs; ++l) {
            double block = 0.0;
            const int tpl = cfg.lang_tokens(l);
            const int off = cfg.lang_offset(l);
            for (int k = 0; k < tpl; ++k) {
                const int v = off + k;
                if (v < vocab_size)
                    block += std::exp((double)logits[(size_t)t * V + v]);
            }
            scores[l] += block;
        }
    }
    return (int)(std::max_element(scores.begin(), scores.end()) - scores.begin());
}

// Set tokens not in the target language to -inf (log-prob = 0) in-place.
// Mirrors the post-mask loop in CTCDecoder::forward().
static void apply_language_mask(std::vector<float>& logits, int T, int V,
                                int lang_idx, const pk::ParakeetConfig& cfg) {
    const int vocab_size = (int)cfg.lang_vocab_size();
    const int lang_off = cfg.lang_offset(lang_idx);
    const int lang_tpl = cfg.lang_tokens(lang_idx);
    const float neg_inf = -1e12f;
    for (int t = 0; t < T; ++t) {
        const size_t offset = (size_t)t * V;
        for (int v = 0; v < vocab_size; ++v) {
            const bool in_lang = (v >= lang_off && v < lang_off + lang_tpl);
            if (!in_lang) logits[offset + v] = neg_inf;
        }
    }
}
} // namespace

std::unique_ptr<Model> Model::load(const std::string& gguf_path) {
    // unique_ptr<Model> via private ctor: construct then load. We avoid
    // std::make_unique (private ctor) and never throw out of here.
    std::unique_ptr<Model> m(new (std::nothrow) Model());
    if (!m) return nullptr;
    if (!m->loader_.load(gguf_path)) {
        return nullptr;
    }
    // Give the weights a CPU backend buffer ONCE so graphs reference them
    // directly as leaves (zero per-call copy). Done at load (vs. lazily on first
    // clone_weight) so the cost is paid up front, not per utterance.
    ensure_weights_realized(m->loader_);
    return m;
}

// Forward declarations: subsampling-tiling helpers are defined below (after the
// batched staging helpers) but used by the single-clip transcribe entry points.
static int safe_mel_window(const pk::ParakeetConfig& cfg);
static int subsampling_tile_for(const pk::ParakeetConfig& cfg,
                                const pk::ModelLoader& ml, int T_max);

int Model::resolve_prompt_index(const std::string& target_lang) const {
    const ParakeetConfig& cfg = loader_.config();
    if (!cfg.prompt.present) return -1;
    return cfg.prompt.resolve_index_or_throw(target_lang);
}

int Model::resolve_language_index(const std::string& target_lang) const {
    const ParakeetConfig& cfg = loader_.config();
    if (cfg.language_keys.empty()) return -1; // not a multilingual model
    if (target_lang == "auto") return Model::kLangAuto; // LID mode
    if (target_lang.empty()) return 0;         // default to first language
    for (size_t i = 0; i < cfg.language_keys.size(); ++i) {
        if (cfg.language_keys[i] == target_lang) return (int)i;
    }
    // Build a helpful error message listing available languages
    std::string msg = "parakeet: unknown target_lang '" + target_lang
                    + "'. Available languages:";
    for (const auto& k : cfg.language_keys) msg += " " + k;
    throw std::runtime_error(msg);
}

// Apply the prompt-conditioning projection in place on a channels-first encoder
// output [d_model, Tout], if the model is prompt-conditioned. No-op otherwise.
static void maybe_apply_prompt(const ModelLoader& loader, std::vector<float>& enc_out,
                               int d_model, int Tout, int prompt_index) {
    if (!loader.config().prompt.present) return;
    PromptKernel pk(loader);
    std::vector<float> projected;
    pk.apply(enc_out, d_model, Tout, prompt_index, projected);
    enc_out.swap(projected);
}

// Map local (per-language) token ID to global vocabulary ID for IndicConformer.
// Per-language joint head: positions 0..tokens_per_lang-1 = SentencePiece tokens
// (SP id 0 = <unk>, SP ids 1.. = real), position tokens_per_lang = blank.
// Global vocabulary: per-language blocks of uniform or variable size.
// Mapping: local k -> global lang_offset(lang) + k.
static int indic_map_token(int local_id, int lang_idx,
                           const pk::ParakeetConfig& cfg, int blank_id) {
    if (local_id < 0) return blank_id;
    const int tpl = cfg.lang_tokens(lang_idx);
    if (local_id >= tpl) return blank_id;
    int global = cfg.lang_offset(lang_idx) + local_id;
    const int total = cfg.lang_vocab_size();
    if (global >= total) global = total - 1;
    return global;
}

// Decode one item's encoder output (row-major [d_model, Tout], channels-first)
// into a transcript. Mirrors the tail of transcribe_16k exactly.
// lang_idx = -1 (default) uses the single-output projection (Parakeet);
// >= 0 selects the per-language output projection (IndicConformer).
static std::string decode_enc_out(const ModelLoader& loader,
                                  const std::vector<float>& enc_out,
                                  int d_model, int Tout, bool use_tdt,
                                  int lang_idx = -1) {
    const ParakeetConfig& cfg = loader.config();
    // Fall back to CTC when RNNT joint output missing for this language
    use_tdt = effective_use_tdt(use_tdt, lang_idx, cfg, loader);

    if (use_tdt) {
        std::vector<float> enc_row((size_t)Tout * d_model);
        for (int t = 0; t < Tout; ++t)
            for (int c = 0; c < d_model; ++c)
                enc_row[(size_t)t * d_model + c] = enc_out[(size_t)c * Tout + t];
        PredictionNet pred(loader);
        Joint        joint(loader);
        // Set language index for multilingual models (IndicConformer)
        if (lang_idx >= 0) joint.set_lang_index(lang_idx);
        const int max_symbols = static_cast<int>(cfg.max_symbols);
        std::vector<int32_t> ids;
        if (!cfg.tdt_durations.empty())
            ids = tdt_greedy(pred, joint, enc_row, Tout, d_model,
                             cfg.tdt_durations, (int)cfg.blank_id, max_symbols);
        else
            ids = rnnt_greedy(pred, joint, enc_row, Tout, d_model,
                              (int)cfg.blank_id, max_symbols);
        // For multilingual models, map local token IDs to global vocab IDs
        if (lang_idx >= 0 && cfg.num_languages > 0) {
            for (int32_t& id : ids) {
                id = indic_map_token((int)id, lang_idx,
                                     cfg, (int)cfg.blank_id);
            }
        }
        return detokenize(loader.tokenizer_pieces(), ids);
} else {
        CTCDecoder ctc(loader);
        std::vector<float> logits; int vocab_plus_1 = 0;

        if (lang_idx == Model::kLangAuto) {
            ctc.forward(enc_out, d_model, Tout, logits, vocab_plus_1, -1);
            const int detected = detect_lang_from_logits(logits.data(), Tout,
                                                         vocab_plus_1, cfg);
            lang_idx = is_confusable_lang(detected, cfg.language_keys)
                          ? default_lid_lang(cfg.language_keys)
                          : detected;
            apply_language_mask(logits, Tout, vocab_plus_1, lang_idx, cfg);
        } else {
            ctc.forward(enc_out, d_model, Tout, logits, vocab_plus_1, lang_idx);
        }

        std::vector<int32_t> ids = ctc_greedy(logits, Tout, vocab_plus_1,
                                               (int)cfg.blank_id);
        return detokenize(loader.tokenizer_pieces(), ids);
    }
}

std::string Model::transcribe_16k(const std::vector<float>& pcm16k,
                                  Decoder decoder,
                                  const std::string& target_lang) const {
    const ParakeetConfig& cfg = loader_.config();
    const int prompt_index = resolve_prompt_index(target_lang);
    const int lang_idx = resolve_language_index(target_lang);

    // 1. Log-mel front end -> feats [n_mels, T]. On a non-CPU backend run the
    //    heavy STFT/power/filterbank/log on the backend (GPU) via GpuMel; on CPU
    //    keep the byte-identical FFT-based MelFrontend.
    std::vector<float> feats;
    int n_mels = 0, T = 0;
    if (std::string(pk::global_backend().device_name()) != "cpu") {
        GpuMel gmel(loader_);
        gmel.compute(pcm16k, feats, n_mels, T);
    } else {
        MelFrontend mel(loader_);
        mel.compute(pcm16k, feats, n_mels, T);
    }

    // 2. FastConformer encoder -> enc_out [d_model, Tout] (channels-first).
    Encoder encoder(loader_);
    std::vector<float> enc_out;
    int d_model = 0, Tout = 0;
    // Long audio: the single-clip forward() would overflow ggml's 2^31 subsampling
    // limit. Delegate to the tiled batched path with a 1-item batch (faithful,
    // reuses forward_batch_tiled). Short audio keeps the fused single-clip path.
    const int sub_tile = subsampling_tile_for(cfg, loader_, T);
    if (sub_tile > 0) {
        MelBatch mb1;
        mb1.B = 1; mb1.n_mels = n_mels; mb1.T_max = T; mb1.valid_T = { T };
        mb1.data = feats;   // feats is [n_mels,T] = the B=1 batch buffer
        std::vector<std::vector<float>> eo; std::vector<int> vT;
        int dm1 = 0, To1 = 0;
        encoder.forward_batch_tiled(mb1, eo, dm1, To1, vT, sub_tile);
        enc_out = std::move(eo[0]);   // channels-first [d_model, vT[0]]
        d_model = dm1;
        Tout = vT[0];
    } else {
        encoder.forward(feats, n_mels, T, enc_out, d_model, Tout);
    }

    // 2b. Prompt conditioning (multilingual nemotron): project the encoder
    //     output with the selected language one-hot before decoding. No-op for
    //     other models (prompt.present == false).
    maybe_apply_prompt(loader_, enc_out, d_model, Tout, prompt_index);

    // Decide which head to use.
    const bool use_tdt = (decoder == Decoder::kTDT)
        || (decoder == Decoder::kDefault && arch_prefers_tdt(cfg.arch));

    return decode_enc_out(loader_, enc_out, d_model, Tout, use_tdt, lang_idx);
}

// Max mel frames per encoder pass before the first subsampling conv output
// (n_mels/2 * T/2 * conv_channels) approaches INT_MAX. ggml's CUDA unary (relu)
// kernel indexes elements with int32, so a tensor > 2^31 elements crashes
// ("invalid configuration argument"). Bound the per-pass first-conv tensor to a
// safe 1.5e9 elements: (n_mels/2)*(T/2)*C < 1.5e9  =>  T < 2*1.5e9 / ((n_mels/2)*C).
static int safe_mel_window(const pk::ParakeetConfig& cfg) {
    const long long per_t = (long long)((int)cfg.n_mels / 2) * (int)cfg.subsampling_conv_channels; // first-conv elems per output mel-row pair
    if (per_t <= 0) return 1 << 30;            // unknown config -> effectively no cap
    const long long bound = 1500000000LL;      // 1.5e9 elements, safe margin under 2^31
    long long win = (2 * bound) / per_t;        // T such that (n_mels/2)*(T/2)*C ~= bound
    if (win < 16384) win = 16384;               // floor for tiny/odd configs
    if (win > (1LL<<30)) win = (1LL<<30);
    return (int)win;
}

// Decide whether to tile the subsampling stage for a mel of T_max frames.
// Returns the tile size (output frames per tile, >0) to tile, or 0 to use the
// fused path. Tiling engages for long audio (first subsampling conv would exceed
// ggml's 2^31 element limit) or when PARAKEET_SUBSAMPLING_TILE forces it (testing).
static int subsampling_tile_for(const pk::ParakeetConfig& cfg,
                                const pk::ModelLoader& ml, int T_max) {
    if (const char* e = std::getenv("PARAKEET_SUBSAMPLING_TILE")) {
        const int t = std::atoi(e);
        if (t > 0) return t;
    }
    const int win = safe_mel_window(cfg);
    if (T_max > win) return pk::Subsampling(ml).subsample_len(win);
    return 0;
}

// Stage a batch of 16 kHz mono clips into a MelBatch: per-clip log-mel
// (GpuMel on a non-CPU backend, else the byte-identical FFT MelFrontend),
// zero-padded and stacked to the batch's longest clip (T_max). data layout is
// [B][n_mels][T_max], index (b*n_mels+m)*T_max+t; valid_T[b] is each clip's
// true frame count.
static MelBatch build_mel_batch(const ModelLoader& loader,
                                const std::vector<std::vector<float>>& pcms16k) {
    const bool gpu = std::string(pk::global_backend().device_name()) != "cpu";
    MelBatch mb;
    mb.B = (int)pcms16k.size();
    std::vector<std::vector<float>> feats(mb.B);
    std::vector<int> Ts(mb.B, 0);
    int n_mels = 0;
    for (int b = 0; b < mb.B; ++b) {
        int nm = 0, T = 0;
        if (gpu) { GpuMel g(loader); g.compute(pcms16k[b], feats[b], nm, T); }
        else     { MelFrontend m(loader); m.compute(pcms16k[b], feats[b], nm, T); }
        n_mels = nm; Ts[b] = T;
    }
    mb.n_mels = n_mels;
    mb.T_max = 0;
    for (int b = 0; b < mb.B; ++b) mb.T_max = std::max(mb.T_max, Ts[b]);
    mb.valid_T = Ts;
    mb.data.assign((size_t)mb.B * n_mels * mb.T_max, 0.0f);
    for (int b = 0; b < mb.B; ++b)
        for (int m = 0; m < n_mels; ++m)
            for (int t = 0; t < Ts[b]; ++t)
                mb.data[((size_t)b * n_mels + m) * mb.T_max + t] =
                    feats[b][(size_t)m * Ts[b] + t];
    return mb;
}

// Transpose the batched encoder outputs (channels-first [d_model, valid_Tout[b]])
// into per-item row-major [valid_Tout[b], d_model] for the transducer decoder.
static void batch_enc_to_row_major(const std::vector<std::vector<float>>& enc_outs,
                                   const std::vector<int>& valid_Tout, int d_model,
                                   std::vector<std::vector<float>>& encs,
                                   std::vector<int>& Ts) {
    const int B = (int)enc_outs.size();
    encs.assign(B, {}); Ts.assign(B, 0);
    for (int b = 0; b < B; ++b) {
        const int tb = valid_Tout[b];
        Ts[b] = tb;
        encs[b].resize((size_t)tb * d_model);
        for (int t = 0; t < tb; ++t)
            for (int c = 0; c < d_model; ++c)
                encs[b][(size_t)t * d_model + c] = enc_outs[b][(size_t)c * tb + t];
    }
}

std::vector<std::string> Model::transcribe_16k_batch(
    const std::vector<std::vector<float>>& pcms16k, Decoder decoder,
    const std::string& target_lang) const {
    const ParakeetConfig& cfg = loader_.config();
    const int prompt_index = resolve_prompt_index(target_lang);
    const bool use_tdt = (decoder == Decoder::kTDT)
        || (decoder == Decoder::kDefault && arch_prefers_tdt(cfg.arch));

    // 1. Per-clip mel, then stack to T_max.
    MelBatch mb = build_mel_batch(loader_, pcms16k);

    // 2. Batched encoder.
    Encoder encoder(loader_);
    std::vector<std::vector<float>> enc_outs; int d_model = 0, Tout = 0;
    std::vector<int> valid_Tout;
    // Long audio: the first subsampling conv would exceed ggml's 2^31 element limit.
    // Tile the subsampling stage (faithful; see Encoder::forward_batch_tiled). An env
    // override forces the tiled path for testing on short clips.
    const int sub_tile = subsampling_tile_for(cfg, loader_, mb.T_max);
    if (sub_tile > 0) {
        encoder.forward_batch_tiled(mb, enc_outs, d_model, Tout, valid_Tout, sub_tile);
    } else {
        encoder.forward_batch(mb, enc_outs, d_model, Tout, valid_Tout);
    }

    // 2b. Prompt conditioning per item (one language for the whole batch). No-op
    //     for non-prompt models.
    for (int b = 0; b < mb.B; ++b)
        maybe_apply_prompt(loader_, enc_outs[b], d_model, valid_Tout[b], prompt_index);

    // 3. Decode (each enc_out is [d_model, valid_Tout[b]]).
    const int lang_idx = resolve_language_index(target_lang);
    // Fall back to CTC when RNNT joint output missing for this language
    const bool can_tdt = effective_use_tdt(use_tdt, lang_idx, cfg, loader_);
    std::vector<std::string> outs(mb.B);
    if (can_tdt) {
        // Batched transducer (TDT/RNNT) greedy decode: build per-item row-major
        // [T, d_model] from the channels-first [d_model, T] encoder outputs.
        std::vector<std::vector<float>> encs;
        std::vector<int> Ts;
        batch_enc_to_row_major(enc_outs, valid_Tout, d_model, encs, Ts);
        PredictionNet pred(loader_);
        Joint        joint(loader_);
        if (lang_idx >= 0) joint.set_lang_index(lang_idx);
        std::vector<std::vector<int32_t>> ids;
        pk::transducer_greedy_batch(pred, joint, encs, Ts, d_model,
                                    cfg.tdt_durations, (int)cfg.blank_id,
                                    (int)cfg.max_symbols, ids, nullptr);
        for (int b = 0; b < mb.B; ++b) {
            // Map local token IDs to global vocab IDs for multilingual models
            if (lang_idx >= 0 && cfg.num_languages > 0) {
                for (int32_t& id : ids[b])
                    id = indic_map_token((int)id, lang_idx,
                                         cfg, (int)cfg.blank_id);
            }
            outs[b] = detokenize(loader_.tokenizer_pieces(), ids[b]);
        }
    } else {
        // CTC stays per-item (no autoregressive decode to batch).
        for (int b = 0; b < mb.B; ++b)
            outs[b] = decode_enc_out(loader_, enc_outs[b], d_model, valid_Tout[b], use_tdt, lang_idx);
    }
    return outs;
}

std::vector<std::string> Model::transcribe_pcm_batch(
    const std::vector<std::vector<float>>& pcms, int sample_rate,
    Decoder decoder, const std::string& target_lang) const {
    if (sample_rate <= 0) {
        throw std::runtime_error("parakeet: invalid sample_rate");
    }
    std::vector<std::vector<float>> r(pcms.size());
    for (size_t i = 0; i < pcms.size(); ++i)
        r[i] = (sample_rate == 16000) ? pcms[i]
                                      : resample_linear(pcms[i], sample_rate, 16000);
    return transcribe_16k_batch(r, decoder, target_lang);
}

// Decode one item's encoder output (channels-first [d_model, Tout]) into a
// Transcription (text + per-word timestamps + tokens). Mirrors the decode tail
// of transcribe_16k_with_timestamps exactly.
static Transcription decode_enc_out_with_timestamps(
        const ModelLoader& loader, const std::vector<float>& enc_out,
        int d_model, int Tout, bool use_tdt, float frame_sec,
        int lang_idx = -1) {
    const ParakeetConfig& cfg = loader.config();
    // Fall back to CTC when RNNT joint output missing for this language
    use_tdt = effective_use_tdt(use_tdt, lang_idx, cfg, loader);
    Transcription result;
    std::vector<TokenInfo> toks;
    if (use_tdt) {
        std::vector<float> enc_row((size_t)Tout * d_model);
        for (int t = 0; t < Tout; ++t)
            for (int c = 0; c < d_model; ++c)
                enc_row[(size_t)t * d_model + c] = enc_out[(size_t)c * Tout + t];
        PredictionNet pred(loader);
        Joint        joint(loader);
        if (lang_idx >= 0) joint.set_lang_index(lang_idx);
        const int max_symbols = (int)cfg.max_symbols;
        if (!cfg.tdt_durations.empty())
            tdt_greedy(pred, joint, enc_row, Tout, d_model, cfg.tdt_durations,
                       (int)cfg.blank_id, max_symbols, &toks);
        else
            rnnt_greedy(pred, joint, enc_row, Tout, d_model,
                        (int)cfg.blank_id, max_symbols, &toks);
        // Map local token IDs to global vocab IDs for multilingual models
        if (lang_idx >= 0 && cfg.num_languages > 0) {
            for (TokenInfo& ti : toks)
                ti.id = indic_map_token((int)ti.id, lang_idx,
                                        cfg, (int)cfg.blank_id);
        }
    } else {
        CTCDecoder ctc(loader);
        std::vector<float> logits; int vocab_plus_1 = 0;

        if (lang_idx == Model::kLangAuto) {
            ctc.forward(enc_out, d_model, Tout, logits, vocab_plus_1, -1);
            const int detected = detect_lang_from_logits(logits.data(), Tout,
                                                         vocab_plus_1, cfg);
            lang_idx = is_confusable_lang(detected, cfg.language_keys)
                          ? default_lid_lang(cfg.language_keys)
                          : detected;
            apply_language_mask(logits, Tout, vocab_plus_1, lang_idx, cfg);
        } else {
            ctc.forward(enc_out, d_model, Tout, logits, vocab_plus_1, lang_idx);
        }

        ctc_greedy(logits, Tout, vocab_plus_1, (int)cfg.blank_id, &toks);
        // NeMo CTC word end_offset is the NEXT collapsed token's start frame
        // (cumulative run lengths), not start+1. ctc_greedy emits span == 1;
        // rewrite each token's span to (next_frame - frame) so group_words'
        // frame+span rule reproduces NeMo's end_offset. The final token keeps
        // span == 1 (its true run length is unknown to the collapse, and within
        // the 1-frame word-end tolerance).
        for (size_t i = 0; i + 1 < toks.size(); ++i)
            toks[i].span = toks[i + 1].frame - toks[i].frame;
    }
    std::vector<int32_t> ids;
    ids.reserve(toks.size());
    for (const TokenInfo& ti : toks) ids.push_back(ti.id);
    result.text   = detokenize(loader.tokenizer_pieces(), ids);
    result.words  = group_words(toks, loader.tokenizer_pieces(), frame_sec);
    result.tokens = std::move(toks);
    return result;
}

Transcription Model::transcribe_16k_with_timestamps(
    const std::vector<float>& pcm16k, Decoder decoder,
    const std::string& target_lang) const {
    const ParakeetConfig& cfg = loader_.config();
    const int prompt_index = resolve_prompt_index(target_lang);
    const int lang_idx = resolve_language_index(target_lang);

    // frame_sec = hop_length * subsampling_factor / sample_rate (= 0.08 s here).
    // This is NeMo's window_stride * subsampling_factor (window_stride =
    // hop_length / sample_rate).
    const float frame_sec =
        (float)cfg.hop_length * (float)cfg.subsampling_factor / (float)cfg.sample_rate;

    // 1. Log-mel front end -> feats [n_mels, T]. On a non-CPU backend run the
    //    heavy STFT/power/filterbank/log on the backend (GPU) via GpuMel; on CPU
    //    keep the byte-identical FFT-based MelFrontend.
    std::vector<float> feats;
    int n_mels = 0, T = 0;
    if (std::string(pk::global_backend().device_name()) != "cpu") {
        GpuMel gmel(loader_);
        gmel.compute(pcm16k, feats, n_mels, T);
    } else {
        MelFrontend mel(loader_);
        mel.compute(pcm16k, feats, n_mels, T);
    }

    // 2. FastConformer encoder -> enc_out [d_model, Tout] (channels-first).
    Encoder encoder(loader_);
    std::vector<float> enc_out;
    int d_model = 0, Tout = 0;
    // Long audio: the single-clip forward() would overflow ggml's 2^31 subsampling
    // limit. Delegate to the tiled batched path with a 1-item batch (faithful,
    // reuses forward_batch_tiled). Short audio keeps the fused single-clip path.
    const int sub_tile = subsampling_tile_for(cfg, loader_, T);
    if (sub_tile > 0) {
        MelBatch mb1;
        mb1.B = 1; mb1.n_mels = n_mels; mb1.T_max = T; mb1.valid_T = { T };
        mb1.data = feats;   // feats is [n_mels,T] = the B=1 batch buffer
        std::vector<std::vector<float>> eo; std::vector<int> vT;
        int dm1 = 0, To1 = 0;
        encoder.forward_batch_tiled(mb1, eo, dm1, To1, vT, sub_tile);
        enc_out = std::move(eo[0]);   // channels-first [d_model, vT[0]]
        d_model = dm1;
        Tout = vT[0];
    } else {
        encoder.forward(feats, n_mels, T, enc_out, d_model, Tout);
    }

    // 2b. Prompt conditioning (nemotron): project before decode. No-op otherwise.
    maybe_apply_prompt(loader_, enc_out, d_model, Tout, prompt_index);

    const bool use_tdt = (decoder == Decoder::kTDT)
        || (decoder == Decoder::kDefault && arch_prefers_tdt(cfg.arch));

    Transcription result = decode_enc_out_with_timestamps(
        loader_, enc_out, d_model, Tout, use_tdt, frame_sec, lang_idx);
    return result;
}

std::vector<Transcription> Model::transcribe_16k_batch_with_timestamps(
        const std::vector<std::vector<float>>& pcms16k, Decoder decoder,
        const std::string& target_lang) const {
    const ParakeetConfig& cfg = loader_.config();
    const int prompt_index = resolve_prompt_index(target_lang);
    const int lang_idx = resolve_language_index(target_lang);
    const float frame_sec =
        (float)cfg.hop_length * (float)cfg.subsampling_factor / (float)cfg.sample_rate;
    const bool use_tdt = (decoder == Decoder::kTDT)
        || (decoder == Decoder::kDefault && arch_prefers_tdt(cfg.arch));

    MelBatch mb = build_mel_batch(loader_, pcms16k);

    Encoder encoder(loader_);
    std::vector<std::vector<float>> enc_outs; int d_model = 0, Tout = 0;
    std::vector<int> valid_Tout;
    // Long audio: the first subsampling conv would exceed ggml's 2^31 element limit.
    // Tile the subsampling stage (faithful; see Encoder::forward_batch_tiled). An env
    // override forces the tiled path for testing on short clips.
    const int sub_tile = subsampling_tile_for(cfg, loader_, mb.T_max);
    if (sub_tile > 0) {
        encoder.forward_batch_tiled(mb, enc_outs, d_model, Tout, valid_Tout, sub_tile);
    } else {
        encoder.forward_batch(mb, enc_outs, d_model, Tout, valid_Tout);
    }

    // Prompt conditioning per item (one language for the whole batch). No-op
    // for non-prompt models.
    for (int b = 0; b < mb.B; ++b)
        maybe_apply_prompt(loader_, enc_outs[b], d_model, valid_Tout[b], prompt_index);

    // Fall back to CTC when RNNT joint output missing for this language
    const bool can_tdt = effective_use_tdt(use_tdt, lang_idx, cfg, loader_);
    std::vector<Transcription> outs(mb.B);
    if (can_tdt) {
        // Batched transducer (TDT/RNNT) greedy decode with timestamps. Build
        // per-item row-major [T, d_model] from channels-first [d_model, T].
        std::vector<std::vector<float>> encs;
        std::vector<int> Ts;
        batch_enc_to_row_major(enc_outs, valid_Tout, d_model, encs, Ts);
        PredictionNet pred(loader_);
        Joint        joint(loader_);
        if (lang_idx >= 0) joint.set_lang_index(lang_idx);
        std::vector<std::vector<int32_t>> ids;
        std::vector<std::vector<TokenInfo>> toks;
        pk::transducer_greedy_batch(pred, joint, encs, Ts, d_model,
                                    cfg.tdt_durations, (int)cfg.blank_id,
                                    (int)cfg.max_symbols, ids, &toks);
        // Assemble each Transcription exactly as decode_enc_out_with_timestamps'
        // transducer tail does.
        for (int b = 0; b < mb.B; ++b) {
            // Map local token IDs to global vocab IDs for multilingual models
            if (lang_idx >= 0 && cfg.num_languages > 0) {
                for (TokenInfo& ti : toks[b])
                    ti.id = indic_map_token((int)ti.id, lang_idx,
                                            cfg, (int)cfg.blank_id);
            }
            Transcription& result = outs[b];
            result.text   = detokenize(loader_.tokenizer_pieces(), ids[b]);
            result.words  = group_words(toks[b], loader_.tokenizer_pieces(), frame_sec);
            result.tokens = std::move(toks[b]);
        }
    } else {
        // CTC stays per-item (not a transducer; no autoregressive decode).
        for (int b = 0; b < mb.B; ++b)
            outs[b] = decode_enc_out_with_timestamps(
                loader_, enc_outs[b], d_model, valid_Tout[b], use_tdt, frame_sec, lang_idx);
    }
    return outs;
}

std::vector<Transcription> Model::transcribe_pcm_batch_with_timestamps(
        const std::vector<std::vector<float>>& pcms, int sample_rate,
        Decoder decoder, const std::string& target_lang) const {
    if (sample_rate <= 0) {
        throw std::runtime_error("parakeet: invalid sample_rate");
    }
    std::vector<std::vector<float>> r(pcms.size());
    for (size_t i = 0; i < pcms.size(); ++i)
        r[i] = (sample_rate == 16000) ? pcms[i]
                                      : resample_linear(pcms[i], sample_rate, 16000);
    return transcribe_16k_batch_with_timestamps(r, decoder, target_lang);
}

std::string Model::transcribe_pcm(const std::vector<float>& pcm, int sample_rate,
                                  Decoder decoder, const std::string& target_lang) const {
    if (sample_rate <= 0) {
        throw std::runtime_error("parakeet: invalid sample_rate");
    }
    if (sample_rate == 16000) {
        return transcribe_16k(pcm, decoder, target_lang);
    }
    std::vector<float> pcm16k = resample_linear(pcm, sample_rate, 16000);
    return transcribe_16k(pcm16k, decoder, target_lang);
}

std::string Model::transcribe_path(const std::string& wav_path,
                                   Decoder decoder, const std::string& target_lang) const {
    Audio audio;
    if (!load_audio_16k_mono(wav_path, audio)) {
        throw std::runtime_error("parakeet: failed to load audio: " + wav_path);
    }
    // load_audio_16k_mono already resamples to 16 kHz mono.
    return transcribe_16k(audio.samples, decoder, target_lang);
}

Transcription Model::transcribe_with_timestamps(
    const std::vector<float>& pcm, int sample_rate, Decoder decoder,
    const std::string& target_lang) const {
    if (sample_rate <= 0) {
        throw std::runtime_error("parakeet: invalid sample_rate");
    }
    if (sample_rate == 16000) {
        return transcribe_16k_with_timestamps(pcm, decoder, target_lang);
    }
    std::vector<float> pcm16k = resample_linear(pcm, sample_rate, 16000);
    return transcribe_16k_with_timestamps(pcm16k, decoder, target_lang);
}

Transcription Model::transcribe_path_with_timestamps(
    const std::string& wav_path, Decoder decoder,
    const std::string& target_lang) const {
    Audio audio;
    if (!load_audio_16k_mono(wav_path, audio)) {
        throw std::runtime_error("parakeet: failed to load audio: " + wav_path);
    }
    return transcribe_16k_with_timestamps(audio.samples, decoder, target_lang);
}

} // namespace pk
