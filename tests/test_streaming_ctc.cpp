#include "model_loader.hpp"
#include "streaming_encoder.hpp"
#include "ctc_decoder.hpp"
#include "mel.hpp"
#include "encoder.hpp"
#include "audio_io.hpp"
#include "search.hpp"
#include <cstdio>
#include <vector>
#include <cstring>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <audio.wav>\n", argv[0]);
        return 1;
    }

    pk::ModelLoader ml;
    if (!ml.load(argv[1])) {
        std::fprintf(stderr, "Failed to load model\n"); return 1;
    }

    // Load audio (already resampled to 16k mono)
    pk::Audio audio;
    if (!pk::load_audio_16k_mono(argv[2], audio)) {
        std::fprintf(stderr, "Failed to load audio\n"); return 1;
    }
    std::printf("Audio: %.2fs (%d samples @16k)\n",
                (double)audio.samples.size()/audio.sample_rate,
                (int)audio.samples.size());

    // Compute mel spectrogram
    pk::MelFrontend mel(ml);
    std::vector<float> feats;
    int n_mels = 0, T = 0;
    mel.compute(audio.samples, feats, n_mels, T);
    std::printf("Mel: %d frames x %d channels\n", T, n_mels);

    const int D = ml.config().d_model;

    // OFFLINE encoder (reference)
    pk::Encoder encoder(ml);
    std::vector<float> enc_off;
    int dmo = 0, To = 0;
    encoder.forward(feats, n_mels, T, enc_off, dmo, To);
    std::printf("Offline encoder: %d frames\n", To);

    // STREAMING encoder (chunked, accumulate at end)
    pk::StreamingEncoder senc(ml);
    std::vector<float> enc_stream;
    int offset = 0;
    int step = 0;
    while (offset < T) {
        int nf = (step == 0) ? senc.chunk_size_first() : senc.chunk_size();
        int pre = (step == 0) ? 0 : senc.pre_encode_cache_size();
        int ws = std::max(0, offset - pre);
        int we = std::min(T, offset + nf);
        int wf = we - ws;
        std::vector<float> win(wf * n_mels);
        if (wf > 0)
            std::memcpy(win.data(), feats.data() + ws * n_mels,
                        wf * n_mels * sizeof(float));
        bool last = (we >= T);
        int nv = 0;
        auto co = senc.step(win, wf, last, nv);
        if (nv > 0)
            enc_stream.insert(enc_stream.end(), co.begin(), co.end());
        std::printf("  chunk %d [%4d..%4d] wf=%d nv=%d total=%zu\n",
                    step, ws, we, wf, nv, enc_stream.size()/D);
        offset += nf;
        step++;
    }
    int Tstream = (int)enc_stream.size() / D;
    std::printf("Streaming encoder: %d frames\n", Tstream);

    // Compare offline vs streaming encoder output
    int Tmin = std::min(To, Tstream);
    double max_diff = 0.0;
    for (int i = 0; i < Tmin * D; i++) {
        double d = std::abs((double)enc_off[i] - (double)enc_stream[i]);
        if (d > max_diff) max_diff = d;
    }
    std::printf("Max diff offline vs streaming: %.6f\n", max_diff);

    if (max_diff < 0.01f)
        std::printf("=> PASS: streaming encoder matches offline\n");
    else
        std::printf("=> WARNING: streaming encoder differs from offline\n");

    // CTC decode the streaming encoder output
    const int V = ml.config().vocab_size + 1;
    std::vector<float> logits((size_t)Tstream * V);
    int Vref = V;
    pk::CTCDecoder ctc(ml);
    ctc.forward(enc_stream, D, Tstream, logits, Vref, 0);
    std::vector<int32_t> toks = pk::ctc_greedy(
        logits, Tstream, V, (int)ml.config().blank_id);

    // Detokenize
    const auto& pieces = ml.tokenizer_pieces();
    std::string text;
    for (int id : toks) {
        if (id >= 0 && id < (int)pieces.size())
            text += pieces[id];
    }
    for (auto& c : text) if (c == 0x2581) c = ' ';
    std::printf("Transcript: %s\n", text.c_str());
    return 0;
}
