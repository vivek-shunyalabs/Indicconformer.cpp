#!/usr/bin/env python3
"""Train English CTC head columns for IndicConformer with full data.

Trains 1024 new English token columns of the CTC decoder on ALL FLEURS EN data.
Saves weights to .npy for subsequent GGUF generation.

Usage:
    # Train
    python scripts/train_ctc_head_en.py --epochs 200

    # Then convert
    python scripts/convert_indic_onnx_to_gguf.py \
        --assets .../assets \
        --output models/indic_conformer_en.gguf \
        --tokens-per-lang 256 256 256 256 256 256 256 256 256 256 256 256 256 256 256 256 256 256 256 256 256 256 1024 \
        --ctc-weight-npy /tmp/ctc_weight_en.npy \
        --ctc-bias-npy /tmp/ctc_bias_en.npy \
        --en-tokenizer-model /tmp/en_bpe_1024.model \
        --nemo-gguf models/indic_conformer.gguf
"""
import argparse, json, gc, math, os, sys, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import sentencepiece as spm

from datasets import load_dataset
import onnxruntime as ort

# =========================================================================
# Mel frontend
# =========================================================================
def compute_mel(audio, sr=16000, n_mels=80, n_fft=512,
                win_length=400, hop_length=160, mag_power=2.0,
                preemph=0.0, log_zero_guard=2**-24):
    import librosa
    if preemph > 0:
        audio = np.append(audio[0], audio[1:] - preemph * audio[:-1])
    stft = librosa.stft(audio.astype(np.float64), n_fft=n_fft,
                        hop_length=hop_length, win_length=win_length,
                        window='hann', center=True)
    mag = np.abs(stft) ** mag_power
    mel_fb = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels,
                                 fmin=0.0, fmax=sr/2, norm='slaney', htk=True)
    mel_spec = mel_fb @ mag
    mel_spec = np.log10(np.maximum(mel_spec, log_zero_guard))
    mean = mel_spec.mean(axis=-1, keepdims=True)
    std = mel_spec.std(axis=-1, keepdims=True)
    return ((mel_spec - mean) / (std + 1e-5)).astype(np.float32)

# =========================================================================
# Encoder (ONNX Runtime)
# =========================================================================
class EncoderONNX:
    def __init__(self, assets_dir):
        provider = 'CUDAExecutionProvider' if torch.cuda.is_available() else 'CPUExecutionProvider'
        enc_path = os.path.join(assets_dir, "encoder.onnx")
        self.sess = ort.InferenceSession(enc_path, providers=[provider])
    def __call__(self, mel):
        lengths = np.array([mel.shape[2]], dtype=np.int64)
        out, _ = self.sess.run(None, {'audio_signal': mel, 'length': lengths})
        return out  # [1, 1024, T_out]

# =========================================================================
# Data
# =========================================================================
def load_fleurs(split='train', max_samples=None):
    ds = load_dataset('google/fleurs', 'en_us', split=split, streaming=True)
    samples = []
    for i, ex in enumerate(ds):
        audio = ex['audio']['array']
        sr = ex['audio']['sampling_rate']
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        samples.append((audio, ex['raw_transcription'].upper()))
        if max_samples and len(samples) >= max_samples:
            break
    return samples

# =========================================================================
# CTC Head Extension
# =========================================================================
class CTCHeadExtension(nn.Module):
    def __init__(self, d_model, existing_vocab, en_tokens, blank_id):
        super().__init__()
        V = existing_vocab + en_tokens + 1
        self.weight = nn.Parameter(torch.zeros(V, d_model))
        self.bias   = nn.Parameter(torch.zeros(V))
        self.existing_vocab = existing_vocab
        self.en_tokens = en_tokens
        self.blank_id = blank_id
        self.V = V

    def load_existing(self, gguf_path):
        import gguf
        reader = gguf.GGUFReader(gguf_path)
        w = b = None
        for t in reader.tensors:
            if 'decoder_layers.0.weight' in t.name:
                w = t.data[:, :, 0]
            if 'decoder_layers.0.bias' in t.name:
                b = t.data
        V_old = w.shape[0]
        print(f"  Existing weight: {w.shape}, bias: {b.shape}")

        with torch.no_grad():
            n_copy = min(V_old, self.V)
            self.weight[:n_copy] = torch.from_numpy(w[:n_copy])
            self.bias[:n_copy]   = torch.from_numpy(b[:n_copy])

            self.weight[:self.existing_vocab].requires_grad_(False)
            self.bias[:self.existing_vocab].requires_grad_(False)

            # Copy old blank to new blank position (preserves softmax norm)
            self.weight[self.blank_id] = torch.from_numpy(w[V_old-1:V_old])[0]
            self.bias[self.blank_id]   = torch.from_numpy(b[V_old-1:V_old])[0]
            self.weight[self.blank_id].requires_grad_(False)
            self.bias[self.blank_id].requires_grad_(False)

            # Xavier init for English columns
            nn.init.xavier_uniform_(self.weight[self.existing_vocab:self.blank_id])
            nn.init.zeros_(self.bias[self.existing_vocab:self.blank_id])

        n_trainable = self.V - self.existing_vocab - 1
        print(f"  Frozen: {self.existing_vocab + 1} columns (lang + blank), "
              f"Trainable: {n_trainable} columns (en)")

    def forward(self, enc_out):
        x = enc_out.transpose(1, 2)
        return F.linear(x, self.weight, self.bias)

    def get_masked_logsoftmax(self, enc_out):
        logits = self.forward(enc_out)
        en_off = self.existing_vocab
        mask = torch.full_like(logits, -1e12)
        mask[:, :, en_off:en_off + self.en_tokens] = logits[:, :, en_off:en_off + self.en_tokens]
        mask[:, :, self.blank_id] = logits[:, :, self.blank_id]
        return F.log_softmax(mask, dim=-1)

# =========================================================================
# Main
# =========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default="/home/vjviv/fresh_nemo/parakeet.cpp/models/indic_conformer.gguf")
    ap.add_argument("--output-ctc-weight", default="/tmp/ctc_weight_en.npy")
    ap.add_argument("--output-ctc-bias",   default="/tmp/ctc_bias_en.npy")
    ap.add_argument("--assets",
                    default=os.path.expanduser(
                        "~/.cache/huggingface/hub/models--ai4bharat--indic-conformer-600m-multilingual/snapshots/e9b71b369c048e2c6b634d4c131061c34e441179/assets"))
    ap.add_argument("--en-tokenizer", default="/tmp/en_bpe_1024.model")
    ap.add_argument("--max-samples", type=int, default=2602,
                    help="Max train samples (default: all 2602 FLEURS EN)")
    ap.add_argument("--test-samples", type=int, default=200,
                    help="Test samples for eval (default: 200)")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", default=None,
                    help="Resume from saved checkpoint .pt file")
    args = ap.parse_args()

    device = args.device
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == 'cuda' else ""))

    # 1. Tokenizer
    print("\n=== 1. Loading English tokenizer ===")
    sp = spm.SentencePieceProcessor()
    sp.load(args.en_tokenizer)
    en_vs = sp.vocab_size()
    print(f"  English vocab: {en_vs} tokens")

    # 2. Dimensions
    with open(os.path.join(args.assets, "vocab.json")) as f:
        vocab = json.load(f)
    lang_keys = list(vocab.keys())
    existing_vocab = len(lang_keys) * 256
    total_vocab    = existing_vocab + en_vs
    blank_id       = total_vocab
    d_model        = 1024
    print(f"\n=== 2. Dims: existing={existing_vocab} en={en_vs} total={total_vocab} blank={blank_id} ===")

    # 3. Load data
    print(f"\n=== 3. Loading FLEURS EN (train={args.max_samples}, test={args.test_samples}) ===")
    train_data = load_fleurs(split='train', max_samples=args.max_samples)
    test_data  = load_fleurs(split='test',  max_samples=args.test_samples)
    print(f"  Train: {len(train_data)}, Test: {len(test_data)}")

    # 4. Precompute encoder outputs
    print("\n=== 4. Precomputing encoder outputs ===")
    enc_onnx = EncoderONNX(args.assets)

    # Check for cached encoder outputs
    cache_dir = "/tmp/ctc_en_cache"
    os.makedirs(cache_dir, exist_ok=True)
    cache_prefix = f"fleuren_en_{args.max_samples}train_{args.test_samples}test"

    def precompute(data, name, cache_key):
        all_enc, all_ids, all_len = [], [], []
        for idx, (audio, transcript) in enumerate(data):
            mel  = compute_mel(audio)
            enc  = enc_onnx(mel[np.newaxis, :, :])[0]
            ids  = sp.encode(transcript, out_type=int)
            all_enc.append(enc)
            all_ids.append(torch.tensor(ids, dtype=torch.long))
            all_len.append(enc.shape[1])
            if (idx + 1) % 100 == 0:
                print(f"  {name}: {idx+1}/{len(data)} ({time.time()-t0:.0f}s)")
        return all_enc, all_ids, all_len

    t0 = time.time()
    train_enc, train_ids, train_len = precompute(train_data, "train", "train")
    test_enc,  test_ids,  test_len  = precompute(test_data,  "test",  "test")
    print(f"  Precompute total: {time.time()-t0:.0f}s")
    print(f"  Example: train_enc[0].shape={train_enc[0].shape}, ids={train_ids[0][:10]}")

    # 5. Build model
    print("\n=== 5. Building CTC head ===")
    model = CTCHeadExtension(d_model=d_model, existing_vocab=existing_vocab,
                              en_tokens=en_vs, blank_id=blank_id)

    if args.resume and os.path.exists(args.resume):
        print(f"  Resuming from {args.resume}")
        model.load_state_dict(torch.load(args.resume))
    else:
        model.load_existing(args.gguf)

    model = model.to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen    = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"  Params: frozen={frozen:,}, trainable={trainable:,}")

    # 6. Training
    print(f"\n=== 6. Training {args.epochs} epochs ===")
    optim = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs,
                                                            eta_min=args.min_lr)

    best_test_loss = float('inf')
    n_batches_per_epoch = max(1, len(train_enc) // args.batch_size)

    for epoch in range(args.epochs):
        model.train()
        total_loss, n_batch = 0.0, 0
        indices = np.random.permutation(len(train_enc))

        for start in range(0, len(indices), args.batch_size):
            batch_idx = indices[start:start + args.batch_size]
            bs = len(batch_idx)
            max_T = max(train_len[i] for i in batch_idx)
            max_U = max(len(train_ids[i]) for i in batch_idx)

            enc_b  = torch.zeros(bs, d_model, max_T, device=device)
            ids_b  = torch.full((bs, max_U), blank_id, dtype=torch.long, device=device)
            in_l   = torch.tensor([train_len[i] for i in batch_idx], dtype=torch.long, device=device)
            tgt_l  = torch.tensor([len(train_ids[i]) for i in batch_idx], dtype=torch.long, device=device)

            en_off = model.existing_vocab
            for bi, idx in enumerate(batch_idx):
                enc_b[bi, :, :train_len[idx]] = torch.from_numpy(train_enc[idx]).to(device)
                ids_b[bi, :len(train_ids[idx])] = (train_ids[idx].to(device) + en_off)

            logp = model.get_masked_logsoftmax(enc_b).transpose(0, 1)
            loss = F.ctc_loss(logp, ids_b, in_l, tgt_l, blank=blank_id,
                              reduction='mean', zero_infinity=True)

            if torch.isnan(loss):
                print(f"  NaN at epoch {epoch}, batch {n_batch}, skipping")
                continue

            optim.zero_grad()
            loss.backward()
            # Zero gradients on frozen rows
            with torch.no_grad():
                model.weight.grad[:existing_vocab] = 0
                model.bias.grad[:existing_vocab]   = 0
                if blank_id < model.weight.size(0):
                    model.weight.grad[blank_id] = 0
                    model.bias.grad[blank_id]   = 0
            optim.step()

            total_loss += loss.item()
            n_batch    += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batch, 1)
        lr_now = scheduler.get_last_lr()[0]

        # Eval every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0:
            model.eval()
            test_loss, n_test = 0.0, 0
            with torch.no_grad():
                for idx in range(len(test_enc)):
                    enc_t  = torch.from_numpy(test_enc[idx]).unsqueeze(0).to(device)
                    logp   = model.get_masked_logsoftmax(enc_t).transpose(0, 1)
                    en_off = model.existing_vocab
                    ids_t  = (test_ids[idx] + en_off).unsqueeze(0).to(device)
                    in_l_t = torch.tensor([test_len[idx]], dtype=torch.long, device=device)
                    tgt_lt = torch.tensor([len(test_ids[idx])], dtype=torch.long, device=device)
                    loss   = F.ctc_loss(logp, ids_t, in_l_t, tgt_lt,
                                        blank=blank_id, reduction='mean', zero_infinity=True)
                    test_loss += loss.item()
                    n_test += 1

            avg_test_loss = test_loss / max(n_test, 1)
            if avg_test_loss < best_test_loss:
                best_test_loss = avg_test_loss
                torch.save(model.state_dict(), "/tmp/ctc_head_en_best.pt")

            print(f"  Epoch {epoch+1:3d}/{args.epochs}: "
                  f"train={avg_loss:.3f} test={avg_test_loss:.3f} "
                  f"lr={lr_now:.2e}")
        elif (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:3d}/{args.epochs}: train={avg_loss:.3f} lr={lr_now:.2e}")

    print(f"\n=== 7. Saving best weights ===")
    model.load_state_dict(torch.load("/tmp/ctc_head_en_best.pt"))
    model.to('cpu')

    w_np = model.weight.detach().cpu().numpy()
    b_np = model.bias.detach().cpu().numpy()

    np.save(args.output_ctc_weight, w_np)
    np.save(args.output_ctc_bias,   b_np)
    print(f"  Saved: {args.output_ctc_weight} ({w_np.shape})")
    print(f"  Saved: {args.output_ctc_bias} ({b_np.shape})")
    print("\nDone!")

if __name__ == "__main__":
    main()
