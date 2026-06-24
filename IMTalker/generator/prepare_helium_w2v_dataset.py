"""Build the (Helium, Wav2Vec2-teacher) training cache for HeliumToWav2VecFrontendAdapter.

For every LibriSpeech utterance this script:
  1. Resamples the utterance to 24kHz (Mimi/Moshi) and keeps the native 16kHz
     copy (Wav2Vec2-base-960h's expected rate).
  2. Slices it into fixed-length, non-overlapping windows of ``--window_sec``
     seconds (zero-padding the last partial window) -- this matches the live
     engine's "adapter sees a full N-token Helium window" contract
     (see ``LiveHeliumFMEngine``/``StudioNativeLiveAdapter`` docstrings) and
     means every cached shard has identical tensor shapes, so training-time
     batching needs no padding/masking.
  3. Runs each window through the frozen Moshi/PersonaPlex LM (raw Helium
     hidden states, 12.5Hz, 4096-dim) and the frozen Wav2Vec2-base-960h
     teacher (projected frontend + final encoder hidden states, ~50Hz, 768-dim).
  4. Caches the triple to one ``.pt`` shard and appends it to a manifest file
     consumed by ``adapter_dataset.HeliumWav2VecWindowDataset``.

Run once per split, e.g.:
    python prepare_helium_w2v_dataset.py --split train --subset train-clean-100 ...
    python prepare_helium_w2v_dataset.py --split val   --subset dev-clean       ...

For multi-GPU preprocessing throughput, launch one process per GPU with
``--shard_index i --num_shards N`` (each process takes every Nth utterance) --
this is a one-off batch job, not the training loop, so plain process-level
sharding is simpler and just as effective as DDP here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio
from transformers import Wav2Vec2FeatureExtractor

ROOT = Path(__file__).resolve().parent.parent  # IMTalker/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from generator.helium_extraction import (  # noqa: E402
    HELIUM_DIM,
    HELIUM_RATE_HZ,
    MIMI_FRAME_SIZE,
    MIMI_SR,
    extract_raw_helium,
    load_moshi_mimi_and_lm,
)
from generator.wav2vec2 import Wav2VecModel  # noqa: E402
from generator.adapter_dataset import read_manifest, write_manifest  # noqa: E402

WAV2VEC_SR = 16_000
CACHE_META_NAME = "cache_meta.json"


@torch.no_grad()
def extract_teacher(teacher: Wav2VecModel, feat_proc: Wav2Vec2FeatureExtractor, wav_16k: torch.Tensor, device: torch.device):
    """Frozen Wav2Vec2-base-960h teacher: projected frontend + final encoder hidden."""
    wav_np = wav_16k.squeeze(0).cpu().numpy()
    inputs = feat_proc(wav_np, sampling_rate=WAV2VEC_SR, return_tensors="pt")
    input_values = inputs.input_values.to(device=device, dtype=torch.float32)

    extract_features = teacher.feature_extractor(input_values)
    extract_features = extract_features.transpose(1, 2)
    frontend, _ = teacher.feature_projection(extract_features)
    encoder_outputs = teacher.encoder(frontend)
    final = encoder_outputs[0]
    if teacher.adapter is not None:
        final = teacher.adapter(final)
    return frontend.squeeze(0).float().contiguous(), final.squeeze(0).float().contiguous()


def resample_to(wav: torch.Tensor, sr: int, target_sr: int) -> torch.Tensor:
    if sr == target_sr:
        return wav
    return torchaudio.functional.resample(wav, sr, target_sr)


def pad_or_crop(wav: torch.Tensor, n_samples: int) -> tuple[torch.Tensor, float]:
    """Zero-pad/crop the last dim to exactly ``n_samples``; returns (wav, valid_fraction)."""
    cur = wav.shape[-1]
    if cur >= n_samples:
        return wav[..., :n_samples], 1.0
    out = F.pad(wav, (0, n_samples - cur))
    return out, cur / float(n_samples)


def iter_librispeech(root: str, subset: str, download: bool):
    dataset = torchaudio.datasets.LIBRISPEECH(root, url=subset, download=download)
    for idx in range(len(dataset)):
        waveform, sample_rate, _transcript, speaker_id, chapter_id, utterance_id = dataset[idx]
        utt_id = f"{speaker_id}-{chapter_id}-{utterance_id}"
        yield utt_id, waveform, sample_rate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--librispeech_root", required=True, help="torchaudio LIBRISPEECH root (download/cache dir)")
    parser.add_argument("--subset", default="train-clean-100", help="LibriSpeech subset, e.g. train-clean-100, dev-clean")
    parser.add_argument("--split", required=True, choices=["train", "val"], help="Manifest split label")
    parser.add_argument("--download", action="store_true", help="Download the LibriSpeech subset if missing")
    parser.add_argument("--output_dir", required=True, help="Cache root: shards + manifests written here")

    parser.add_argument("--window_sec", type=float, default=8.0, help="Fixed window length fed to the adapter at train time")
    parser.add_argument("--min_valid_fraction", type=float, default=0.15, help="Skip windows whose real (non-padded) audio is below this fraction")
    parser.add_argument("--max_utterances", type=int, default=0, help="0 = no cap; otherwise stop after N utterances (smoke testing)")
    parser.add_argument("--shard_index", type=int, default=0, help="This process's shard index for multi-process preprocessing")
    parser.add_argument("--num_shards", type=int, default=1, help="Total number of parallel preprocessing processes")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract shards that already exist on disk")
    parser.add_argument("--fp16_cache", action="store_true", default=True, help="Store cached tensors as float16")
    parser.add_argument("--no_fp16_cache", dest="fp16_cache", action="store_false")
    parser.add_argument("--log_every", type=int, default=20)

    parser.add_argument("--device", default="cuda")
    parser.add_argument("--moshi_root", default="/workspace/moshi")
    parser.add_argument("--mimi_hf_repo", default="kyutai/moshiko-pytorch-bf16")
    parser.add_argument("--moshi_weight", default="")
    parser.add_argument("--mimi_weight", default="")
    parser.add_argument("--tokenizer", default="")
    parser.add_argument("--quantize_4bit", action="store_true")
    parser.add_argument("--num_codebooks", type=int, default=8)
    parser.add_argument("--moshi_context", type=int, default=None)

    parser.add_argument("--wav2vec_model_path", required=True)

    args = parser.parse_args()

    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    shard_dir = output_dir / "shards" / args.split
    shard_dir.mkdir(parents=True, exist_ok=True)

    t_h_win = max(1, round(args.window_sec * HELIUM_RATE_HZ))
    window_samples_24k = t_h_win * MIMI_FRAME_SIZE
    actual_window_sec = window_samples_24k / MIMI_SR
    window_samples_16k = round(actual_window_sec * WAV2VEC_SR)
    print(
        f"[prepare] window_sec={args.window_sec} -> t_h_win={t_h_win} frames "
        f"({actual_window_sec:.3f}s actual), window_samples_24k={window_samples_24k}, "
        f"window_samples_16k={window_samples_16k}",
        flush=True,
    )

    print("[prepare] loading Moshi mimi+lm...", flush=True)
    mimi, lm = load_moshi_mimi_and_lm(
        moshi_root=args.moshi_root,
        mimi_hf_repo=args.mimi_hf_repo,
        device=device,
        moshi_weight=args.moshi_weight,
        mimi_weight=args.mimi_weight,
        tokenizer=args.tokenizer,
        quantize_4bit=args.quantize_4bit,
        num_codebooks=args.num_codebooks,
        context=args.moshi_context,
    )

    print(f"[prepare] loading Wav2Vec2 teacher from {args.wav2vec_model_path}...", flush=True)
    teacher = Wav2VecModel.from_pretrained(args.wav2vec_model_path, local_files_only=True).eval().to(device).float()
    for p in teacher.parameters():
        p.requires_grad_(False)
    feat_proc = Wav2Vec2FeatureExtractor.from_pretrained(args.wav2vec_model_path, local_files_only=True)

    manifest_path = output_dir / f"{args.split}_manifest.txt"
    existing_shards = set(read_manifest(manifest_path)) if manifest_path.is_file() else set()
    new_shards: list[str] = []

    t_w_win_seen: int | None = None
    n_utts = 0
    n_windows_written = 0
    n_windows_skipped = 0
    t_start = time.perf_counter()

    for utt_idx, (utt_id, waveform, sample_rate) in enumerate(
        iter_librispeech(args.librispeech_root, args.subset, args.download)
    ):
        if utt_idx % max(1, args.num_shards) != args.shard_index:
            continue
        if args.max_utterances and n_utts >= args.max_utterances:
            break
        n_utts += 1

        wav = waveform if waveform.dim() == 2 else waveform.unsqueeze(0)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        wav_16k_full = resample_to(wav, sample_rate, WAV2VEC_SR)
        wav_24k_full = resample_to(wav, sample_rate, MIMI_SR)

        n_windows = max(1, -(-wav_24k_full.shape[-1] // window_samples_24k))  # ceil div
        for window_idx in range(n_windows):
            shard_name = f"{utt_id}_w{window_idx:03d}.pt"
            shard_rel = f"shards/{args.split}/{shard_name}"
            shard_path = output_dir / shard_rel
            if shard_path.is_file() and not args.overwrite:
                if shard_rel not in existing_shards:
                    new_shards.append(shard_rel)
                    existing_shards.add(shard_rel)
                continue

            start_24k = window_idx * window_samples_24k
            win24 = wav_24k_full[..., start_24k:start_24k + window_samples_24k]
            win24, valid_frac_24 = pad_or_crop(win24, window_samples_24k)

            start_16k = window_idx * window_samples_16k
            win16 = wav_16k_full[..., start_16k:start_16k + window_samples_16k]
            win16, valid_frac_16 = pad_or_crop(win16, window_samples_16k)
            valid_fraction = min(valid_frac_24, valid_frac_16)

            if valid_fraction < args.min_valid_fraction:
                n_windows_skipped += 1
                continue

            raw_helium = extract_raw_helium(mimi, lm, win24.to(device))
            frontend, final = extract_teacher(teacher, feat_proc, win16, device)

            if raw_helium.shape[0] != t_h_win:
                raise RuntimeError(
                    f"{utt_id} window {window_idx}: expected T_h={t_h_win}, got {raw_helium.shape[0]}"
                )
            if t_w_win_seen is None:
                t_w_win_seen = int(frontend.shape[0])
            elif frontend.shape[0] != t_w_win_seen:
                raise RuntimeError(
                    f"{utt_id} window {window_idx}: T_w drifted ({frontend.shape[0]} vs {t_w_win_seen}); "
                    "Wav2Vec2 conv output length should be constant for a fixed input length."
                )

            cast = torch.float16 if args.fp16_cache else torch.float32
            payload = {
                "helium": raw_helium.to(cast).cpu(),
                "frontend": frontend.to(cast).cpu(),
                "final": final.to(cast).cpu(),
                "utt_id": utt_id,
                "window_idx": window_idx,
                "split": args.split,
                "valid_fraction": valid_fraction,
            }
            torch.save(payload, shard_path)
            new_shards.append(shard_rel)
            existing_shards.add(shard_rel)
            n_windows_written += 1

        if n_utts % max(1, args.log_every) == 0:
            elapsed = time.perf_counter() - t_start
            print(
                f"[prepare] utts={n_utts} windows_written={n_windows_written} "
                f"windows_skipped={n_windows_skipped} elapsed={elapsed:.1f}s",
                flush=True,
            )

    if new_shards:
        all_shards = sorted(set(read_manifest(manifest_path)) | set(new_shards)) if manifest_path.is_file() else sorted(new_shards)
        write_manifest(manifest_path, all_shards)

    meta_path = output_dir / CACHE_META_NAME
    meta = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update({
        "window_sec": actual_window_sec,
        "t_h_win": t_h_win,
        "t_w_win": t_w_win_seen,
        "helium_dim": HELIUM_DIM,
        "w2v_dim": 768,
        "helium_rate_hz": HELIUM_RATE_HZ,
        "wav2vec_model_path": args.wav2vec_model_path,
    })
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"\n[prepare] done. split={args.split} utts={n_utts} "
        f"windows_written={n_windows_written} windows_skipped={n_windows_skipped} "
        f"manifest={manifest_path} ({len(read_manifest(manifest_path)) if manifest_path.is_file() else 0} total shards)",
        flush=True,
    )


if __name__ == "__main__":
    main()
