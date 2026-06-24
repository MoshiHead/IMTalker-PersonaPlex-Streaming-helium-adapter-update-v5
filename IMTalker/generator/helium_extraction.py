"""Standalone, training-time Helium (Moshi/PersonaPlex) hidden-state extraction.

This intentionally duplicates the small batched, non-streaming extraction path
already used in production for file-mode lookahead
(``HeliumExtractor._extract_raw`` in
``liveTryHeliumFrontendDequeStaticPoseFP32FM_ws_binary.py``) instead of
importing it. That module pulls in cv2/fastapi/torchvision/the IMTalker
renderer -- none of which a GPU dataset-prep job needs -- so we keep this
module's import footprint to just ``torch`` + the ``moshi`` package.

Contract (must match the live engine exactly, or the adapter trained here
will not transfer to ``StudioNativeLiveAdapter``):
    24kHz mono PCM -> Mimi.encode -> first ``MAIN_CODEBOOKS`` codebooks
    -> sum of codebook embeddings + padding text embedding
    -> Moshi/PersonaPlex LM transformer (batch / non-streaming)
    -> output of ``transformer.layers[-2]``  ==  "raw Helium", [T, 4096] @ 12.5Hz
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

MAIN_CODEBOOKS = 8
HELIUM_DIM = 4096
HELIUM_RATE_HZ = 12.5
MIMI_SR = 24_000
MIMI_FRAME_SIZE = 1_920  # 80ms @ 24kHz


def ensure_moshi_importable(moshi_root: str | Path) -> None:
    root = Path(moshi_root)
    pkg = root / "moshi"
    if pkg.exists() and str(pkg) not in sys.path:
        sys.path.insert(0, str(pkg))


def load_moshi_mimi_and_lm(
    *,
    moshi_root: str,
    mimi_hf_repo: str,
    device: torch.device,
    moshi_weight: str = "",
    mimi_weight: str = "",
    tokenizer: str = "",
    quantize_4bit: bool = False,
    num_codebooks: int = 8,
    context: int | None = None,
):
    """Load just the Mimi codec + Moshi/PersonaPlex LM (no LMGen, no streaming state).

    Mirrors the loading branch in ``liveTry.MoshiOnlyEngine.__init__`` -- kept
    separate so dataset preparation does not need FastAPI/cv2/the renderer.
    """
    ensure_moshi_importable(moshi_root)
    from moshi.models import loaders

    t0 = time.perf_counter()
    if hasattr(loaders, "CheckpointInfo"):
        ckpt_info = loaders.CheckpointInfo.from_hf_repo(mimi_hf_repo)
        mimi = ckpt_info.get_mimi(device=device)
        lm = ckpt_info.get_moshi(device=device, dtype=torch.bfloat16)
    else:
        from huggingface_hub import hf_hub_download

        repo = mimi_hf_repo or getattr(loaders, "DEFAULT_REPO", "nvidia/personaplex-7b-v1")
        if not mimi_weight:
            mimi_weight = hf_hub_download(repo, loaders.MIMI_NAME)
        if not moshi_weight:
            moshi_weight = hf_hub_download(repo, loaders.MOSHI_NAME)
        mimi = loaders.get_mimi(mimi_weight, device)
        lm = loaders.get_moshi_lm(
            moshi_weight,
            device=device,
            dtype=torch.bfloat16,
            quantize_4bit=bool(quantize_4bit),
            num_codebooks=int(num_codebooks),
            context=context,
        )
    mimi.eval()
    lm.eval()
    for p in mimi.parameters():
        p.requires_grad_(False)
    for p in lm.parameters():
        p.requires_grad_(False)
    print(f"[helium_extraction] Moshi mimi+lm loaded in {time.perf_counter() - t0:.1f}s", flush=True)
    return mimi, lm


@torch.no_grad()
def extract_raw_helium(mimi, lm, wav_24k: torch.Tensor) -> torch.Tensor:
    """Batched/non-streaming raw Helium extraction.

    Args:
        mimi: loaded Mimi codec (eval mode).
        lm: loaded Moshi/PersonaPlex LM (eval mode).
        wav_24k: ``[1, 1, T]`` or ``[1, T]`` or ``[T]`` float32 PCM in [-1, 1]
            at 24kHz, already on the model's device.

    Returns:
        ``[T_helium, 4096]`` float32 tensor at 12.5Hz.
    """
    wav = wav_24k
    while wav.dim() < 3:
        wav = wav.unsqueeze(0)
    if getattr(mimi, "_streaming_state", None) is not None:
        raise RuntimeError("mimi must stay in batch mode (non-streaming) for offline extraction")

    codes = mimi.encode(wav)
    codes = codes[:, :MAIN_CODEBOOKS, :].detach()
    batch_size, n_q, total_steps = codes.shape

    dtype = next(lm.parameters()).dtype
    device = next(lm.parameters()).device
    input_emb = torch.zeros(batch_size, total_steps, lm.dim, device=device, dtype=dtype)
    for q in range(n_q):
        input_emb = input_emb + lm.emb[q](codes[:, q].long())

    padding_ids = torch.full(
        (batch_size, total_steps), lm.existing_text_padding_id, dtype=torch.long, device=device,
    )
    input_emb = input_emb + lm.text_emb(padding_ids)

    if getattr(lm.transformer, "_streaming_state", None) is not None:
        raise RuntimeError("lm.transformer must stay in batch mode (non-streaming)")

    captured: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        captured.append(out.detach())

    handle = lm.transformer.layers[-2].register_forward_hook(_hook)
    try:
        lm.transformer(input_emb)
    finally:
        handle.remove()

    if len(captured) != 1:
        raise RuntimeError(f"Helium hook captured {len(captured)} tensors; expected 1")
    return captured[0].squeeze(0).float().contiguous()  # [T_raw, 4096]
