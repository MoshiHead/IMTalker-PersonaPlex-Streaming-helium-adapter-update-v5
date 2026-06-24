from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


HELIUM_DIM = 4096
W2V_DIM = 768


class ConvolutionalPositionalEmbedding(nn.Module):
    """Convolutional (relative) positional embedding.

    Replaces attention-based position handling with a single *depthwise* 1D
    convolution followed by GELU. A convolution is intrinsically position aware
    (its weights are indexed by relative offset), so it injects local order
    information without any softmax/attention. Using a depthwise conv keeps the
    parameter cost at ``dim * kernel`` instead of the ``dim^2 * kernel`` of the
    original grouped positional conv.

    Supports a ``causal`` mode (left padding only) for true streaming inference.
    """

    def __init__(
        self,
        dim: int,
        kernel_size: int = 31,
        dropout: float = 0.0,
        causal: bool = False,
    ):
        super().__init__()
        self.causal = bool(causal)
        self.kernel_size = int(kernel_size)
        padding = (self.kernel_size - 1) if self.causal else self.kernel_size // 2
        self.conv = nn.Conv1d(dim, dim, self.kernel_size, padding=padding, groups=dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, T, C]
        t = x.size(1)
        y = self.conv(x.transpose(1, 2))
        y = y[..., :t]  # trim right context for causal / safety on even kernels
        y = self.act(y).transpose(1, 2)
        return self.dropout(y)


class DilatedConvNeXtGLUBlock(nn.Module):
    """A single residual temporal block fusing three modern ideas:

    1. **Dilated depthwise temporal conv (TCN)** -- a large effective receptive
       field grown exponentially across the stack, at a cost of only
       ``dim * kernel`` params per block (independent of dilation).
    2. **ConvNeXt-1D macro design** -- depthwise conv -> LayerNorm -> inverted
       pointwise MLP -> LayerScale -> residual. Stable and parameter efficient.
    3. **GLU / GeGLU gating** -- a learned multiplicative gate on the pointwise
       expansion lets the block suppress or amplify channels per timestep, which
       is well suited to prosody/emotion dynamics.

    Layout is channels-last ([B, T, C]); only the depthwise conv transposes.
    """

    def __init__(
        self,
        dim: int,
        kernel_size: int = 7,
        dilation: int = 1,
        ffn_mult: int = 2,
        dropout: float = 0.1,
        layer_scale_init: float = 1e-6,
        causal: bool = False,
    ):
        super().__init__()
        self.causal = bool(causal)
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        if self.causal:
            self.pad = (self.kernel_size - 1) * self.dilation
        else:
            # symmetric "same" padding (kernel is expected odd)
            self.pad = ((self.kernel_size - 1) // 2) * self.dilation

        # Depthwise dilated temporal convolution -> long-range, very cheap.
        self.dwconv = nn.Conv1d(
            dim, dim, self.kernel_size,
            padding=self.pad, dilation=self.dilation, groups=dim,
        )
        self.norm = nn.LayerNorm(dim)

        # Inverted bottleneck with a GeGLU gate (pointwise / 1x1 channel mixing).
        hidden = dim * int(ffn_mult)
        self.pw1 = nn.Linear(dim, hidden * 2)   # produces (value, gate)
        self.act = nn.GELU()
        self.pw2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

        # LayerScale: per-channel learnable residual weight for deep stability.
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, T, C]
        t = x.size(1)
        residual = x

        y = self.dwconv(x.transpose(1, 2))
        y = y[..., :t]                 # causal trim / length safety
        y = y.transpose(1, 2)          # [B, T, C]

        y = self.norm(y)
        value, gate = self.pw1(y).chunk(2, dim=-1)
        y = value * self.act(gate)     # GeGLU gating
        y = self.pw2(y)
        y = self.drop(y)
        return residual + self.gamma * y


class HeliumToWav2VecFrontendAdapter(nn.Module):
    """Map Moshi-side Helium hidden states to Wav2Vec2 projected frontend features.

    The output contract is the Wav2Vec2 internal feature_projection output:
    ``[B, T_w2v, 768]``, before Wav2Vec2 positional convolution and Transformer.

    Internal architecture (Transformer-free):
        input_norm -> input_proj -> conv positional embedding
            -> N x DilatedConvNeXtGLUBlock (exponentially dilated, gated)
            -> final_norm

    The external contract is unchanged from the original module: same class name,
    same ``[B, T, 4096] -> [B, target_len, 768]`` mapping, same ``forward``
    signature, and the same ``F.interpolate`` temporal-resampling step.
    """

    def __init__(
        self,
        helium_dim: int = HELIUM_DIM,
        w2v_dim: int = W2V_DIM,
        num_blocks: int = 6,
        conv_kernel: int = 7,
        ffn_mult: int = 2,
        dropout: float = 0.1,
        pos_kernel: int = 31,
        dilation_schedule: list[int] | None = None,
        causal: bool = False,
        layer_scale_init: float = 1e-6,
    ):
        super().__init__()
        if conv_kernel % 2 == 0:
            raise ValueError(f"conv_kernel must be odd, got {conv_kernel}")
        if pos_kernel % 2 == 0 and not causal:
            raise ValueError(f"pos_kernel must be odd for non-causal, got {pos_kernel}")

        self.helium_dim = int(helium_dim)
        self.w2v_dim = int(w2v_dim)
        self.num_blocks = int(num_blocks)
        self.causal = bool(causal)

        # Default: exponentially increasing dilation 1, 2, 4, ... for long range.
        if dilation_schedule is None:
            dilation_schedule = [2 ** i for i in range(self.num_blocks)]
        if len(dilation_schedule) != self.num_blocks:
            raise ValueError(
                f"dilation_schedule length {len(dilation_schedule)} "
                f"!= num_blocks {self.num_blocks}"
            )
        self.dilation_schedule = list(dilation_schedule)

        # --- Stem: normalize Helium, project 4096 -> 768 -------------------
        self.input_norm = nn.LayerNorm(helium_dim)
        self.input_proj = nn.Linear(helium_dim, w2v_dim)
        self.input_dropout = nn.Dropout(dropout)

        # --- Convolutional positional embedding (replaces attention pos) ----
        self.pos_embed = ConvolutionalPositionalEmbedding(
            w2v_dim, kernel_size=pos_kernel, dropout=dropout, causal=causal
        )

        # --- Temporal trunk: dilated gated conv blocks ----------------------
        self.blocks = nn.ModuleList(
            DilatedConvNeXtGLUBlock(
                dim=w2v_dim,
                kernel_size=conv_kernel,
                dilation=d,
                ffn_mult=ffn_mult,
                dropout=dropout,
                layer_scale_init=layer_scale_init,
                causal=causal,
            )
            for d in self.dilation_schedule
        )
        self.final_norm = nn.LayerNorm(w2v_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv1d):
                # Depthwise convs: small fan-in, modest init keeps early signal calm.
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        # NOTE: LayerScale gammas are Parameters (not modules) and stay at their
        # small init so residual branches start near-identity for stable training.

    @property
    def receptive_field(self) -> int:
        """Theoretical receptive field (in output frames) of the conv trunk."""
        rf = self.pos_embed.kernel_size  # positional conv contribution
        for d in self.dilation_schedule:
            rf += (self.blocks[0].kernel_size - 1) * d
        return rf

    def config_dict(self) -> dict:
        """Constructor kwargs needed to rebuild this exact architecture.

        Training/inference checkpoints should save this alongside the
        state_dict so the model can be reconstructed without the caller
        having to know (or guess) the current constructor signature -- the
        signature has already changed once (``num_layers`` -> ``num_blocks``)
        and silently broke every checkpoint loader that hardcoded it.
        """
        return {
            "helium_dim": self.helium_dim,
            "w2v_dim": self.w2v_dim,
            "num_blocks": self.num_blocks,
            "conv_kernel": self.blocks[0].kernel_size if self.num_blocks else 7,
            "ffn_mult": int(self.blocks[0].pw1.out_features // (2 * self.w2v_dim)) if self.num_blocks else 2,
            "dropout": float(self.input_dropout.p),
            "pos_kernel": self.pos_embed.kernel_size,
            "dilation_schedule": list(self.dilation_schedule),
            "causal": self.causal,
        }

    @classmethod
    def from_config(cls, config: dict) -> "HeliumToWav2VecFrontendAdapter":
        return cls(**config)

    def forward(
        self,
        helium: torch.Tensor,
        target_len: int,
        src_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if helium.ndim != 3:
            raise ValueError(f"Expected helium [B, T, C], got {tuple(helium.shape)}")
        if helium.shape[-1] != self.helium_dim:
            raise ValueError(f"Expected helium dim {self.helium_dim}, got {helium.shape[-1]}")
        target_len = int(target_len)
        if target_len <= 0:
            raise ValueError(f"target_len must be positive, got {target_len}")

        # Student branch: Helium 12.5 Hz -> Wav2Vec2 frontend target length.
        x = F.interpolate(
            helium.transpose(1, 2).float(),
            size=target_len,
            mode="linear",
            align_corners=False,
        ).transpose(1, 2)

        # Stem + convolutional positional embedding.
        x = self.input_dropout(self.input_proj(self.input_norm(x)))
        x = x + self.pos_embed(x)

        # Padding mask handling: convolutions have no key_padding_mask, so we
        # zero padded frames (True == padded, PyTorch convention) before and
        # between blocks to stop padded content from leaking through the kernels.
        valid = None
        if src_key_padding_mask is not None:
            valid = (~src_key_padding_mask).to(x.dtype).unsqueeze(-1)  # [B, T, 1]
            x = x * valid

        for blk in self.blocks:
            x = blk(x)
            if valid is not None:
                x = x * valid

        return self.final_norm(x)