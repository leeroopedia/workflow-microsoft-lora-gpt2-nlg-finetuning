#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
#  ------------------------------------------------------------------------------------------
"""GPT-2 model with LoRA integration in attention layers.

This module implements a GPT-2 language model where the multi-head attention
QKV projection uses loralib.MergedLinear to apply LoRA adapters only to the
query (Q) and value (V) sub-projections, while keeping the key (K) projection
frozen. This follows the approach described in the LoRA paper.
"""
import copy
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter

import loralib as lora


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Gaussian Error Linear Unit activation."""
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))


class LayerNorm(nn.Module):
    """Layer normalization in TF style (epsilon inside the square root)."""

    def __init__(self, hidden_size: int, eps: float = 1e-12):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias


class Conv1D(nn.Module):
    """1D convolution as used in GPT-2 (stores weights as [fan_in, fan_out])."""

    def __init__(self, nf: int, nx: int):
        super().__init__()
        self.nf = nf
        w = torch.empty(nx, nf)
        nn.init.normal_(w, std=0.02)
        self.weight = Parameter(w)
        self.bias = Parameter(torch.zeros(nf))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size_out = x.size()[:-1] + (self.nf,)
        x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        x = x.view(*size_out)
        return x


class Attention(nn.Module):
    """Multi-head self-attention with LoRA on Q and V projections.

    Uses loralib.MergedLinear for the combined c_attn projection,
    applying LoRA to Q and V while keeping K frozen via
    enable_lora=[True, False, True].

    Args:
        nx: Embedding dimension.
        n_ctx: Context length.
        config: GPT2Config instance.
        scale: Whether to scale attention weights.
    """

    def __init__(self, nx: int, n_ctx: int, config: "GPT2Config", scale: bool = False):
        super().__init__()
        n_state = nx
        assert n_state % config.n_head == 0

        self.register_buffer(
            "bias", torch.tril(torch.ones(n_ctx, n_ctx)).view(1, 1, n_ctx, n_ctx)
        )
        self.n_head = config.n_head
        self.split_size = n_state
        self.scale = scale

        self.c_attn = lora.MergedLinear(
            nx,
            n_state * 3,
            r=config.lora_attn_dim,
            lora_alpha=config.lora_attn_alpha,
            lora_dropout=config.lora_dropout,
            enable_lora=[True, False, True],
            fan_in_fan_out=True,
            merge_weights=False,
        )
        self.c_proj = Conv1D(n_state, nx)
        self.config = config

    def _attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        len_kv: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        w = torch.matmul(q, k)
        if self.scale:
            w = w / math.sqrt(v.size(-1))
        nd, ns = w.size(-2), w.size(-1)
        b = self.bias[:, :, ns - nd : ns, :ns]
        w = w * b - 1e10 * (1 - b)

        if len_kv is not None:
            _len = torch.arange(k.size(-1), device=k.device)
            _input_msk = _len[None, :] >= (len_kv)[:, None]
            w = w.masked_fill(_input_msk.unsqueeze(1).unsqueeze(2), -1.0e10)

        w = nn.Softmax(dim=-1)(w)
        return torch.matmul(w, v)

    def merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1, 3).contiguous()
        new_x_shape = x.size()[:-2] + (x.size(-2) * x.size(-1),)
        return x.view(*new_x_shape)

    def split_heads(self, x: torch.Tensor, k: bool = False) -> torch.Tensor:
        new_x_shape = x.size()[:-1] + (self.n_head, x.size(-1) // self.n_head)
        x = x.view(*new_x_shape)
        if k:
            return x.permute(0, 2, 3, 1).contiguous()
        else:
            return x.permute(0, 2, 1, 3).contiguous()

    def forward(
        self,
        x: torch.Tensor,
        history: Optional[torch.Tensor] = None,
        layer_past: Optional[torch.Tensor] = None,
        len_past: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden_states = x
        x = self.c_attn(x)
        query, key, value = x.split(self.split_size, dim=2)

        query = self.split_heads(query)
        key = self.split_heads(key, k=True)
        value = self.split_heads(value)

        len_kv = None

        if layer_past is not None:
            if len_past is None:
                past_key, past_value = (
                    layer_past[0].transpose(-2, -1),
                    layer_past[1],
                )
                key = torch.cat((past_key, key), dim=-1)
                value = torch.cat((past_value, value), dim=-2)
            else:
                key_seq = key.shape[-1]
                assert key_seq == 1

                _batch = torch.arange(0, key.shape[0], dtype=torch.long, device=key.device)
                past_key, past_value = layer_past[0], layer_past[1]
                past_key[_batch, :, len_past, :] = key.squeeze(-1)
                past_value[_batch, :, len_past, :] = value.squeeze(-2)

                key = past_key.transpose(-2, -1)
                value = past_value
                len_kv = len_past + 1

        present = torch.stack((key.transpose(-2, -1), value))
        a = self._attn(query, key, value, len_kv=len_kv)
        a = self.merge_heads(a)
        a = self.c_proj(a)
        return a, present


class MLP(nn.Module):
    """Feed-forward network in GPT-2 transformer block."""

    def __init__(self, n_state: int, config: "GPT2Config"):
        super().__init__()
        nx = config.n_embd
        self.c_fc = Conv1D(n_state, nx)
        self.c_proj = Conv1D(nx, n_state)
        self.act = gelu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.c_fc(x))
        h2 = self.c_proj(h)
        return h2


class Block(nn.Module):
    """Single GPT-2 transformer block."""

    def __init__(self, n_ctx: int, config: "GPT2Config", scale: bool = False):
        super().__init__()
        nx = config.n_embd
        self.ln_1 = LayerNorm(nx, eps=config.layer_norm_epsilon)
        self.attn = Attention(nx, n_ctx, config, scale)
        self.ln_2 = LayerNorm(nx, eps=config.layer_norm_epsilon)
        self.mlp = MLP(4 * nx, config)

    def forward(
        self,
        x: torch.Tensor,
        layer_past: Optional[torch.Tensor] = None,
        len_past: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        a, present = self.attn(self.ln_1(x), layer_past=layer_past, len_past=len_past)
        x = x + a
        m = self.mlp(self.ln_2(x))
        x = x + m
        return x, present


class GPT2Model(nn.Module):
    """GPT-2 transformer model (without LM head)."""

    def __init__(self, config: "GPT2Config"):
        super().__init__()
        self.n_layer = config.n_layer
        self.n_embd = config.n_embd
        self.n_vocab = config.vocab_size

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.n_positions, config.n_embd)
        block = Block(config.n_ctx, config, scale=True)
        self.h = nn.ModuleList([copy.deepcopy(block) for _ in range(config.n_layer)])
        self.ln_f = LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.config = config

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        past: Optional[List[torch.Tensor]] = None,
        len_past: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        if past is None:
            past_length = 0
            past = [None] * len(self.h)
        elif len_past is None:
            past_length = past[0][0].size(-2)

        if position_ids is None and len_past is None:
            position_ids = torch.arange(
                past_length,
                input_ids.size(-1) + past_length,
                dtype=torch.long,
                device=input_ids.device,
            )
            position_ids = position_ids.unsqueeze(0).expand_as(input_ids)
        elif len_past is not None:
            position_ids = (len_past).unsqueeze(1)

        input_shape = input_ids.size()
        input_ids = input_ids.view(-1, input_ids.size(-1))
        position_ids = position_ids.view(-1, position_ids.size(-1))

        inputs_embeds = self.wte(input_ids)
        position_embeds = self.wpe(position_ids)

        if token_type_ids is not None:
            token_type_ids = token_type_ids.view(-1, token_type_ids.size(-1))
            token_type_embeds = self.wte(token_type_ids)
        else:
            token_type_embeds = 0

        hidden_states = inputs_embeds + position_embeds + token_type_embeds
        presents = []
        for block, layer_past in zip(self.h, past):
            hidden_states, present = block(
                hidden_states, layer_past=layer_past, len_past=len_past
            )
            presents.append(present)
        hidden_states = self.ln_f(hidden_states)
        output_shape = input_shape + (hidden_states.size(-1),)
        return hidden_states.view(*output_shape), presents


class GPT2LMHead(nn.Module):
    """Language model head for GPT-2 (tied with embedding weights)."""

    def __init__(self, model_embeddings_weights: nn.Parameter, config: "GPT2Config"):
        super().__init__()
        self.n_embd = config.n_embd
        self.set_embeddings_weights(model_embeddings_weights)

    def set_embeddings_weights(self, model_embeddings_weights: nn.Parameter) -> None:
        embed_shape = model_embeddings_weights.shape
        self.decoder = nn.Linear(embed_shape[1], embed_shape[0], bias=False)
        self.decoder.weight = model_embeddings_weights

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return self.decoder(hidden_state)


class GPT2Config:
    """Configuration for GPT-2 model with LoRA parameters.

    Presets:
        - gpt2.sm: n_embd=768, n_layer=12, n_head=12  (GPT-2 Small, 117M)
        - gpt2.md: n_embd=1024, n_layer=24, n_head=16 (GPT-2 Medium, 345M)
        - gpt2.lg: n_embd=1280, n_layer=36, n_head=20 (GPT-2 Large, 774M)

    Args:
        vocab_size_or_config_json_file: Vocabulary size. Defaults to 50257.
        n_positions: Maximum sequence length. Defaults to 1024.
        n_ctx: Context window size. Defaults to 1024.
        n_embd: Embedding dimension.
        n_layer: Number of transformer layers.
        n_head: Number of attention heads.
        layer_norm_epsilon: Layer norm epsilon. Defaults to 1e-5.
        initializer_range: Weight initialization range. Defaults to 0.02.
        lora_attn_dim: LoRA rank (0 disables LoRA). Defaults to 0.
        lora_attn_alpha: LoRA scaling factor. Defaults to 128.
        lora_dropout: LoRA dropout rate. Defaults to 0.0.
    """

    def __init__(
        self,
        vocab_size_or_config_json_file: int = 50257,
        n_positions: int = 1024,
        n_ctx: int = 1024,
        n_embd: int = 768,
        n_layer: int = 12,
        n_head: int = 12,
        layer_norm_epsilon: float = 1e-5,
        initializer_range: float = 0.02,
        lora_attn_dim: int = 0,
        lora_attn_alpha: int = 128,
        lora_dropout: float = 0.0,
        lora_r_dropout: float = 0.0,
        fix_dropout: float = 0.0,
    ):
        self.vocab_size = vocab_size_or_config_json_file
        self.n_ctx = n_ctx
        self.n_positions = n_positions
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.n_head = n_head
        self.layer_norm_epsilon = layer_norm_epsilon
        self.initializer_range = initializer_range
        self.lora_attn_dim = lora_attn_dim
        self.lora_attn_alpha = lora_attn_alpha
        self.lora_dropout = lora_dropout
        self.lora_r_dropout = lora_r_dropout
        self.fix_dropout = fix_dropout


class GPT2LMModel(nn.Module):
    """GPT-2 Language Model with LoRA support.

    Combines the GPT-2 transformer with a language model head. Supports
    label smoothing and optional accuracy reporting during training.

    Args:
        config: GPT2Config instance.
    """

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.transformer = GPT2Model(config)
        self.lm_head = GPT2LMHead(self.transformer.wte.weight, config)
        self.apply(self._init_weights)

    def set_tied(self) -> None:
        """Ensure the LM head shares weights with the embedding layer."""
        self.lm_head.set_embeddings_weights(self.transformer.wte.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        lm_labels: Optional[torch.Tensor] = None,
        lm_mask: Optional[torch.Tensor] = None,
        past: Optional[List[torch.Tensor]] = None,
        len_past: Optional[torch.Tensor] = None,
        label_smooth: float = 0.0,
        is_report_accuracy: bool = False,
    ):
        _batch, _len = input_ids.shape
        hidden_states, presents = self.transformer(
            input_ids, past=past, len_past=len_past
        )

        lm_logits = self.lm_head(hidden_states)

        if lm_labels is not None:
            if is_report_accuracy:
                _pred_token = torch.argmax(lm_logits, dim=-1)
                _hit = (_pred_token == lm_labels) * lm_mask

                _t1_acc = torch.zeros(_batch, dtype=torch.float, device=input_ids.device)
                _all_acc = torch.zeros(_batch, dtype=torch.float, device=input_ids.device)

                for _b in range(_batch):
                    for _i in range(_len):
                        if lm_mask[_b, _i] >= 1.0:
                            if _hit[_b, _i] > 0:
                                _t1_acc[_b] = 1.0
                            break

                    _is_succ = True
                    for _i in range(_len):
                        if lm_mask[_b, _i] >= 1.0:
                            if _hit[_b, _i] <= 0:
                                _is_succ = False
                                break

                    if _is_succ:
                        _all_acc[_b] = 1.0

            if label_smooth > 0.0001:
                logprobs = F.log_softmax(
                    lm_logits.view(-1, lm_logits.size(-1)), dim=-1
                )
                nll_loss = -logprobs.gather(
                    dim=-1, index=lm_labels.view(-1).unsqueeze(1)
                )
                nll_loss = nll_loss.squeeze(1)
                smooth_loss = -logprobs.mean(dim=-1)
                loss = (1.0 - label_smooth) * nll_loss + label_smooth * smooth_loss
                loss = loss.view(_batch, _len)
            else:
                loss_fct = nn.CrossEntropyLoss(ignore_index=-1, reduce=False)
                loss = loss_fct(
                    lm_logits.view(-1, lm_logits.size(-1)), lm_labels.view(-1)
                ).view(_batch, _len)

            if lm_mask is None:
                lm_mask = torch.ones(loss.shape, dtype=loss.dtype, device=loss.device)
            loss = loss * lm_mask
            loss = loss.sum() / (lm_mask.sum() + 0.0001)

            if is_report_accuracy:
                return lm_logits, loss, _t1_acc, _all_acc
            else:
                return lm_logits, loss

        return lm_logits, presents

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def load_weight(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """Load pretrained weights with key remapping for compatibility.

        Handles various checkpoint formats including those with .g/.b/.w
        suffixes and module.transformer. prefixes.

        Args:
            state_dict: State dictionary from a checkpoint.
        """
        if "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]

        state_dict_tmp = copy.deepcopy(state_dict)
        old_keys = []
        new_keys = []
        for key in state_dict_tmp:
            new_key = None
            if key.endswith(".g"):
                new_key = key[:-2] + ".weight"
            elif key.endswith(".b"):
                new_key = key[:-2] + ".bias"
            elif key.endswith(".w"):
                new_key = key[:-2] + ".weight"

            if key.startswith("module.transformer."):
                new_key = key[len("module.transformer."):]

            if new_key:
                old_keys.append(key)
                new_keys.append(new_key)

        for old_key, new_key in zip(old_keys, new_keys):
            state_dict[new_key] = state_dict.pop(old_key)

        for n, p in self.transformer.named_parameters():
            if n not in state_dict:
                state_dict[n] = p

        self.transformer.load_state_dict(state_dict, strict=False)
        self.set_tied()
