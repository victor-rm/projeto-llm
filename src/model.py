"""Arquitetura GPT-2 explícita fiel a Sebastian Raschka (Caps. 3-5) com suporte a Weight Tying e RMSNorm."""

import math
import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """Layer Normalization (Ba et al., 2016), como no Cap. 4 do livro."""

    def __init__(self, emb_dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        # Cálculo em float32 evita perda de precisão / NaN sob autocast fp16
        x_f = x.float()
        mean = x_f.mean(dim=-1, keepdim=True)
        var = x_f.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x_f - mean) / torch.sqrt(var + self.eps)
        return (self.scale * norm_x + self.shift).to(x.dtype)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

    Remove a etapa de centralização pela média (e o parâmetro de bias/shift),
    normalizando apenas pela raiz do segundo momento (RMS).
    """

    def __init__(self, emb_dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x):
        x_f = x.float()
        rms = torch.sqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (self.scale * (x_f / rms)).to(x.dtype)


class GELU(nn.Module):
    """Aproximação tanh da ativação GELU usada no GPT-2 (Hendrycks & Gimpel, 2016)."""

    def forward(self, x):
        return 0.5 * x * (
            1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3)))
        )


class FeedForward(nn.Module):
    """Rede feed-forward posição-a-posição com expansão 4x (Cap. 4)."""

    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class MultiHeadAttention(nn.Module):
    """Atenção multi-cabeça causal com máscara triangular superior (Cap. 3)."""

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out precisa ser divisível por num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, _ = x.shape

        # Projeções lineares: (b, T, d_out)
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # Separa em cabeças: (b, T, num_heads, head_dim) -> (b, num_heads, T, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        # Produto escalar escalonado: (b, num_heads, T, T)
        attn_scores = queries @ keys.transpose(2, 3)

        # Máscara causal triangular superior impede acesso a tokens futuros
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores = attn_scores.masked_fill(mask_bool, float("-inf"))

        attn_weights = torch.softmax(
            (attn_scores / (self.head_dim ** 0.5)).float(), dim=-1
        ).to(values.dtype)
        attn_weights = self.dropout(attn_weights)

        # Combina cabeças: (b, num_heads, T, head_dim) -> (b, T, d_out)
        context_vec = (attn_weights @ values).transpose(1, 2).contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context_vec)


def _criar_norm(cfg):
    norm_type = cfg.get("norm_type", "layernorm").lower()
    if norm_type == "rmsnorm":
        return RMSNorm(cfg["emb_dim"])
    if norm_type == "layernorm":
        return LayerNorm(cfg["emb_dim"])
    raise ValueError(f"norm_type desconhecido: {norm_type}")


class TransformerBlock(nn.Module):
    """Bloco Transformer Pre-Norm com conexões residuais (Cap. 4)."""

    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.ff = FeedForward(cfg)
        self.norm1 = _criar_norm(cfg)
        self.norm2 = _criar_norm(cfg)
        self.drop_resid = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_resid(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_resid(x)
        x = x + shortcut
        return x


class GPTModel(nn.Module):
    """Modelo decoder-only estilo GPT-2 (Cap. 4) com suporte opcional a Weight Tying e RMSNorm."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        self.final_norm = _criar_norm(cfg)
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

        # Inicialização padrão do GPT-2 (Radford et al., 2019): N(0, 0.02) para Linear e Embedding.
        # Aplicada uniformemente ao vanilla e a todas as variantes; garante escala consistente entre
        # tok_emb, pos_emb e out_head (evitando explosão de logits ou abafamento de tok_emb no Weight Tying).
        self.apply(self._init_weights)

        # Modificação opcional: Weight Tying (Press & Wolf, 2017; Inan et al., 2017)
        # Compartilha a mesma matriz de pesos entre o embedding de entrada e a cabeça de saída.
        if cfg.get("weight_tying", False):
            self.out_head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, in_idx):
        _, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds  # (B, T, emb_dim)
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)    # (B, T, vocab_size)
        return logits


def contar_parametros(model):
    """Retorna contagem de parâmetros únicos (model.parameters() já deduplica pesos compartilhados)."""
    total_unicos = sum(p.numel() for p in model.parameters())
    treinaveis = sum(p.numel() for p in model.parameters() if p.requires_grad)
    peso_compartilhado = model.tok_emb.weight is model.out_head.weight
    return {
        "parametros_totais": total_unicos,
        "parametros_treinaveis": treinaveis,
        "parametros_ativos_por_token": total_unicos,  # modelo denso: todos ativos
        "weight_tying_ativo": peso_compartilhado,
    }
