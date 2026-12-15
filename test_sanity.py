"""Testes de sanidade da implementação (shapes, paridade com Raschka, máscara causal, Weight Tying, RMSNorm e decodificação).

Uso:
    python test_sanity.py
"""

import math
import torch
from src.model import GPTModel, LayerNorm, RMSNorm, contar_parametros
from src.decoding import generate


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg_base = {
        "vocab_size": 16000,
        "context_length": 256,
        "emb_dim": 256,
        "n_heads": 4,
        "n_layers": 4,
        "drop_rate": 0.0,
        "qkv_bias": False,
        "norm_type": "layernorm",
        "weight_tying": False,
    }

    x = torch.randint(0, 16000, (2, 16), device=device)

    # 1. Shapes de saída e contagem de parâmetros
    torch.manual_seed(123)
    m_vanilla = GPTModel(cfg_base).to(device).eval()
    logits = m_vanilla(x)
    assert logits.shape == (2, 16, 16000), f"Shape inesperado: {logits.shape}"
    p_v = contar_parametros(m_vanilla)
    assert p_v["parametros_totais"] == 11_414_016
    print(f"[OK] Vanilla shape={tuple(logits.shape)} | params={p_v['parametros_totais']:,}")

    # 2. Máscara causal: alterar tokens futuros (t >= 8) não pode mudar logits passados (t < 8)
    x_futuro = x.clone()
    x_futuro[:, 8:] = (x_futuro[:, 8:] + 7) % 16000
    with torch.no_grad():
        y1 = m_vanilla(x)
        y2 = m_vanilla(x_futuro)
    assert torch.equal(y1[:, :8, :], y2[:, :8, :]), "Vazamento causal detectado!"
    assert not torch.equal(y1[:, 8:, :], y2[:, 8:, :]), "Tokens futuros não tiveram efeito!"
    print("[OK] Máscara causal triangular verificada (zero vazamento de tokens futuros).")

    # 3. Weight Tying: mesmo objeto de peso + redução exata de vocab_size * emb_dim parâmetros
    torch.manual_seed(123)
    m_wt = GPTModel({**cfg_base, "weight_tying": True}).to(device).eval()
    p_wt = contar_parametros(m_wt)
    assert m_wt.tok_emb.weight is m_wt.out_head.weight
    assert p_wt["parametros_totais"] == 11_414_016 - (16000 * 256)
    with torch.no_grad():
        y_tgt = torch.randint(0, 16000, (2, 16), device=device)
        loss_wt = torch.nn.functional.cross_entropy(m_wt(x).flatten(0, 1), y_tgt.flatten()).item()
    assert abs(loss_wt - math.log(16000)) < 1.0, f"Loss inicial anômala: {loss_wt}"
    print(f"[OK] Weight Tying params={p_wt['parametros_totais']:,} | loss inicial={loss_wt:.2f}")

    # 4. RMSNorm: remove shift (bias) das 9 normalizações (2 por bloco * 4 blocos + final_norm)
    torch.manual_seed(123)
    m_rms = GPTModel({**cfg_base, "norm_type": "rmsnorm"}).to(device).eval()
    p_rms = contar_parametros(m_rms)
    assert isinstance(m_rms.final_norm, RMSNorm)
    assert p_rms["parametros_totais"] == 11_414_016 - (9 * 256)
    print(f"[OK] RMSNorm params={p_rms['parametros_totais']:,} (-{9*256:,} parâmetros de shift)")

    # 5. Decodificação (greedy, top-k, top-p)
    out_g = generate(m_vanilla, x[:1, :8], max_new_tokens=6, context_size=256, temperature=0.0)
    out_k = generate(m_vanilla, x[:1, :8], max_new_tokens=6, context_size=256, temperature=0.8, top_k=20)
    out_p = generate(m_vanilla, x[:1, :8], max_new_tokens=6, context_size=256, temperature=0.8, top_p=0.9)
    assert out_g.shape == (1, 14) and out_k.shape == (1, 14) and out_p.shape == (1, 14)
    print("[OK] Decodificação (greedy, temperatura + top-k, temperatura + top-p) validada.")
    print("\nTodos os testes de sanidade passaram!")


if __name__ == "__main__":
    main()
