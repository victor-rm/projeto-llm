"""Obrigatória 3: Decodificação autorregressiva com greedy, temperatura, top-k e top-p (nucleus)."""

import torch

PROMPTS_FIXOS = [
    "Nos últimos anos,",
    "Este trabalho tem como objetivo",
    "No contexto brasileiro,",
]


@torch.no_grad()
def generate(
    model,
    idx,
    max_new_tokens,
    context_size,
    temperature=0.0,
    top_k=None,
    top_p=None,
    eos_id=None,
):
    """Gera tokens autorregressivamente suportando greedy, temperatura, top-k e top-p (nucleus)."""
    model_was_training = model.training
    model.eval()

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        logits = model(idx_cond)[:, -1, :]  # (B, vocab_size)

        if temperature <= 0.0:
            # Decodificação determinística (greedy)
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature

            # Filtro top-k: mantém apenas os k maiores logits
            if top_k is not None and top_k > 0:
                k = min(top_k, logits.size(-1))
                top_vals, _ = torch.topk(logits, k, dim=-1)
                min_top_val = top_vals[:, -1].unsqueeze(-1)
                logits = torch.where(logits < min_top_val, float("-inf"), logits)

            # Filtro top-p (nucleus sampling, Holtzman et al., 2020):
            # mantém o menor conjunto de tokens cuja probabilidade acumulada atinge top_p
            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                sorted_probs = torch.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

                # Desloca em 1 posição para garantir que o token que cruza o limiar top_p seja mantido
                sorted_mask = (cumulative_probs - sorted_probs) > top_p
                sorted_mask[:, 0] = False  # sempre mantém ao menos o token mais provável

                # Mapeia a máscara de volta para a ordem original do vocabulário
                mask_original = torch.zeros_like(sorted_mask, dtype=torch.bool)
                mask_original.scatter_(dim=-1, index=sorted_indices, src=sorted_mask)
                logits = logits.masked_fill(mask_original, float("-inf"))

            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)

        if eos_id is not None and idx.size(0) == 1 and idx_next.item() == eos_id:
            break

        idx = torch.cat((idx, idx_next), dim=1)

    if model_was_training:
        model.train()
    return idx


def gerar_texto(
    model,
    tokenizer,
    prompt,
    device,
    max_new_tokens=60,
    temperature=0.8,
    top_k=None,
    top_p=None,
    seed=123,
):
    """Wrapper de conveniência para gerar texto a partir de uma string de prompt."""
    if seed is not None:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

    ids = tokenizer.encode(prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    context_size = model.pos_emb.weight.shape[0]
    saida = generate(
        model=model,
        idx=idx,
        max_new_tokens=max_new_tokens,
        context_size=context_size,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_id=tokenizer.eot_id,
    )
    return tokenizer.decode(saida[0].tolist())
