"""Script obrigatório de avaliação: recebe um arquivo de texto e um checkpoint e devolve o BPB.

Uso:
    python evaluate.py --checkpoint codigo/Atividade1_checkpoints/vanilla_final.pt \
                       --text codigo/corpus_ufcg_introducoes_alunos/val.txt
"""

import argparse
import hashlib
import json
import math
import os

import torch
import torch.nn.functional as F

from src.model import GPTModel, contar_parametros
from src.tokenizer_utils import (
    TokenizadorUFCG,
    calcular_bytes_por_token,
    criar_dataloader,
    tokenizar_arquivo_texto,
)


def sha256_arquivo(caminho):
    """Calcula o hash SHA-256 de um arquivo em blocos de 1 MB."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


@torch.no_grad()
def avaliar_bpb_e_loss(model, loader, bytes_por_token, device, max_lotes=None):
    """Calcula loss média (nats/token), perplexidade e Bits Por Byte (BPB) sobre um DataLoader."""
    was_training = model.training
    model.eval()
    soma_loss = 0.0
    soma_tokens = 0
    soma_bytes = 0
    use_amp = device.type == "cuda"

    for k, (xb, yb) in enumerate(loader):
        if max_lotes is not None and k >= max_lotes:
            break
        xb_dev = xb.to(device, non_blocking=True)
        yb_dev = yb.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(xb_dev)
            loss_sum = F.cross_entropy(
                logits.float().flatten(0, 1), yb_dev.flatten(), reduction="sum"
            )
        soma_loss += loss_sum.item()
        soma_tokens += yb.numel()
        soma_bytes += bytes_por_token[yb].sum().item()

    if was_training:
        model.train()

    loss_media = soma_loss / soma_tokens
    perplexidade = math.exp(loss_media)
    bpb = soma_loss / (math.log(2) * soma_bytes)
    return {
        "loss": loss_media,
        "perplexidade": perplexidade,
        "bpb": bpb,
        "tokens_avaliados": soma_tokens,
        "bytes_avaliados": soma_bytes,
    }


def main():
    parser = argparse.ArgumentParser(description="Avalia um checkpoint GPT-2 e devolve o BPB.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Caminho do checkpoint .pt.")
    parser.add_argument("--text", type=str, required=True, help="Caminho do arquivo .txt (val ou test).")
    parser.add_argument("--tokenizer", type=str, default=None, help="Caminho do tokenizer.json.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--json-out", type=str, default=None, help="Opcional: salva resultado em JSON.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ck["config"]

    tok_path = args.tokenizer or ck.get("tokenizer_path", "tokenizer_proprio/tokenizer.json")
    if not os.path.exists(tok_path):
        raise FileNotFoundError(f"Tokenizador não encontrado em {tok_path}. Informe via --tokenizer.")

    tokenizer = TokenizadorUFCG(tok_path)
    bytes_por_token = calcular_bytes_por_token(tokenizer)

    model = GPTModel(cfg).to(device)
    state_key = "model_state_dict" if "model_state_dict" in ck else "model"
    model.load_state_dict(ck[state_key])
    model.eval()

    token_ids = tokenizar_arquivo_texto(args.text, tokenizer)
    loader = criar_dataloader(
        token_ids,
        batch_size=args.batch_size,
        max_length=cfg["context_length"],
        stride=cfg["context_length"],
        shuffle=False,
        drop_last=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    metricas = avaliar_bpb_e_loss(model, loader, bytes_por_token, device)
    metricas["checkpoint"] = args.checkpoint
    metricas["sha256"] = sha256_arquivo(args.checkpoint)
    metricas["texto"] = args.text
    metricas["tokenizer"] = tok_path
    metricas["variante"] = ck.get("variant", "desconhecida")
    metricas.update(contar_parametros(model))

    print(f"Checkpoint : {metricas['checkpoint']}")
    print(f"SHA-256    : {metricas['sha256']}")
    print(f"Variante   : {metricas['variante']} | Parâmetros: {metricas['parametros_totais']:,}")
    print(f"Arquivo    : {metricas['texto']} ({metricas['tokens_avaliados']:,} tokens | {metricas['bytes_avaliados']:,} bytes)")
    print(f"Loss       : {metricas['loss']:.4f}")
    print(f"Perplex.   : {metricas['perplexidade']:.2f}")
    print(f"BPB        : {metricas['bpb']:.4f}")

    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(metricas, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
