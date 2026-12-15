"""Obrigatória 3: Comparação sistemática de estratégias de decodificação nos 3 prompts fixos.

Uso:
    python generate_samples.py
"""

import argparse
import json
import os

import torch

from src.decoding import PROMPTS_FIXOS, gerar_texto
from src.model import GPTModel
from src.tokenizer_utils import TokenizadorUFCG

ESTRATEGIAS = [
    {"nome": "greedy", "temperature": 0.0, "top_k": None, "top_p": None},
    {"nome": "temp_0.7_sem_filtro", "temperature": 0.7, "top_k": None, "top_p": None},
    {"nome": "temp_0.8_topk_40", "temperature": 0.8, "top_k": 40, "top_p": None},
    {"nome": "temp_0.8_topp_0.9", "temperature": 0.8, "top_k": None, "top_p": 0.9},
    {"nome": "temp_1.0_topp_0.9", "temperature": 1.0, "top_k": None, "top_p": 0.9},
    {"nome": "temp_1.2_topk_50_topp_0.95", "temperature": 1.2, "top_k": 50, "top_p": 0.95},
]


def main():
    parser = argparse.ArgumentParser(description="Gera amostras comparando decodificação nos 3 prompts fixos.")
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=[
            "codigo/Atividade1_checkpoints/vanilla_final.pt",
            "codigo/Atividade1_checkpoints/weight_tying_final.pt",
            "codigo/Atividade1_checkpoints/rmsnorm_final.pt",
        ],
    )
    parser.add_argument("--max-new-tokens", type=int, default=70)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--out", type=str, default="logs/decoding_samples.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resultados = {}

    for ckpt_path in args.checkpoints:
        if not os.path.exists(ckpt_path):
            print(f"[AVISO] Checkpoint não encontrado, pulando: {ckpt_path}")
            continue

        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        variante = ck.get("variant", os.path.basename(ckpt_path))
        cfg = ck["config"]
        tok_path = ck.get("tokenizer_path", "tokenizer_proprio/tokenizer.json")
        tokenizer = TokenizadorUFCG(tok_path)

        model = GPTModel(cfg).to(device)
        model.load_state_dict(ck["model_state_dict"])
        model.eval()

        print(f"\n================ Variante: {variante} ================")
        resultados[variante] = {}
        for prompt in PROMPTS_FIXOS:
            resultados[variante][prompt] = {}
            print(f"\nPrompt: {prompt!r}")
            for est in ESTRATEGIAS:
                texto = gerar_texto(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    device=device,
                    max_new_tokens=args.max_new_tokens,
                    temperature=est["temperature"],
                    top_k=est["top_k"],
                    top_p=est["top_p"],
                    seed=args.seed,
                )
                resultados[variante][prompt][est["nome"]] = texto
                print(f"  [{est['nome']:26s}] {texto}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)
    print(f"\nAmostras salvas em {args.out}")


if __name__ == "__main__":
    main()
