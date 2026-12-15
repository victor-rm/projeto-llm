"""Treinamento do GPT-2 (Vanilla e modificações isoladas) com loop do Apêndice D e precisão mista fp16.

Uso:
    python train.py --variant vanilla
    python train.py --variant weight_tying
    python train.py --variant rmsnorm
"""

import argparse
import csv
import json
import math
import os
import random
import time
from itertools import islice

import numpy as np
import torch
import torch.nn.functional as F

from evaluate import avaliar_bpb_e_loss, sha256_arquivo
from src.decoding import PROMPTS_FIXOS, gerar_texto
from src.model import GPTModel, contar_parametros
from src.tokenizer_utils import (
    TokenizadorUFCG,
    calcular_bytes_por_token,
    criar_dataloader,
    localizar_corpus,
    pre_tokenizar,
)

BASE_CONFIG = {
    "vocab_size": 16000,
    "context_length": 256,
    "emb_dim": 256,
    "n_heads": 4,
    "n_layers": 4,
    "drop_rate": 0.1,
    "qkv_bias": False,
    "norm_type": "layernorm",
    "weight_tying": False,
}


def fixar_semente(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configurar_variante(variant):
    cfg = dict(BASE_CONFIG)
    if variant == "vanilla":
        pass
    elif variant == "weight_tying":
        cfg["weight_tying"] = True
    elif variant == "rmsnorm":
        cfg["norm_type"] = "rmsnorm"
    else:
        raise ValueError(f"Variante desconhecida: {variant}")
    return cfg


def criar_otimizador_seletivo(model, peak_lr, weight_decay=0.1):
    """AdamW com weight decay apenas nas matrizes de peso (dim >= 2), conforme Apêndice D."""
    decay_params = []
    nodecay_params = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    grupos = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(grupos, lr=peak_lr, betas=(0.9, 0.95), eps=1e-8)


def calcular_lr(passo, total_passos, warmup_steps, initial_lr, peak_lr, min_lr):
    """Schedule do Apêndice D: warmup linear seguido de cosine decay até min_lr."""
    if passo < warmup_steps:
        frac = (passo + 1) / max(1, warmup_steps)
        return initial_lr + frac * (peak_lr - initial_lr)
    progresso = (passo - warmup_steps) / max(1, total_passos - warmup_steps)
    progresso = min(max(progresso, 0.0), 1.0)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progresso))


def salvar_checkpoint_retomada(caminho, model, optimizer, scaler, passo, epoca, lote_na_epoca, extra):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "passo": passo,
            "epoca": epoca,
            "lote_na_epoca": lote_na_epoca,
            "extra": extra,
        },
        caminho,
    )


def carregar_checkpoint_retomada(caminho, model, optimizer, scaler, device):
    ck = torch.load(caminho, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    optimizer.load_state_dict(ck["optimizer"])
    if "scaler" in ck:
        scaler.load_state_dict(ck["scaler"])
    return ck["passo"], ck["epoca"], ck["lote_na_epoca"], ck.get("extra", {})


def main():
    parser = argparse.ArgumentParser(description="Treina GPT-2 (1 época, Apêndice D + fp16).")
    parser.add_argument("--variant", type=str, default="vanilla", choices=["vanilla", "weight_tying", "rmsnorm"])
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--tokenizer", type=str, default="tokenizer_proprio/tokenizer.json")
    parser.add_argument("--ckpt-dir", type=str, default="codigo/Atividade1_checkpoints")
    parser.add_argument("--logs-dir", type=str, default="logs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--peak-lr", type=float, default=6e-4)
    parser.add_argument("--initial-lr", type=float, default=1e-5)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--ckpt-every", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=None, help="Opcional: limita passos para teste rápido.")
    parser.add_argument("--resume", action="store_true", help="Retoma do checkpoint salvo.")
    args = parser.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.logs_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    fixar_semente(args.seed)

    data_dir = localizar_corpus(args.data_dir)
    tokenizer = TokenizadorUFCG(args.tokenizer)
    bytes_por_token = calcular_bytes_por_token(tokenizer)

    train_ids = pre_tokenizar(data_dir, "train", tokenizer, args.ckpt_dir, prefixo="proprio")
    val_ids = pre_tokenizar(data_dir, "val", tokenizer, args.ckpt_dir, prefixo="proprio")

    cfg = configurar_variante(args.variant)
    cfg["vocab_size"] = tokenizer.n_vocab

    train_loader_info = criar_dataloader(
        train_ids,
        batch_size=args.batch_size,
        max_length=cfg["context_length"],
        stride=cfg["context_length"],
        shuffle=True,
        drop_last=True,
        seed=args.seed,
        pin_memory=use_amp,
    )
    train_eval_loader = criar_dataloader(
        train_ids,
        batch_size=args.batch_size,
        max_length=cfg["context_length"],
        stride=cfg["context_length"],
        shuffle=False,
        drop_last=True,
        seed=args.seed,
        pin_memory=use_amp,
    )
    val_loader = criar_dataloader(
        val_ids,
        batch_size=args.batch_size,
        max_length=cfg["context_length"],
        stride=cfg["context_length"],
        shuffle=False,
        drop_last=False,
        seed=args.seed,
        pin_memory=use_amp,
    )

    lotes_por_epoca = len(train_loader_info)
    total_passos = lotes_por_epoca * args.epochs
    if args.max_steps is not None:
        total_passos = min(total_passos, args.max_steps)

    warmup_steps = max(1, int(total_passos * args.warmup_frac))
    eval_every = max(1, total_passos // 10)  # a cada ~10% do treino, como exige o enunciado
    tokens_por_passo = args.batch_size * cfg["context_length"]

    model = GPTModel(cfg).to(device)
    info_params = contar_parametros(model)
    optimizer = criar_otimizador_seletivo(model, peak_lr=args.peak_lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    resume_path = os.path.join(args.ckpt_dir, f"{args.variant}_resume.pt")
    final_path = os.path.join(args.ckpt_dir, f"{args.variant}_final.pt")
    csv_path = os.path.join(args.logs_dir, f"{args.variant}_metrics.csv")
    summary_path = os.path.join(args.logs_dir, f"{args.variant}_summary.json")

    passo_global = 0
    epoca_inicial = 0
    lote_inicial = 0
    tempo_acumulado_anterior = 0.0
    historico = []

    if args.resume and os.path.exists(resume_path):
        passo_global, epoca_inicial, lote_inicial, extra = carregar_checkpoint_retomada(
            resume_path, model, optimizer, scaler, device
        )
        tempo_acumulado_anterior = extra.get("tempo_parede_s", 0.0)
        historico = extra.get("historico", [])
        print(
            f"[RETOMADA] Variante={args.variant} | passo={passo_global} | "
            f"época={epoca_inicial} | lote={lote_inicial}"
        )

    gpu_nome = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== Treino GPT-2 [{args.variant}] ===")
    print(f"Dispositivo      : {device} ({gpu_nome}) | AMP fp16: {use_amp}")
    print(f"Parâmetros       : {info_params['parametros_totais']:,} (weight_tying={info_params['weight_tying_ativo']})")
    print(f"Orçamento        : {total_passos:,} passos x {tokens_por_passo:,} tok = {total_passos * tokens_por_passo:,} tokens")
    print(f"Schedule         : warmup={warmup_steps} passos | peak_lr={args.peak_lr} -> min_lr={args.min_lr} | eval a cada {eval_every} passos")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    campos_csv = [
        "variant",
        "step",
        "epoch_pct",
        "tokens_seen",
        "lr",
        "train_loss",
        "val_loss",
        "val_ppl",
        "val_bpb",
        "tokens_per_sec",
        "peak_mem_mb",
        "elapsed_s",
    ]

    def registrar_avaliacao(step, lr_atual, elapsed_s, tokens_per_sec):
        train_m = avaliar_bpb_e_loss(model, train_eval_loader, bytes_por_token, device, max_lotes=50)
        val_m = avaliar_bpb_e_loss(model, val_loader, bytes_por_token, device, max_lotes=None)
        peak_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            if device.type == "cuda"
            else 0.0
        )
        linha = {
            "variant": args.variant,
            "step": step,
            "epoch_pct": round(100.0 * step / total_passos, 2),
            "tokens_seen": step * tokens_por_passo,
            "lr": round(lr_atual, 8),
            "train_loss": round(train_m["loss"], 4),
            "val_loss": round(val_m["loss"], 4),
            "val_ppl": round(val_m["perplexidade"], 2),
            "val_bpb": round(val_m["bpb"], 4),
            "tokens_per_sec": round(tokens_per_sec, 1),
            "peak_mem_mb": round(peak_mb, 1),
            "elapsed_s": round(elapsed_s, 2),
        }
        historico.append(linha)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=campos_csv)
            writer.writeheader()
            writer.writerows(historico)

        print(
            f"[step {step:4d}/{total_passos} | {linha['epoch_pct']:5.1f}%] "
            f"lr={lr_atual:.2e} | train_loss={linha['train_loss']:.4f} | "
            f"val_loss={linha['val_loss']:.4f} | ppl={linha['val_ppl']:7.2f} | "
            f"bpb={linha['val_bpb']:.4f} | {linha['tokens_per_sec']:,.0f} tok/s | "
            f"mem={linha['peak_mem_mb']:.0f} MB | t={linha['elapsed_s']:.1f}s",
            flush=True,
        )
        return linha

    # Avaliação inicial (passo 0) se não for retomada
    if passo_global == 0:
        registrar_avaliacao(step=0, lr_atual=args.initial_lr, elapsed_s=0.0, tokens_per_sec=0.0)

    t_inicio_sessao = time.time()
    passos_na_sessao = 0
    tempo_eval_total = 0.0

    for epoca in range(epoca_inicial, args.epochs):
        pular = lote_inicial if epoca == epoca_inicial else 0
        loader_epoca = criar_dataloader(
            train_ids,
            batch_size=args.batch_size,
            max_length=cfg["context_length"],
            stride=cfg["context_length"],
            shuffle=True,
            drop_last=True,
            seed=args.seed + epoca,
            pin_memory=use_amp,
        )

        for offset, (xb, yb) in enumerate(islice(iter(loader_epoca), pular, None)):
            if passo_global >= total_passos:
                break

            lote_atual = pular + offset + 1
            lr_atual = calcular_lr(
                passo_global, total_passos, warmup_steps, args.initial_lr, args.peak_lr, args.min_lr
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_atual

            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            model.train()
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                loss = F.cross_entropy(logits.float().flatten(0, 1), yb.flatten())

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            passo_global += 1
            passos_na_sessao += 1

            # Checkpoint periódico para retomada
            if passo_global % args.ckpt_every == 0 and passo_global < total_passos:
                elapsed_agora = tempo_acumulado_anterior + (time.time() - t_inicio_sessao)
                salvar_checkpoint_retomada(
                    resume_path,
                    model,
                    optimizer,
                    scaler,
                    passo=passo_global,
                    epoca=epoca,
                    lote_na_epoca=lote_atual,
                    extra={"tempo_parede_s": elapsed_agora, "historico": historico},
                )

            # Avaliação a cada ~10% do treino (e no passo final)
            if passo_global % eval_every == 0 or passo_global == total_passos:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_antes_eval = time.time()
                tempo_treino_puro = (t_antes_eval - t_inicio_sessao) - tempo_eval_total
                tok_s = (passos_na_sessao * tokens_por_passo) / max(1e-6, tempo_treino_puro)
                elapsed_parede = tempo_acumulado_anterior + (t_antes_eval - t_inicio_sessao)
                registrar_avaliacao(
                    step=passo_global,
                    lr_atual=lr_atual,
                    elapsed_s=elapsed_parede,
                    tokens_per_sec=tok_s,
                )
                tempo_eval_total += time.time() - t_antes_eval

        lote_inicial = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    tempo_parede_total = tempo_acumulado_anterior + (time.time() - t_inicio_sessao)
    tempo_treino_puro_total = max(1e-6, (time.time() - t_inicio_sessao) - tempo_eval_total)
    throughput_medio = (passos_na_sessao * tokens_por_passo) / tempo_treino_puro_total
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )

    metrica_final = historico[-1]

    # Salva checkpoint final congelado (compacto, para evaluate.py e registro SHA-256)
    torch.save(
        {
            "variant": args.variant,
            "config": cfg,
            "tokenizer_path": args.tokenizer,
            "seed": args.seed,
            "model_state_dict": model.state_dict(),
            "final_metrics": metrica_final,
        },
        final_path,
    )
    hash_final = sha256_arquivo(final_path)

    # Gera amostras rápidas nos 3 prompts fixos (greedy e top-p=0.9, T=0.8)
    amostras = {}
    for prompt in PROMPTS_FIXOS:
        amostras[prompt] = {
            "greedy": gerar_texto(model, tokenizer, prompt, device, max_new_tokens=60, temperature=0.0, seed=args.seed),
            "temp0.8_topp0.9": gerar_texto(
                model, tokenizer, prompt, device, max_new_tokens=60, temperature=0.8, top_p=0.9, seed=args.seed
            ),
        }

    resumo = {
        "variant": args.variant,
        "gpu": gpu_nome,
        "seed": args.seed,
        "config": cfg,
        "hyperparameters": {
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "total_steps": total_passos,
            "tokens_budget": total_passos * tokens_por_passo,
            "peak_lr": args.peak_lr,
            "initial_lr": args.initial_lr,
            "min_lr": args.min_lr,
            "warmup_steps": warmup_steps,
            "weight_decay": args.weight_decay,
            "max_grad_norm": args.max_grad_norm,
            "amp_fp16": use_amp,
        },
        "parameters": info_params,
        "final_metrics": {
            "train_loss": metrica_final["train_loss"],
            "val_loss": metrica_final["val_loss"],
            "val_ppl": metrica_final["val_ppl"],
            "val_bpb": metrica_final["val_bpb"],
            "throughput_tokens_per_sec": round(throughput_medio, 1),
            "peak_mem_mb": round(peak_mem_mb, 1),
            "wall_time_s": round(tempo_parede_total, 2),
        },
        "checkpoint_final": final_path,
        "checkpoint_sha256": hash_final,
        "samples_fixed_prompts": amostras,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(resumo, f, ensure_ascii=False, indent=2)

    print("\n=== Treino Concluído ===")
    print(f"Checkpoint final : {final_path}")
    print(f"SHA-256          : {hash_final}")
    print(
        f"Val loss={metrica_final['val_loss']:.4f} | PPL={metrica_final['val_ppl']:.2f} | "
        f"BPB={metrica_final['val_bpb']:.4f} | Throughput={throughput_medio:,.1f} tok/s | "
        f"Mem={peak_mem_mb:.1f} MB | Tempo={tempo_parede_total:.1f} s"
    )
    print(f"Resumo salvo em  : {summary_path}")


if __name__ == "__main__":
    main()
