"""Gera gráficos em alta resolução (PNG e PDF) a partir dos logs CSV para o relatório SBC.

Uso:
    python plot_results.py
"""

import csv
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def ler_csv(caminho):
    with open(caminho, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    os.makedirs("figures", exist_ok=True)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 150,
    })

    variantes = [
        ("vanilla", "GPT-2 Vanilla (11,41M)", "#1f77b4", "-"),
        ("weight_tying", "GPT-2 + Weight Tying (7,32M)", "#d62728", "--"),
        ("rmsnorm", "GPT-2 + RMSNorm (11,41M)", "#2ca02c", "-."),
    ]

    dados = {}
    for var, label, cor, ls in variantes:
        csv_path = f"logs/{var}_metrics.csv"
        if os.path.exists(csv_path):
            rows = ler_csv(csv_path)
            dados[var] = {
                "label": label,
                "cor": cor,
                "ls": ls,
                "tokens_m": [float(r["tokens_seen"]) / 1e6 for r in rows],
                "train_loss": [float(r["train_loss"]) for r in rows],
                "val_loss": [float(r["val_loss"]) for r in rows],
                "val_ppl": [float(r["val_ppl"]) for r in rows],
                "val_bpb": [float(r["val_bpb"]) for r in rows],
                "lr": [float(r["lr"]) for r in rows],
            }

    if not dados:
        print("Nenhum log encontrado em logs/*_metrics.csv.")
        return

    # 1. Curvas de Loss (Treino e Validação) - ignorando passo 0 para melhor zoom se necessário, ou 2 painéis
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for var, d in dados.items():
        # Painel esquerdo: curva completa desde o passo 0
        axes[0].plot(d["tokens_m"], d["val_loss"], color=d["cor"], linestyle=d["ls"], marker="o", markersize=4, label=f"{d['label']} (val)")
        axes[0].plot(d["tokens_m"], d["train_loss"], color=d["cor"], linestyle=":", alpha=0.65, label=f"{d['label']} (treino)")
        # Painel direito: zoom a partir de 10% do treino (step > 0)
        axes[1].plot(d["tokens_m"][1:], d["val_loss"][1:], color=d["cor"], linestyle=d["ls"], marker="o", markersize=4.5, label=d["label"])

    axes[0].set_title("Curvas de Loss (Treino e Validação)")
    axes[0].set_xlabel("Tokens vistos (milhões)")
    axes[0].set_ylabel("Cross-Entropy Loss (nats/token)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.5)

    axes[1].set_title("Loss de Validação (Zoom: 10% a 100% da época)")
    axes[1].set_xlabel("Tokens vistos (milhões)")
    axes[1].set_ylabel("Loss de Validação (nats/token)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig("figures/loss_curves.pdf", bbox_inches="tight")
    fig.savefig("figures/loss_curves.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Perplexidade e BPB na Validação (a partir de 10% para escala legível)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for var, d in dados.items():
        axes[0].plot(d["tokens_m"][1:], d["val_ppl"][1:], color=d["cor"], linestyle=d["ls"], marker="s", markersize=4.5, label=d["label"])
        axes[1].plot(d["tokens_m"][1:], d["val_bpb"][1:], color=d["cor"], linestyle=d["ls"], marker="^", markersize=4.5, label=d["label"])

    axes[0].set_title("Perplexidade na Validação")
    axes[0].set_xlabel("Tokens vistos (milhões)")
    axes[0].set_ylabel("Perplexidade (menor é melhor)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Bits por Byte (BPB) na Validação")
    axes[1].set_xlabel("Tokens vistos (milhões)")
    axes[1].set_ylabel("BPB (menor é melhor)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig("figures/ppl_bpb_curves.pdf", bbox_inches="tight")
    fig.savefig("figures/ppl_bpb_curves.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Gráfico de fertilidade dos tokenizadores
    tok_csv = "logs/tokenizer_comparison.csv"
    if os.path.exists(tok_csv):
        rows = [r for r in ler_csv(tok_csv) if r["split"] == "train"]
        nomes = ["BPE 16k\n(Próprio)", "BPE 16k\n(Referência)", "tiktoken\n(GPT-2 50k)"]
        ferts = [float(r["fertilidade_tokens_por_palavra"]) for r in rows]
        cores = ["#1f77b4", "#7f7f7f", "#ff7f0e"]

        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        bars = ax.bar(nomes, ferts, color=cores, width=0.55)
        for bar, val in zip(bars, ferts):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.04, f"{val:.2f}", ha="center", va="bottom", fontweight="bold")
        ax.set_ylabel("Fertilidade (tokens / palavra)")
        ax.set_title("Fertilidade no Corpus de Treino (UFCG)")
        ax.set_ylim(0, max(ferts) * 1.18)
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig("figures/tokenizer_fertility.pdf", bbox_inches="tight")
        fig.savefig("figures/tokenizer_fertility.png", bbox_inches="tight")
        plt.close(fig)

    print("Figuras geradas em figures/: loss_curves, ppl_bpb_curves, tokenizer_fertility (.png e .pdf)")


if __name__ == "__main__":
    main()
