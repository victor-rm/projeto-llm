"""Obrigatória 1: Treinamento do tokenizador BPE 16k próprio e comparação de fertilidade/segmentação.

Uso:
    python train_tokenizer.py
"""

import argparse
import csv
import json
import os
import time

import tiktoken
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

from src.tokenizer_utils import SEP, TokenizadorUFCG, localizar_corpus, pre_tokenizar


def treinar_bpe_proprio(train_txt, output_path, vocab_size=16000, min_frequency=2):
    """Treina um tokenizador BPE em nível de byte (vocab_size=16k) usando apenas train.txt."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    def iterador_documentos():
        with open(train_txt, encoding="utf-8") as f:
            docs = [d for d in f.read().split(SEP) if d.strip()]
        for doc in docs:
            yield doc

    t0 = time.time()
    tokenizer.train_from_iterator(iterador_documentos(), trainer=trainer)
    tempo = time.time() - t0
    tokenizer.save(output_path)
    return tempo


def medir_fertilidade(docs, encode_fn, nome_split, tamanho_lote=1000):
    """Calcula total de palavras, total de tokens e fertilidade (tokens/palavra) sobre os documentos."""
    total_palavras = sum(len(d.split()) for d in docs)
    total_bytes = sum(len(d.encode("utf-8")) for d in docs)
    total_tokens = 0
    for i in range(0, len(docs), tamanho_lote):
        lote = docs[i : i + tamanho_lote]
        total_tokens += sum(len(ids) for ids in encode_fn(lote))
    fertilidade = total_tokens / total_palavras
    bytes_por_token = total_bytes / total_tokens
    return {
        "split": nome_split,
        "palavras": total_palavras,
        "tokens": total_tokens,
        "bytes": total_bytes,
        "fertilidade_tokens_por_palavra": round(fertilidade, 4),
        "bytes_por_token": round(bytes_por_token, 4),
    }


def segmentar_tokens(texto, tok_hf_ou_tiktoken, eh_tiktoken=False):
    """Retorna lista de strings representando cada subword produzido para o texto."""
    if eh_tiktoken:
        ids = tok_hf_ou_tiktoken.encode(texto, allowed_special={"<|endoftext|>"})
        pecas = [tok_hf_ou_tiktoken.decode([i]) for i in ids]
    else:
        ids = tok_hf_ou_tiktoken.encode(texto)
        pecas = [tok_hf_ou_tiktoken.decode([i]) for i in ids]
    return {"n_tokens": len(ids), "tokens": pecas}


def main():
    parser = argparse.ArgumentParser(description="Treina BPE 16k próprio e compara tokenizadores.")
    parser.add_argument("--data-dir", type=str, default=None, help="Diretório do corpus UFCG.")
    parser.add_argument("--out-dir", type=str, default="tokenizer_proprio", help="Pasta de saída do tokenizador.")
    parser.add_argument("--cache-dir", type=str, default="codigo/Atividade1_checkpoints", help="Pasta para .npy.")
    parser.add_argument("--logs-dir", type=str, default="logs", help="Pasta para salvar logs CSV/JSON.")
    parser.add_argument("--vocab-size", type=int, default=16000)
    parser.add_argument("--force", action="store_true", help="Re-treina o tokenizador mesmo se já existir.")
    args = parser.parse_args()

    data_dir = localizar_corpus(args.data_dir)
    os.makedirs(args.logs_dir, exist_ok=True)
    train_txt = os.path.join(data_dir, "train.txt")
    val_txt = os.path.join(data_dir, "val.txt")
    proprio_json = os.path.join(args.out_dir, "tokenizer.json")
    ref_json = os.path.join(data_dir, "tokenizer_16k", "tokenizer.json")

    if args.force or not os.path.exists(proprio_json):
        print(f"Treinando tokenizador BPE {args.vocab_size} próprio em {train_txt}...")
        tempo_treino = treinar_bpe_proprio(train_txt, proprio_json, vocab_size=args.vocab_size)
        print(f"Tokenizador próprio salvo em {proprio_json} ({tempo_treino:.1f} s)")
    else:
        tempo_treino = 0.0
        print(f"Tokenizador próprio já existe em {proprio_json} (use --force para re-treinar).")

    tok_proprio = TokenizadorUFCG(proprio_json)
    tok_ref = TokenizadorUFCG(ref_json)
    tok_gpt2 = tiktoken.get_encoding("gpt2")

    print(
        f"Próprio: vocab={tok_proprio.n_vocab}, eot_id={tok_proprio.eot_id} | "
        f"Referência: vocab={tok_ref.n_vocab}, eot_id={tok_ref.eot_id} | "
        f"tiktoken gpt2: vocab={tok_gpt2.n_vocab}"
    )

    with open(train_txt, encoding="utf-8") as f:
        train_docs = [d for d in f.read().split(SEP) if d.strip()]
    with open(val_txt, encoding="utf-8") as f:
        val_docs = [d for d in f.read().split(SEP) if d.strip()]

    avaliadores = [
        ("bpe_16k_proprio", tok_proprio.n_vocab, lambda lote: tok_proprio.encode_batch(lote)),
        ("bpe_16k_referencia", tok_ref.n_vocab, lambda lote: tok_ref.encode_batch(lote)),
        (
            "tiktoken_gpt2",
            tok_gpt2.n_vocab,
            lambda lote: tok_gpt2.encode_batch(lote, allowed_special={"<|endoftext|>"}),
        ),
    ]

    linhas_csv = []
    for nome_tok, vocab_sz, fn in avaliadores:
        for split_nome, docs in [("train", train_docs), ("val", val_docs)]:
            t0 = time.time()
            res = medir_fertilidade(docs, fn, split_nome)
            res["tokenizador"] = nome_tok
            res["vocab_size"] = vocab_sz
            res["tempo_encode_s"] = round(time.time() - t0, 2)
            linhas_csv.append(res)
            print(
                f"[{nome_tok:18s} | {split_nome:5s}] "
                f"tokens={res['tokens']:,} | palavras={res['palavras']:,} | "
                f"fertilidade={res['fertilidade_tokens_por_palavra']:.4f} tok/palavra | "
                f"bytes/tok={res['bytes_por_token']:.3f}"
            )

    csv_path = os.path.join(args.logs_dir, "tokenizer_comparison.csv")
    campos = [
        "tokenizador",
        "vocab_size",
        "split",
        "palavras",
        "tokens",
        "bytes",
        "fertilidade_tokens_por_palavra",
        "bytes_por_token",
        "tempo_encode_s",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        writer.writerows(linhas_csv)
    print(f"Tabela de fertilidade salva em {csv_path}")

    # Análise qualitativa de segmentação: acentos, clíticos e conjugações
    casos = {
        "acentos": ["educação", "análise", "público", "histórico", "saúde", "estatística", "não", "também"],
        "cliticos": ["dá-lo", "analisá-lo", "torná-los", "fê-lo", "observa-se", "propõe-se"],
        "conjugacoes": ["desenvolveram", "implementamos", "caracterizando", "avaliaremos", "contribuíssem", "correspondem"],
        "frases": [
            "Este trabalho tem como objetivo analisá-lo à luz da literatura científica.",
            "Nos últimos anos, a aplicação de métodos computacionais cresceu significativamente.",
        ],
    }

    seg_report = {}
    for categoria, exemplos in casos.items():
        seg_report[categoria] = []
        print(f"\n--- Segmentação ({categoria}) ---")
        for ex in exemplos:
            item = {
                "texto": ex,
                "bpe_16k_proprio": segmentar_tokens(ex, tok_proprio, eh_tiktoken=False),
                "bpe_16k_referencia": segmentar_tokens(ex, tok_ref, eh_tiktoken=False),
                "tiktoken_gpt2": segmentar_tokens(ex, tok_gpt2, eh_tiktoken=True),
            }
            seg_report[categoria].append(item)
            print(
                f"  '{ex}' -> próprio({item['bpe_16k_proprio']['n_tokens']}): {item['bpe_16k_proprio']['tokens']} | "
                f"ref({item['bpe_16k_referencia']['n_tokens']}): {item['bpe_16k_referencia']['tokens']} | "
                f"gpt2({item['tiktoken_gpt2']['n_tokens']}): {item['tiktoken_gpt2']['tokens']}"
            )

    seg_path = os.path.join(args.logs_dir, "tokenizer_segmentation.json")
    with open(seg_path, "w", encoding="utf-8") as f:
        json.dump(
            {"tempo_treino_proprio_s": round(tempo_treino, 2), "casos": seg_report},
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nSegmentação qualitativa salva em {seg_path}")

    # Pré-tokeniza train e val com o tokenizador próprio
    print("\nPré-tokenizando train.txt e val.txt com o tokenizador próprio...")
    t0 = time.time()
    train_ids = pre_tokenizar(data_dir, "train", tok_proprio, args.cache_dir, prefixo="proprio")
    val_ids = pre_tokenizar(data_dir, "val", tok_proprio, args.cache_dir, prefixo="proprio")
    print(
        f"Pré-tokenização concluída em {time.time() - t0:.1f}s: "
        f"train={len(train_ids):,} tokens | val={len(val_ids):,} tokens"
    )


if __name__ == "__main__":
    main()
