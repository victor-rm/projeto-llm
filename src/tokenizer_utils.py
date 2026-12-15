"""Utilitários de localização do corpus, tokenizador e pré-tokenização."""

import glob
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer

SEP = "\n<|endoftext|>\n"


def localizar_corpus(data_dir=None):
    """Localiza a pasta do corpus de introduções da UFCG (Local, Colab ou Kaggle)."""
    if data_dir and os.path.exists(os.path.join(data_dir, "train.txt")):
        return os.path.abspath(data_dir)

    candidatos = [
        "codigo/corpus_ufcg_introducoes_alunos",
        "corpus_ufcg_introducoes_alunos",
        "corpus",
        "/content/corpus",
        "/content/corpus_ufcg_introducoes_alunos",
    ]
    for pasta in candidatos:
        if os.path.exists(os.path.join(pasta, "train.txt")):
            return os.path.abspath(pasta)

    achados = glob.glob("/kaggle/input/**/train.txt", recursive=True)
    if achados:
        return os.path.dirname(achados[0])

    raise FileNotFoundError(
        "Corpus não encontrado. Informe --data-dir ou coloque 'corpus_ufcg_introducoes_alunos' em codigo/."
    )


class TokenizadorUFCG:
    """Envolve um tokenizador BPE da Hugging Face com a interface do tiktoken usada no livro."""

    def __init__(self, caminho):
        self.caminho = caminho
        self.tok = Tokenizer.from_file(caminho)
        self.eot_id = self.tok.token_to_id("<|endoftext|>")
        if self.eot_id is None:
            raise ValueError(f"Token especial <|endoftext|> não encontrado em {caminho}")
        self.n_vocab = self.tok.get_vocab_size()

    def encode(self, texto, allowed_special=None):
        return self.tok.encode(texto).ids

    def encode_batch(self, textos):
        return [e.ids for e in self.tok.encode_batch(textos)]

    def decode(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=False)


def tokenizar_arquivo_texto(caminho_txt, tokenizer, tamanho_lote=1000):
    """Tokeniza um arquivo .txt com documentos separados por SEP e retorna array uint16."""
    with open(caminho_txt, encoding="utf-8") as f:
        conteudo = f.read()

    if SEP in conteudo:
        docs = [d for d in conteudo.split(SEP) if d.strip()]
    else:
        docs = [conteudo] if conteudo.strip() else []

    pedacos = []
    for i in range(0, len(docs), tamanho_lote):
        lote = docs[i : i + tamanho_lote]
        for ids in tokenizer.encode_batch(lote):
            pedacos.append(np.asarray(ids + [tokenizer.eot_id], dtype=np.uint16))

    if not pedacos:
        return np.asarray([], dtype=np.uint16)
    return np.concatenate(pedacos)


def pre_tokenizar(data_dir, nome, tokenizer, cache_dir, prefixo="proprio", tamanho_lote=1000):
    """Pré-tokeniza train.txt ou val.txt uma única vez e salva/carrega em formato .npy."""
    os.makedirs(cache_dir, exist_ok=True)
    destino = os.path.join(cache_dir, f"{nome}_{prefixo}_ids.npy")
    if os.path.exists(destino):
        return np.load(destino)

    caminho_txt = os.path.join(data_dir, f"{nome}.txt")
    tokens = tokenizar_arquivo_texto(caminho_txt, tokenizer, tamanho_lote=tamanho_lote)
    np.save(destino, tokens)
    return tokens


def calcular_bytes_por_token(tokenizer):
    """Tabela com o número de bytes UTF-8 de cada token do vocabulário (para cálculo de BPB)."""
    bytes_por_token = torch.tensor(
        [len(tokenizer.decode([i]).encode("utf-8")) for i in range(tokenizer.n_vocab)],
        dtype=torch.long,
    )
    bytes_por_token[tokenizer.eot_id] = 1
    return bytes_por_token


class GPTDatasetTokens(Dataset):
    """Janelas deslizantes de tamanho max_length recortadas sob demanda de um array de ids."""

    def __init__(self, token_ids, max_length, stride):
        self.ids = torch.from_numpy(np.asarray(token_ids, dtype=np.int64))
        self.max_length = max_length
        self.stride = stride
        self.n = len(range(0, len(token_ids) - max_length, stride))

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        i = idx * self.stride
        x = self.ids[i : i + self.max_length]
        y = self.ids[i + 1 : i + self.max_length + 1]
        return x, y


def criar_dataloader(
    token_ids,
    batch_size=32,
    max_length=256,
    stride=256,
    shuffle=True,
    drop_last=True,
    num_workers=2,
    seed=123,
    pin_memory=True,
):
    """Cria DataLoader reprodutível (com semente fixa) para treino ou validação."""
    dataset = GPTDatasetTokens(token_ids, max_length, stride)
    gerador = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=gerador,
    )
