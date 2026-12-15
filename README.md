# Atividade 1 — GPT-2 do Zero em Português: Weight Tying e RMSNorm vs. Vanilla

**Aluno:** Victor Ribeiro  
**Disciplina:** Grandes Modelos de Linguagem (UFCG — Prof. Leandro Balby Marinho)  
**Trilha:** Graduação (Entrega Final)

Implementação explícita do modelo decoder-only **GPT-2** baseada em *Build a Large Language Model (From Scratch)* (Sebastian Raschka, Caps. 2–5 e Apêndice D), treinada do zero sobre o corpus de introduções acadêmicas da UFCG (20.722 documentos de treino, ~27,45M tokens; 1.152 documentos de validação, ~1,58M tokens) com tokenizador BPE próprio de 16k.

---

## 1. Hashes SHA-256 dos Checkpoints Finais (Congelados para o Teste)

Verificados via `sha256sum` e `evaluate.py`:

| Variante | Checkpoint Final | Tamanho | SHA-256 |
|---|---|---:|---|
| **GPT-2 Vanilla** (LayerNorm) | `codigo/Atividade1_checkpoints/vanilla_final.pt` | 45 MB | `92968bbe229c78912042cef122767d6ffdd84b38860fe2ef7fea64394658ece2` |
| **GPT-2 + RMSNorm** (isolado) | `codigo/Atividade1_checkpoints/rmsnorm_final.pt` | 45 MB | `18de22d6f2184e7bb4fc19adfbd32788421bffa1930cc33cd54b62a0a6f5d7cb` |
| **GPT-2 + Weight Tying** (isolado) | `codigo/Atividade1_checkpoints/weight_tying_final.pt` | 29 MB | `7851234a0bd4703919486e71acbed62b770278a8fc09dc4af4715a764910914e` |

> **Como avaliar no conjunto de teste (`test.txt`) após a liberação:**
> ```bash
> sha256sum codigo/Atividade1_checkpoints/*_final.pt
> python evaluate.py --checkpoint codigo/Atividade1_checkpoints/vanilla_final.pt --text caminho/para/test.txt
> python evaluate.py --checkpoint codigo/Atividade1_checkpoints/rmsnorm_final.pt --text caminho/para/test.txt
> python evaluate.py --checkpoint codigo/Atividade1_checkpoints/weight_tying_final.pt --text caminho/para/test.txt
> ```

---

## 2. Resumo dos Resultados (Todos Extraídos de `logs/`)

### 2.1. Tokenizador BPE 16k Próprio vs. Referência vs. `tiktoken` (`gpt2`)
Fonte: [`logs/tokenizer_comparison.csv`](logs/tokenizer_comparison.csv) e [`logs/tokenizer_segmentation.json`](logs/tokenizer_segmentation.json).

| Tokenizador | Vocabulário | Split | Tokens | Fertilidade (tok/palavra) | Bytes / Token |
|---|---:|---|---:|---:|---:|
| **BPE 16k Próprio** (`train.txt`) | 16.000 | `train` | 27.430.769 | **1,3720** | 5,007 |
| **BPE 16k Referência** | 16.000 | `train` | 27.430.769 | 1,3720 | 5,007 |
| **`tiktoken` (`gpt2`)** | 50.257 | `train` | 48.476.254 | 2,4247 | 2,833 |
| **BPE 16k Próprio** (`train.txt`) | 16.000 | `val` | 1.574.990 | **1,3734** | 5,005 |
| **`tiktoken` (`gpt2`)** | 50.257 | `val` | 2.785.704 | 2,4291 | 2,830 |

### 2.2. Comparação Experimental Isolada (Mesma Semente `123`, Mesmo Orçamento de `27.451.392` Tokens)
Configuração base: `n_layers=4`, `n_heads=4`, `emb_dim=256`, `context_length=256`, `vocab_size=16000`, `drop_rate=0.1`, `qkv_bias=False`, `batch_size=32` (`3.351` passos = 1 época), `peak_lr=6e-4 → min_lr=6e-5` (warmup linear 5% + cosine decay), `AdamW` seletivo (`weight_decay=0.1` só em matrizes 2D+), `clip_grad_norm=1.0`, precisão mista `fp16` + `GradScaler` em GPU **AMD Radeon RX 7600 (8 GB VRAM, ROCm)**. Inicialização padrão do GPT-2 (`N(0, 0.02)`) aplicada uniformemente em todas as variantes.

Fontes: [`logs/vanilla_metrics.csv`](logs/vanilla_metrics.csv), [`logs/rmsnorm_metrics.csv`](logs/rmsnorm_metrics.csv), [`logs/weight_tying_metrics.csv`](logs/weight_tying_metrics.csv) e [`logs/eval_val_*.json`](logs/).

| Variante | Parâmetros Totais (Ativos) | Val Loss | Val PPL | Val BPB | Throughput | Pico VRAM | Tempo Parede |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GPT-2 Vanilla** | 11.414.016 (100%) | **4,1907** | **66,07** | **1,2085** | 90.339 tok/s | 3.000,5 MB | 387,5 s |
| **GPT-2 + RMSNorm** | 11.411.712 (-0,02%) | 4,1941 | 66,29 | 1,2095 | 91.591 tok/s | **2.928,5 MB** | 381,6 s |
| **GPT-2 + Weight Tying** | **7.318.016 (-35,89%)** | 4,2708 | 71,58 | 1,2316 | **92.325 tok/s** | 2.952,5 MB | **380,6 s** |

---

## 3. Como Reproduzir Cada Experimento com Um Comando

### Instalação das dependências
```bash
pip install -r requirements.txt
```
*(Coloque o corpus descompactado em `codigo/corpus_ufcg_introducoes_alunos/` ou passe `--data-dir <caminho>`.)*

### 1. Testes de sanidade (shapes, máscara causal, Weight Tying, RMSNorm e decodificação)
```bash
python test_sanity.py
```

### 2. Treinar o tokenizador BPE 16k próprio + tabela de fertilidade e segmentação
```bash
python train_tokenizer.py
```

### 3. Treinar cada modelo (1 época, retomável via `--resume`)
```bash
python train.py --variant vanilla
python train.py --variant rmsnorm
python train.py --variant weight_tying
```

### 4. Gerar amostras comparando estratégias de decodificação nos 3 prompts fixos
```bash
python generate_samples.py
```

### 5. Avaliar BPB em qualquer arquivo de texto (`val.txt` ou `test.txt`)
```bash
python evaluate.py --checkpoint codigo/Atividade1_checkpoints/vanilla_final.pt --text codigo/corpus_ufcg_introducoes_alunos/val.txt
```

### 6. Gerar figuras a partir dos logs CSV
```bash
python plot_results.py
```

### 7. Execução interativa / Google Colab (GPU T4)
Abra [`codigo/AtividadeGPT2_Victor_Ribeiro.ipynb`](codigo/AtividadeGPT2_Victor_Ribeiro.ipynb) no Colab (com acelerador **T4 GPU**) ou localmente no VS Code. Todo o código é explícito e compatível com `fp16` + `GradScaler` (sem dependência de `bfloat16`).

---

## 4. Estrutura do Repositório

```text
├── README.md                          # Reprodução em 1 comando, tabelas e hashes SHA-256
├── requirements.txt                   # Dependências Python
├── src/
│   ├── tokenizer_utils.py             # Wrapper TokenizadorUFCG, pré-tokenização, Dataset e DataLoader
│   ├── model.py                       # GPT-2 explícito (LayerNorm, RMSNorm, GELU, MHA, GPTModel + Weight Tying)
│   └── decoding.py                    # Greedy, temperatura, top-k e top-p (nucleus)
├── train_tokenizer.py                 # Treino do BPE 16k próprio + fertilidade/segmentação
├── train.py                           # Loop Apêndice D + fp16 + checkpoints com retomada + logs CSV
├── evaluate.py                        # Avaliação de BPB, loss, perplexidade e conferência SHA-256
├── generate_samples.py                # Amostras nos 3 prompts fixos em múltiplas estratégias
├── plot_results.py                    # Geração dos gráficos a partir dos CSVs
├── test_sanity.py                     # Testes automatizados de shapes, máscara causal e variantes
├── tokenizer_proprio/tokenizer.json   # Tokenizador BPE 16k treinado apenas em train.txt
├── logs/                              # Logs CSV e JSON versionados de todos os experimentos
├── figures/                           # Gráficos em PNG e PDF usados no relatório
├── relatorio/                         # Relatório SBC compilado (relatorio_sbc_victor_ribeiro.pdf)
└── codigo/
    ├── AtividadeGPT2_Victor_Ribeiro.ipynb  # Notebook autocontido (Local ROCm <-> Colab T4)
    └── Atividade1_checkpoints/             # Checkpoints finais (.pt)
```

---

## 5. Declaração de Uso de Ferramentas de IA

Este `README.md`, bem como o apoio à formatação do relatório em LaTeX, revisão textual, verificação de consistência entre logs e tabelas e organização do código, contou com assistência de ferramentas baseadas em LLMs. Todos os experimentos foram executados localmente na GPU AMD Radeon RX 7600, com métricas e hashes SHA-256 extraídos diretamente dos logs versionados e dos checkpoints gerados.
