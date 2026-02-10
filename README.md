# GPT-2 NLG Fine-tuning with LoRA

> Fine-tune GPT-2 for natural language generation using Low-Rank Adaptation (LoRA), training only ~0.35M parameters instead of 345M while matching full fine-tuning quality.

## Overview

### What is this?

This workflow fine-tunes GPT-2 models on structured data-to-text generation tasks using LoRA (Low-Rank Adaptation). Instead of updating all 345M+ parameters, LoRA injects small trainable rank-decomposition matrices into the attention layers, reducing the trainable parameter count by over 99%. The result is a model that generates natural language descriptions from structured inputs (key-value pairs, data triples, RDF triples) with comparable quality to full fine-tuning.

### Why use this?

Full fine-tuning of GPT-2 Medium requires storing and updating 345M parameters per task. With LoRA, you only train ~0.35M parameters and save ~1.5MB checkpoints instead of ~1.3GB. This makes it practical to:

- Fine-tune on a single GPU with limited memory
- Store and switch between many task-specific adapters efficiently
- Train significantly faster with minimal quality loss

### When to use this?

Use this workflow when you need to:

- Generate natural language descriptions from structured data (tables, triples, key-value pairs)
- Reproduce the LoRA paper results on NLG benchmarks (E2E, DART, WebNLG)
- Understand how LoRA integrates into a GPT-2 training pipeline

**Example use cases:**
- Restaurant description generation from attribute tables (E2E)
- Data-to-text generation from knowledge graph triples (WebNLG)
- Structured data verbalization from heterogeneous data sources (DART)

---

## Quick Start

### Prerequisites

- Python 3.8+
- PyTorch >= 1.7.1 with CUDA support
- 1+ NVIDIA GPU (16GB+ VRAM recommended for GPT-2 Medium)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-microsoft-lora-gpt2-nlg-finetuning.git
cd workflow-microsoft-lora-gpt2-nlg-finetuning
pip install -r requirements.txt
```

### Setup

```bash
# Download pretrained GPT-2 checkpoints
bash scripts/download_checkpoints.sh

# Prepare datasets (requires raw data in data/ directory)
bash scripts/prepare_data.sh
```

### Train on E2E (single GPU)

```bash
python -m torch.distributed.launch --nproc_per_node=1 scripts/train.py \
    --train_data ./data/e2e/train.jsonl \
    --valid_data ./data/e2e/valid.jsonl \
    --train_batch_size 8 \
    --grad_acc 1 \
    --valid_batch_size 4 \
    --seq_len 512 \
    --model_card gpt2.md \
    --init_checkpoint ./pretrained_checkpoints/gpt2-medium-pytorch_model.bin \
    --platform local \
    --clip 0.0 \
    --lr 0.0002 \
    --weight_decay 0.01 \
    --correct_bias \
    --adam_beta2 0.999 \
    --scheduler linear \
    --warmup_step 500 \
    --max_epoch 5 \
    --save_interval 1000 \
    --lora_dim 4 \
    --lora_alpha 32 \
    --lora_dropout 0.1 \
    --label_smooth 0.1 \
    --work_dir ./trained_models/GPT2_M/e2e \
    --random_seed 110
```

---

## Project Structure

```
workflow-microsoft-lora-gpt2-nlg-finetuning/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Default hyperparameters (E2E, GPT-2 Medium)
├── src/
│   ├── data/
│   │   ├── dataset.py            # FT_Dataset: loads BPE-encoded JSONL data
│   │   ├── encoder.py            # GPT-2 BPE tokenizer (encode/decode)
│   │   └── format_converters.py  # Raw data → JSONL converters (E2E, DART, WebNLG)
│   ├── models/
│   │   └── gpt2.py               # GPT-2 with LoRA in attention (Q, V projections)
│   ├── training/
│   │   ├── optimizer.py          # AdamW optimizer and LR schedulers
│   │   └── distributed.py        # Multi-GPU distributed training utilities
│   ├── generation/
│   │   ├── beam_search.py        # Beam search with length/repetition penalty
│   │   └── decode.py             # BPE detokenization and reference formatting
│   ├── evaluation/
│   │   └── eval_metrics.py       # BLEU, METEOR, TER evaluation
│   └── utils/
│       └── exp_utils.py          # Experiment directory management
├── scripts/
│   ├── train.py                  # Training entry point
│   ├── generate.py               # Beam search generation entry point
│   ├── decode.py                 # Text decoding entry point
│   ├── encode_data.py            # BPE encoding entry point
│   ├── prepare_data.sh           # Full data preparation pipeline
│   └── download_checkpoints.sh   # Download pretrained GPT-2 weights
├── vocab/                        # GPT-2 BPE vocabulary (encoder.json + vocab.bpe)
└── .gitignore
```

**Why this structure?** This is an ML training workflow with distinct data processing, model, training, generation, and evaluation stages. Each stage maps to a subdirectory under `src/`, with `scripts/` providing CLI entry points. This separation makes it straightforward to modify any individual stage (e.g., swap the model, change the data format, or add new evaluation metrics) without touching the rest of the pipeline.

---

## Configuration

Default hyperparameters are in `config/default.yaml`. All values can be overridden via command-line arguments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_card` | GPT-2 size: `gpt2.sm`, `gpt2.md`, `gpt2.lg` | `gpt2.md` |
| `--lora_dim` | LoRA rank (r). Higher = more capacity, more params | `4` |
| `--lora_alpha` | LoRA scaling factor | `32` |
| `--lora_dropout` | Dropout on LoRA input | `0.1` |
| `--lr` | Learning rate | `0.0002` |
| `--max_epoch` | Training epochs | `5` |
| `--label_smooth` | Label smoothing coefficient | `0.1` |
| `--beam` | Beam search width | `10` |
| `--length_penalty` | Beam search length penalty | `0.8` |
| `--no_repeat_ngram_size` | N-gram repetition blocking | `4` |

---

## Detailed Usage

### Step-by-Step Guide

The full pipeline consists of 7 steps:

#### 1. Environment Setup

Install dependencies and download pretrained GPT-2 weights:

```bash
pip install -r requirements.txt
bash scripts/download_checkpoints.sh
```

#### 2. Dataset Preparation

Convert raw datasets to BPE-encoded JSONL format:

```bash
# All datasets at once
bash scripts/prepare_data.sh

# Or individually:
python scripts/encode_data.py \
    --input data/e2e/train_formatted.jsonl \
    --vocab vocab \
    --output data/e2e/train.jsonl \
    --add_bos --add_eos
```

#### 3. Training

Train GPT-2 with LoRA. See the Quick Start section above for the full command. Key points:
- LoRA is applied to Q and V projections in attention via `lora.MergedLinear`
- Only LoRA parameters (lora_A, lora_B matrices) are trained
- Checkpoints save only LoRA weights (~1.5MB each)

#### 4. Beam Search Generation

Generate text from the trained model:

```bash
python -m torch.distributed.launch --nproc_per_node=1 scripts/generate.py \
    --data ./data/e2e/test.jsonl \
    --batch_size 1 \
    --seq_len 512 \
    --eval_len 64 \
    --model_card gpt2.md \
    --init_checkpoint ./trained_models/GPT2_M/e2e/model.26289.pt \
    --platform local \
    --lora_dim 4 \
    --lora_alpha 32 \
    --beam 10 \
    --length_penalty 0.8 \
    --no_repeat_ngram_size 4 \
    --repetition_penalty 1.0 \
    --eos_token_id 628 \
    --work_dir ./trained_models/GPT2_M/e2e \
    --output_file predict.jsonl
```

#### 5. Text Decoding

Convert token IDs back to text:

```bash
python scripts/decode.py \
    --vocab ./vocab \
    --sample_file ./trained_models/GPT2_M/e2e/predict.jsonl \
    --input_file ./data/e2e/test_formatted.jsonl \
    --output_ref_file e2e_ref.txt \
    --output_pred_file e2e_pred.txt
```

#### 6. Evaluation

For E2E, use the e2e-metrics package:

```bash
python eval/e2e/measure_scores.py e2e_ref.txt e2e_pred.txt -p
```

For WebNLG/DART, use the GenerationEval script:

```bash
python eval/GenerationEval/eval.py \
    -R data/references_webnlg/reference \
    -H data/hypothesis_webnlg \
    -nr 6 -m bleu,meteor,ter
```

### Supported Datasets

| Dataset | Description | # References | Metrics |
|---------|------------|-------------|---------|
| **E2E** | Restaurant descriptions from MR attributes | 4 | BLEU, NIST, METEOR, ROUGE-L, CIDEr |
| **WebNLG** | Text from RDF triples (DBpedia) | 6 | BLEU, METEOR, TER |
| **DART** | Text from heterogeneous data tables/triples | 6 | BLEU, METEOR, TER |

---

## References

- **LoRA Paper:** [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (Hu et al., 2021)
- **Source Repository:** [microsoft/LoRA](https://github.com/microsoft/LoRA)
- **GPT-2 Paper:** [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (Radford et al., 2019)
- **E2E Dataset:** [E2E NLG Challenge](http://www.macs.hw.ac.uk/InteractionLab/E2E/)
- **WebNLG Dataset:** [WebNLG Challenge 2017](https://webnlg-challenge.loria.fr/)
- **DART Dataset:** [DART: Open-Domain Structured Data Record to Text Generation](https://github.com/Yale-LILY/dart)

---

## License

This project is based on [microsoft/LoRA](https://github.com/microsoft/LoRA), licensed under the MIT License.
