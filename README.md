# Attention patterns on long-context character-level language modeling

This repository has the code and results for a comparison of six attention patterns under the same model size, data, training budget and 6,144-character reach:

- full attention
- Transformer-XL (XL)
- sliding window (SW)
- sliding window with strided global positions
- a hybrid of full attention with SW
- a hybrid of full attention with XL

Each model is pretrained on enwik8 (the three base models also on text8). It is then evaluated on bits per character (BPC) and on a BABILong-style QA1 retrieval task, before and after fine-tuning.

## Setup

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). Pretraining at 6,144 characters needs a CUDA GPU, since the SW and XL kernels use FlexAttention.

```bash
uv sync
uv run python scripts/prepare_charlm.py enwik8 text8   # downloads to data/charlm/, standard 90M/5M/5M split
```

## Pretraining

There is one config per model in `configs/`. Command-line `key=value` arguments override the config.

```bash
uv run python scripts/train_lm.py configs/enwik8_full_r6144.yaml run.results_dir=results/final run.run_id=enwik8_full_r6144
```

| model | enwik8 config | text8 config |
|---|---|---|
| Full attention | `enwik8_full_r6144.yaml` | `text8_full_r6144.yaml` |
| Transformer-XL | `enwik8_xl_r6144.yaml` | `text8_xl_r6144.yaml` |
| Sliding window | `enwik8_sw_r6144.yaml` | `text8_sw_r6144.yaml` |
| Window + strided global | `enwik8_swg_r6144.yaml` | |
| Hybrid window | `enwik8_hyb_int_r6144.yaml` | |
| Hybrid XL | `enwik8_hyb_xl_int_r6144.yaml` | |

Each run writes `config.yaml`, `metrics.jsonl`, `summary.json` and the checkpoints `best.pt` and `last.pt` to `results/final/<run_id>/`.

## Evaluation

The commands below use the full attention run as an example. Each one writes its results to the run's `eval/` folder.

```bash
RUN=results/final/enwik8_full_r6144

# Bits per character on the validation and test sets, and BPC as the context is capped at each length
uv run python scripts/evaluate_lm.py $RUN/best.pt --split valid --stride 64
uv run python scripts/evaluate_lm.py $RUN/best.pt --split test --stride 64
uv run python scripts/evaluate_lm.py $RUN/best.pt --split test --stride 64 --contexts 256 512 1024 2048 4096 6144

# QA1 retrieval with zero-shot and few-shot prompts
uv run python scripts/evaluate_recall.py $RUN/best.pt configs/recall_enwik8.yaml
```

To fine-tune on the recall task and score the result:

```bash
# LoRA (writes adapter.pt)
uv run python scripts/finetune_recall.py configs/finetune_recall_enwik8.yaml \
    base_checkpoint=$RUN/best.pt run.run_id=enwik8_full_r6144_lora
uv run python scripts/evaluate_recall.py results/final/enwik8_full_r6144_lora/adapter.pt configs/recall_enwik8.yaml

# Full fine-tuning (writes finetuned.pt)
uv run python scripts/finetune_recall.py configs/finetune_recall_enwik8.yaml \
    base_checkpoint=$RUN/best.pt run.run_id=enwik8_full_r6144_full finetune.mode=full train.lr=1e-4
uv run python scripts/evaluate_recall.py results/final/enwik8_full_r6144_full/finetuned.pt configs/recall_enwik8.yaml
```

For the XL control run with gradients through the memory, add `model.memory_grad=true` to the full fine-tuning command. For text8, use `configs/finetune_recall_text8.yaml` and `configs/recall_text8.yaml`.

To benchmark forward throughput against input length:

```bash
uv run python scripts/benchmark.py configs/enwik8_full_r6144.yaml --forward-only \
    --lengths 512 1024 2048 4096 6144 8192 12288 16384 24576 32768 --chars-per-step 32768
```

## Folder structure

```
configs/            model, training, fine-tuning and recall-benchmark configs (YAML, with `extends:` inheritance)
scripts/
  prepare_charlm.py   download and split enwik8 / text8
  train_lm.py         pretrain a language model
  evaluate_lm.py      bits per character, optionally by context length
  evaluate_recall.py  QA1 recall benchmark
  finetune_recall.py  LoRA or full fine-tuning on the recall task
  benchmark.py        throughput and memory against input length
src/lcs/
  models/           Transformer, attention patterns, RoPE, LoRA
  data/             character-level data loading
  evaluation/       BPC and recall evaluation
  training/         training loop, LR schedule, checkpoints
  utils/            config, device, FLOPs estimates, logging
results/final/      results reported in the paper
  <run_id>/           config.yaml, metrics.jsonl, summary.json and eval/*.json for each run
  benchmarks/         forward throughput benchmarks
```

Checkpoints (`*.pt`) are not included because of their size.
