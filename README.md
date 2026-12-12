# LLM Text Simplification (CLEF Shared Task)

Simplifying medical text (Cochrane abstracts) with small open-source LLMs. TUM practical course project for a CLEF shared task, in a team of 3. Each of us explored one approach (RAG, zero/few-shot prompting, fine-tuning) and we compared them together on a joint poster ([`docs/poster.pdf`](docs/poster.pdf)). **This repo contains my part: fine-tuning.**

## What I did
- **Model selection:** to pick a base model for fine-tuning, evaluated 8 small models zero-shot (Flan-T5 small/base/large, T5-small, SmolLM2-1.7B, Phi-3-mini, Qwen2.5-1.5B/3B) on 667 test sentences of the Cochrane-auto dataset
- **Fine-tuning:** LoRA fine-tuning of Qwen3.5-2B with several hyperparameter settings (learning rate, epochs, LoRA rank)
- **Evaluation pipeline:** SARI, BLEU and BERTScore
- **Infrastructure:** training and inference as Slurm jobs on a GPU cluster

## Results (test set, 667 sentences)

| Model | SARI (HF evaluate) | BLEU | BERTScore |
|---|---|---|---|
| Qwen3.5-2B (base) | 41.4 | 0.19 | 0.934 |
| **Qwen3.5-2B + LoRA (2 epochs, LR 5e-5)** | **47.3** | **0.29** | **0.938** |
| Flan-T5-large (best zero-shot baseline) | 46.8 | 0.26 | 0.914 |

Full numbers: [`results/summary.csv`](results/summary.csv) and [`results/final_summary.csv`](results/final_summary.csv).

## Poster
Our joint team poster, comparing all approaches. The numbers on the poster come from a separate evaluation run by a teammate, so they differ slightly from the ones above.

<a href="docs/poster.pdf"><img src="docs/poster.png" alt="Team poster: LLM-Based Rephrasing for Biomedical Text" width="700"></a>

## Data
The [Cochrane-auto](https://github.com/JanB100/cochrane-auto) dataset (Bakker & Kamps, 2024) is not included here. Download it from the original repository and place the CSV files in `data/`.

## Tech
Python · PyTorch · Hugging Face Transformers · PEFT (LoRA) · Accelerate · Slurm

## Project structure
```
src/evaluation/   model loading, inference, metrics
src/finetuning/   dataset building and LoRA training
results/          predictions and metric summaries
docs/             team poster, Slurm cheat sheet
run.sh, run_finetuning.sh, submit_jobs.sh   Slurm job scripts
```

## How to run
```bash
pip install -r requirements.txt
./submit_jobs.sh          # zero-shot evaluation as Slurm jobs
./run_finetuning.sh       # LoRA fine-tuning
```
See [`docs/slurm.md`](docs/slurm.md) for a quick Slurm reference.
