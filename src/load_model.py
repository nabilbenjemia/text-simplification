from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM
)
import torch

def load_model(model_info):
    tokenizer = AutoTokenizer.from_pretrained(
        model_info["name"],
        trust_remote_code=True,
        use_fast=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if model_info["type"] == "seq2seq":
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_info["name"],
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_info["name"],
            torch_dtype=torch.bfloat16,
            device_map="auto",   # important for big models
            low_cpu_mem_usage=True,
            trust_remote_code=True
        )

    return tokenizer, model