from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
import torch

def load_model(model_info):
    tokenizer = AutoTokenizer.from_pretrained(model_info["name"])

    if model_info["type"] == "seq2seq":
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_info["name"]
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_info["name"],
            torch_dtype=torch.float16,
            device_map="auto"
        )

    return tokenizer, model