import sys
import torch
import os

from load_model import load_model
from config import models
from eval_model import evaluate_model
import pandas as pd
from transformers import logging
import time

logging.set_verbosity_error()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def main(model_name, adapter_path=None):
    start_time = time.time()
    model_info = next((m for m in models if m["name"] == model_name), None)

    if model_info is None:
        raise ValueError(f"Model not found: {model_name}")
    
    print("Model type:", model_info["type"])

    print(f"\n🚀 Loading model: {model_name}, from type: {model_info['type']}")
    
    print(f"Adapter path: {adapter_path}" if adapter_path else "No adapter path provided.")

    tokenizer, model = load_model(model_info, adapter_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval()

    print(f"📊 Evaluating on device: {device}")

    # load dataset
    df = pd.read_csv(os.path.join(BASE_DIR, "data", "cochraneauto_sents_test.csv"))
    df = df[df["label"] == "rephrase"]

    # run evaluation
    with torch.no_grad():
        results = evaluate_model(
            tokenizer,
            model,
            os.path.abspath(adapter_path) if adapter_path else model_name,
            model_info["type"],
            df,
            device=device
        )
        eval_time = time.time() - start_time
        print(f"⏱️ Evaluation time: {eval_time:.2f} seconds")

    #print("\n✅ EVALUATION DONE:", results)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise ValueError("Usage: python run_model.py <model_name> [<adapter_path>]")
    model_name = sys.argv[1]
    adapter_path = sys.argv[2] if len(sys.argv) > 2 else None
    main(model_name, adapter_path)