import numpy as np
import ast 
from evaluate import load
from bert_score import score as bert_score
from easse.sari import corpus_sari
from inference import simplify
import os
from datetime import datetime
import pandas as pd
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

sari = load("sari")
bleu = load("bleu")

def evaluate_model(tokenizer, model, model_name, model_type, df, device="cpu", max_samples=None):
    
    model.eval()

    if max_samples:
        df = df.head(max_samples)

    predictions = []
    prediction_rows = []
    references = []
    sources = []

    start_time = time.time()
    

    for i in range(len(df)): 
        row = df.iloc[i]
        input_sentence = row["complex"]

        raw_ref = ast.literal_eval(row["simple"])
        if isinstance(raw_ref, list):
            reference = raw_ref[0] if len(raw_ref) > 0 else None
        else:
            reference = raw_ref

        if not reference:
            continue

        output = simplify(input_sentence, tokenizer, model, model_type)

        sources.append(input_sentence)
        predictions.append(output)
        references.append(reference)

        prediction_rows.append({
            "pair_id": row["pair_id"],
            "para_id": row["para_id"],
            "sent_id": row["sent_id"],
            "prediction": output
        })

    predictions_dir = os.path.join(BASE_DIR, "results", "final_predictions")
    os.makedirs(predictions_dir, exist_ok=True)

    safe_model_name = model_name.replace("/", "_")

    predictions_csv = os.path.join(
        predictions_dir,
        f"{safe_model_name}_predictions.csv"
    )

    pd.DataFrame(prediction_rows).to_csv(
        predictions_csv,
        index=False
    )

    print(f"Predictions saved to: {predictions_csv}")


    # -------------------------
    # SARI 
    # -------------------------
    sari_result = sari.compute(
        predictions=predictions,
        sources=sources,
        references=[[r] for r in references]
    )
    sari_score = sari_result["sari"]
    
    # -------------------------
    # EASSE
    # -------------------------
    sari_easse_score = corpus_sari(
        orig_sents=sources, 
        sys_sents=predictions, 
        refs_sents=[references]  
    )

    # -------------------------
    # BLEU 
    # -------------------------
    bleu_result = bleu.compute(
        predictions=predictions,
        references=[[r] for r in references]
    )
    bleu_score = bleu_result["bleu"]

    # -------------------------
    # BERTScore 
    # -------------------------
    P, R, F1 = bert_score(
        predictions,
        references,
        lang="en",
        model_type="distilroberta-base",
        device=device
    )

    results = {
        "sari": float(sari_score),
        "sari_easse": float(sari_easse_score),
        "bleu": float(bleu_score),
        "bertscore": float(F1.mean().item())
    }

    num_samples = len(predictions)
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    print("\n===== FINAL RESULTS =====")
    print(results)
    print(f"Samples evaluated: {num_samples}")
    print(f"Elapsed time: {elapsed_time:.2f} seconds")

    # -------------------------
    # SAVE RESULTS
    # -------------------------
    os.makedirs(os.path.join(BASE_DIR, "results"), exist_ok=True)

    row = {
        "model": model_name,
        "sari": results["sari"],
        "sari_easse": results["sari_easse"],
        "bleu": results["bleu"],
        "bertscore": results["bertscore"],
        "num_samples": len(df),
        "timestamp": datetime.now().isoformat()
    }

    csv_path = os.path.join(BASE_DIR, "results", "final_summary.csv")

    if os.path.exists(csv_path):
        df_summary = pd.read_csv(csv_path)
        df_summary = pd.concat([df_summary, pd.DataFrame([row])], ignore_index=True)
    else:
        df_summary = pd.DataFrame([row])

    df_summary.to_csv(csv_path, index=False)

    return results