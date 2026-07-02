import pandas as pd
from pathlib import Path

path = "../../results/final_predictions/qwen3.5-lora-3epoch-LR0.0002-bs4-gradacc4-maxlen512_predictions.csv"

df1 = pd.read_csv("../../data/cochraneauto_sents_test.csv")
df2 = pd.read_csv(path)

merged = df1.merge(
    df2,
    on=["pair_id", "para_id", "sent_id"],
    how="inner"   # only matching rows
)

merged = merged[["pair_id", "para_id", "sent_id", "complex", "prediction", "simple"]]

merged.to_csv(f"../../results/final_predictions/merged/{Path(path).name}", index=False)