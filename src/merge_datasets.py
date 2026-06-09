import pandas as pd

df1 = pd.read_csv("../data/cochraneauto_sents_test.csv")
df2 = pd.read_csv("../results/predictions/microsoft_Phi-3-mini-4k-instruct_predictions.csv")

merged = df1.merge(
    df2,
    on=["pair_id", "para_id", "sent_id"],
    how="inner"   # only matching rows
)

merged = merged[["pair_id", "para_id", "sent_id", "complex", "prediction", "simple"]]

merged.to_csv("../results/predictions/microsoft_Phi-3-mini-4k-instruct-merged.csv", index=False)