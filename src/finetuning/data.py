from pathlib import Path
import pandas as pd
import ast

def load_data(data_path):
    full_path = data_path or "/dss/dsshome1/0A/go54qaw2/text-simplification-Nabil/data/cochraneauto_sents_train.csv"

    df = pd.read_csv(full_path)

    if "label" not in df.columns:
        raise ValueError("Dataset must contain 'label' column")

    df = df[df["label"] == "rephrase"]

    # keep only needed columns
    df = df[["complex", "simple"]]

    # convert string list → real list
    df["simple"] = df["simple"].apply(ast.literal_eval)

    # convert ["sentence"] → "sentence"
    df["simple"] = df["simple"].apply(lambda x: x[0].strip())

    # rename for training
    df = df.rename(columns={
        "complex": "source",
        "simple": "target"
    })

    return df


load_data("../../data/cochraneauto_sents_train.csv")