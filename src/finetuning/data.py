import pandas as pd
import ast

def load_data(data_path):
    full_path = data_path or "/dss/dsshome1/0A/go54qaw2/text-simplification-Nabil/data/cochraneauto_sents_train.csv"

    df = pd.read_csv(full_path)

    if "label" not in df.columns:
        raise ValueError("Dataset must contain 'label' column")

    df = df[df["label"] == "rephrase"]

    df = df[["complex", "simple"]].copy()

    def safe_parse(x):
        if isinstance(x, str):
            try:
                x = ast.literal_eval(x)
            except:
                return x  # already a string
        if isinstance(x, list):
            return x[0].strip()
        return str(x).strip()

    df["simple"] = df["simple"].apply(safe_parse)

    df = df.rename(columns={
        "complex": "source",
        "simple": "target"
    })

    df["source"] = df["source"].astype(str)
    df["target"] = df["target"].astype(str)

    return df