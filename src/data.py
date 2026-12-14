import pandas as pd
from config import TARGET_SOURCE, RISK_TAGS

def load_dataset(path):
    df = pd.read_csv(path)
    required = [TARGET_SOURCE]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required target column(s): {missing}")
    df = df.drop_duplicates().copy()
    tags = df[TARGET_SOURCE].fillna("").astype(str).str.split("|")
    for tag in RISK_TAGS:
        df[tag] = tags.apply(lambda values: int(tag in [v.strip() for v in values]))
    return df
