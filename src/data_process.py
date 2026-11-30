from pathlib import Path
import pandas as pd
import yaml

def load_params(path="params.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)

def process(df, threshold):
    df = df.fillna(df.median(numeric_only=True))
    corr = df.corr(numeric_only=True)["SalePrice"].abs()
    keep = corr[corr > threshold].index
    return df[keep]

def main():
    params = load_params()
    df = pd.read_csv("data/raw/data.csv")
    out = process(df, params["process"]["corr_threshold"])
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    out.to_csv("data/processed/dataset.csv", index=False)
    print(f"{out.shape[0]} lignes, {out.shape[1]} colonnes gardées")
if __name__ == "__main__":
    main()