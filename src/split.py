from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from data_process import load_params

def main():
    p = load_params()["split"]
    df = pd.read_csv("data/processed/dataset.csv")
    y = df["SalePrice"]
    X = df.drop(columns="SalePrice")
    bins = pd.qcut(y, q=p["n_bins"], labels=False)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=p["test_size"],
        random_state=p["seed"], stratify=bins)
    out = Path("data/split")
    out.mkdir(parents=True, exist_ok=True)
    for name, d in [("X_train", X_tr), ("X_test", X_te),
                    ("y_train", y_tr), ("y_test", y_te)]:
        d.to_csv(out / f"{name}.csv", index=False)
    print(f"train: {len(X_tr)} lignes, test: {len(X_te)} lignes")

if __name__ == "__main__":
    main()