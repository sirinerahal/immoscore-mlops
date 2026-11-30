import pickle
from pathlib import Path
import pandas as pd
from sklearn.linear_model import LinearRegression  # remplace par TON modèle

def main():
    X = pd.read_csv("data/split/X_train.csv")
    y = pd.read_csv("data/split/y_train.csv").squeeze()
    model = LinearRegression()
    model.fit(X, y)
    Path("models").mkdir(exist_ok=True)
    with open("models/model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("modèle sauvegardé dans models/model.pkl")

if __name__ == "__main__":
    main()