import pickle
from pathlib import Path
import pandas as pd
import yaml

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor


def main():
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)["train"]

    X = pd.read_csv("data/split/X_train.csv")
    y = pd.read_csv("data/split/y_train.csv").squeeze()

    if params["model"] == "foret_aleatoire":
        model = RandomForestRegressor(random_state=params["seed"])
    else:
        model = LinearRegression()

    model.fit(X, y)

    Path("models").mkdir(exist_ok=True)
    with open("models/model.pkl", "wb") as f:
        pickle.dump(model, f)

    print(f"Modèle sauvegardé : {params['model']}")


if __name__ == "__main__":
    main()