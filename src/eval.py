
import json
import pickle
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import mlflow
import mlflow.sklearn

from sklearn.metrics import mean_squared_error, r2_score


def metrics(model, X, y):
    pred = model.predict(X)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "r2": float(r2_score(y, pred))
    }


def main():
    with open("models/model.pkl", "rb") as f:
        model = pickle.load(f)

    res = {}

    for part in ["train", "test"]:
        X = pd.read_csv(f"data/split/X_{part}.csv")
        y = pd.read_csv(f"data/split/y_{part}.csv").squeeze()
        res[part] = metrics(model, X, y)

    Path("reports").mkdir(exist_ok=True)

    with open("reports/metrics.json", "w") as f:
        json.dump(res, f, indent=2)

    print(json.dumps(res, indent=2))

    # MLflow tracking
    with open("params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"]
    ).decode().strip()

    with mlflow.start_run():
        mlflow.log_params({
            **params["process"],
            **params["split"],
            **params["train"]
        })

        mlflow.log_metrics({
            "rmse_train": res["train"]["rmse"],
            "r2_train": res["train"]["r2"],
            "rmse_test": res["test"]["rmse"],
            "r2_test": res["test"]["r2"]
        })

        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        mlflow.set_tag("git_commit", sha)
        mlflow.log_artifact("dvc.lock")


if __name__ == "__main__":
    main()
