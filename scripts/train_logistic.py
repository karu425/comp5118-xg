from pathlib import Path

import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from xg_project.logistic_model import build_logistic_model
from xg_project.dataset import (
    CORE_FEATURES,
    PASSING_FEATURES,
    FREEZE_FRAME_FEATURES,
)

DATA_DIR = Path("data/processed")


def train_and_evaluate(name, features, train, test,use_passing=False, use_freeze_frame=False):    
    """Train one Logistic Regression model and evaluate predictions."""

    X_train = train[features]
    y_train = train["goal"]

    X_test = test[features]
    y_test = test["goal"]

    model = build_logistic_model(use_passing=use_passing, use_freeze_frame=use_freeze_frame)
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    brier = brier_score_loss(y_test, probabilities)
    loss = log_loss(y_test, probabilities)
    auc = roc_auc_score(y_test, probabilities)

    print(f"\n===== {name} =====")
    print("Training shots:", len(X_train))
    print("Test shots:", len(X_test))
    print(f"Brier score: {brier:.5f}")
    print(f"Log loss: {loss:.5f}")
    print(f"ROC-AUC: {auc:.5f}")

    return model


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "internal_test.csv")

    train_and_evaluate(
        "LR-1: Core",
        CORE_FEATURES,
        train,
        test,
    )

    train_and_evaluate(
        "LR-2: Core + Passing",
        CORE_FEATURES + PASSING_FEATURES,
        train,
        test,
        use_passing=True,
    )


    train_and_evaluate(
        "LR-3: Core + Passing + Freeze Frame",
        CORE_FEATURES + PASSING_FEATURES + FREEZE_FRAME_FEATURES,
        train,
        test,
        use_passing=True,
        use_freeze_frame=True,
    )


if __name__ == "__main__":
    main()
