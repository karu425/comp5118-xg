from pathlib import Path

import pandas as pd

from xg_project.logistic_model import build_logistic_model
from xg_project.preprocessing import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)


DATA_DIR = Path("data/processed")


def main():
    # Load the training and internal test datasets.
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "internal_test.csv")

    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    X_train = train[features]
    y_train = train["goal"]

    X_test = test[features]
    y_test = test["goal"]

    print("Training shots:", len(X_train))
    print("Internal test shots:", len(X_test))

    # Create and train the pipeline.
    model = build_logistic_model()
    model.fit(X_train, y_train)

    # Predict goal probabilities on held-out shots.
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\nFirst 10 predicted xG values:")
    for probability in probabilities[:10]:
        print(f"{probability:.4f}")

    print("\nActual goals in internal test:", int(y_test.sum()))
    print("Average predicted xG:", round(probabilities.mean(), 4))


if __name__ == "__main__":
    main()
