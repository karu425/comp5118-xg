from pathlib import Path

import pandas as pd

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
)

from xg_project.dataset import (
    CORE_FEATURES,
    PASSING_FEATURES,
    FREEZE_FRAME_FEATURES,
)
from xg_project.logistic_model import build_logistic_model


DATA_DIR = Path("data/processed")


def tune_model(name, features, train, use_passing=False, use_freeze_frame=False):
    """Tune Logistic Regression using match-grouped cross-validation."""

    X = train[features]
    y = train["goal"]
    groups = train["match_id"]

    model = build_logistic_model(
        use_passing=use_passing,
        use_freeze_frame=use_freeze_frame,
    )

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    search = GridSearchCV(
        estimator=model,
        param_grid={
            "classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0]
        },
        scoring="neg_log_loss",
        cv=cv,
        refit=True,
        n_jobs=-1,
    )

    search.fit(X, y, groups=groups)

    print(f"\n===== {name} =====")
    print("Best C:", search.best_params_["classifier__C"])
    print("Cross-validation log loss:", round(-search.best_score_, 5))

    return search.best_estimator_


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")

    tune_model(
        "LR-1: Core",
        CORE_FEATURES,
        train,
    )

    tune_model(
        "LR-2: Core + Passing",
        CORE_FEATURES + PASSING_FEATURES,
        train,
        use_passing=True,
    )

    tune_model(
        "LR-3: Core + Passing + Freeze Frame",
        CORE_FEATURES + PASSING_FEATURES + FREEZE_FRAME_FEATURES,
        train,
        use_passing=True,
        use_freeze_frame=True,
    )


if __name__ == "__main__":
    main()
