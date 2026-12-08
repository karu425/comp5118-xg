from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from xg_project.preprocessing import (
    build_core_preprocessor,
    build_passing_preprocessor,
    build_full_preprocessor,
)


def build_logistic_model(
    use_passing=False,
    use_freeze_frame=False,
    C=1.0,
):
    """Create a configurable Logistic Regression xG model."""

    if use_freeze_frame:
        preprocessor = build_full_preprocessor()
    elif use_passing:
        preprocessor = build_passing_preprocessor()
    else:
        preprocessor = build_core_preprocessor()

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            C=C,
            max_iter=2000,
            random_state=42,
        )),
    ])
