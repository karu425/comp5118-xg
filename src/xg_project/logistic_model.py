from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from xg_project.dataset import FREEZE_FRAME_FEATURES
from xg_project.preprocessing import build_preprocessor


def build_logistic_model(
    use_passing=False,
    use_freeze_frame=False,
    C=1.0,
    spatial_features=FREEZE_FRAME_FEATURES,
):
    """Create a configurable Logistic Regression xG model."""

    return Pipeline([
        ("preprocessor", build_preprocessor(use_passing, use_freeze_frame, spatial_features)),
        ("classifier", LogisticRegression(
            C=C,
            max_iter=2000,
            random_state=42,
        )),
    ])
