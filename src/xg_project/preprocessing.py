from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from xg_project.dataset import CORE_FEATURES, FREEZE_FRAME_FEATURES, PASSING_FEATURES


CATEGORICAL_FEATURES = {
    "body_part", "shot_type", "technique", "play_pattern", "first_time",
    "under_pressure", "pass_height", "pass_cross", "pass_cutback", "pass_through_ball",
}


def normalize_categories(frame):
    """Keep an absent key pass distinct from a linked pass with false flags."""
    return frame.astype("string").fillna("Missing").astype(object)


def build_preprocessor(use_passing=False, use_freeze_frame=False, spatial_features=FREEZE_FRAME_FEATURES):
    features = list(CORE_FEATURES)
    if use_passing:
        features.extend(PASSING_FEATURES)
    if use_freeze_frame:
        features.extend(spatial_features)

    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("normalize", FunctionTransformer(normalize_categories)),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, [f for f in features if f not in CATEGORICAL_FEATURES]),
        ("categorical", categorical, [f for f in features if f in CATEGORICAL_FEATURES]),
    ])


def build_core_preprocessor():
    return build_preprocessor()


def build_passing_preprocessor():
    return build_preprocessor(use_passing=True)


def build_full_preprocessor():
    return build_preprocessor(use_passing=True, use_freeze_frame=True)
