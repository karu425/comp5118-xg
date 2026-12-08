from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xg_project.dataset import (
    CORE_FEATURES,
    PASSING_FEATURES,
)

NUMERIC_FEATURES = [
    "distance",
    "angle",
]

CATEGORICAL_FEATURES = [
    "body_part",
    "shot_type",
    "technique",
    "play_pattern",
    "first_time",
    "under_pressure",
]


def build_core_preprocessor():
    """Build preprocessing for the core xG model."""

    # Handle numerical features.
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Handle categorical features.
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    # Combine both pipelines.
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    return preprocessor


def build_passing_preprocessor():
    """Preprocessing for core shot features plus passing context."""

    numeric_features = [
        "distance",
        "angle",
        "pass_end_x",
        "pass_end_y",
        "pass_to_shot_seconds",
    ]

    categorical_features = [
        "body_part",
        "shot_type",
        "technique",
        "play_pattern",
        "first_time",
        "under_pressure",
        "pass_height",
        "pass_cross",
        "pass_cutback",
        "pass_through_ball",
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="Missing"
        )),
        ("to_string", FunctionTransformer(
            lambda x: x.astype(str)
        )),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])


def build_full_preprocessor():
    """Preprocess core, passing, and freeze-frame features."""

    numeric_features = [
        "distance",
        "angle",
        "pass_end_x",
        "pass_end_y",
        "pass_to_shot_seconds",
        "nearest_defender_distance",
        "nearby_defenders",
        "goalkeeper_distance",
        "shooting_lane_defenders",
    ]

    categorical_features = [
        "body_part",
        "shot_type",
        "technique",
        "play_pattern",
        "first_time",
        "under_pressure",
        "pass_height",
        "pass_cross",
        "pass_cutback",
        "pass_through_ball",
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="Missing"
        )),
        ("to_string", FunctionTransformer(
            lambda x: x.astype(str)
        )),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

