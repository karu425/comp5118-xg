
from xg_project.dataset import (
    CORE_FEATURES,
    PASSING_FEATURES,
    FREEZE_FRAME_FEATURES,
    EXCLUDED_FROM_FEATURES,
)


def test_feature_sets_do_not_contain_leakage():
    """Ensure known target and evaluation columns stay out of inputs."""

    selected_features = (
        CORE_FEATURES
        + PASSING_FEATURES
        + FREEZE_FRAME_FEATURES
    )

    forbidden = set(EXCLUDED_FROM_FEATURES)

    assert not (set(selected_features) & forbidden)

    assert len(selected_features) == len(set(selected_features))
