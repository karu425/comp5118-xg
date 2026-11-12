import pytest

from xg_project.splits import split_match_ids


def test_split_sizes_and_no_overlap():
    match_ids = list(range(380))

    train, calibration, test = split_match_ids(match_ids)

    assert len(train) == 228
    assert len(calibration) == 76
    assert len(test) == 76

    assert not (set(train) & set(calibration))
    assert not (set(train) & set(test))
    assert not (set(calibration) & set(test))

    assert set(train + calibration + test) == set(match_ids)


def test_split_is_reproducible():
    match_ids = list(range(380))

    first = split_match_ids(match_ids, seed=42)
    second = split_match_ids(match_ids, seed=42)

    assert first == second


def test_duplicate_match_ids_rejected():
    with pytest.raises(ValueError):
        split_match_ids([100, 200, 100])
