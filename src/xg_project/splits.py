import random


def split_match_ids(match_ids, seed=42):
    """Split match IDs into 60/20/20 partitions.

    A fixed seed ensures reproducible splits.
    """
    ids = list(match_ids)

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate match IDs are not allowed.")

    rng = random.Random(seed)
    rng.shuffle(ids)

    total = len(ids)

    train_end = int(total * 0.60)
    calibration_end = int(total * 0.80)

    train_ids = ids[:train_end]
    calibration_ids = ids[train_end:calibration_end]
    test_ids = ids[calibration_end:]

    return train_ids, calibration_ids, test_ids
