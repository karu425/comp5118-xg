from xg_project.shots import count_defenders_in_goalpost_cone, goalkeeper_position


def test_cone_counts_only_eligible_opponents_between_the_shot_and_posts():
    def player(x, y, name="Center Back", teammate=False):
        return {"location": [x, y], "teammate": teammate, "position": {"name": name}}

    frame = [
        player(110, 40),
        player(118, 43),
        player(105, 42),  # inside the old lane, outside the cone
        player(98, 40),
        player(119, 40, "Goalkeeper"),
        player(119, 40, teammate=True),
    ]
    assert count_defenders_in_goalpost_cone(100, 40, frame) == 2
    assert goalkeeper_position(frame) == [119, 40]
    assert count_defenders_in_goalpost_cone(120, 40, frame) is None
    assert count_defenders_in_goalpost_cone(100, 40, None) is None
