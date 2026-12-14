import json
import math
from pathlib import Path


def calculate_shot_geometry(x, y):
    """Calculate distance and opening angle to the attacking goal.
    Distance is in StatsBomb coordinate units.
    Angle is in degrees.
    """
    goal_x = 120.0
    goal_y = 40.0
    upper_post_y = 36.0
    lower_post_y = 44.0

    dx = goal_x - x
    dy = goal_y - y

    distance = math.hypot(dx, dy)

    angle_upper = math.atan2(upper_post_y - y, dx)
    angle_lower = math.atan2(lower_post_y - y, dx)

    angle = math.degrees(abs(angle_lower - angle_upper))

    return distance, angle


def calculate_nearest_defender_distance(x, y, freeze_frame):
    """Distance to the nearest visible opposing outfield player.

    Returns None when no usable opponent positions are available.
    """
    if not freeze_frame:
        return None

    distances = []

    for player in freeze_frame:
        # Skip teammates.
        if player.get("teammate") is not False:
            continue

        # Exclude the opposing goalkeeper.
        position = player.get("position", {}).get("name")
        if position == "Goalkeeper":
            continue

        location = player.get("location")

        if not location or len(location) < 2:
            continue

        player_x, player_y = location[:2]

        distance = math.hypot(player_x - x, player_y - y)
        distances.append(distance)

    return min(distances) if distances else None


def count_nearby_defenders(x, y, freeze_frame, radius=10.0):
    """Count visible opposing outfield players near the shooter.

    Returns None if the freeze frame is missing.
    """
    if not freeze_frame:
        return None

    count = 0

    for player in freeze_frame:
        if player.get("teammate") is not False:
            continue

        if player.get("position", {}).get("name") == "Goalkeeper":
            continue

        location = player.get("location")
        if not location or len(location) < 2:
            continue

        player_x, player_y = location[:2]
        distance = math.hypot(player_x - x, player_y - y)

        if distance <= radius:
            count += 1

    return count


def goalkeeper_position(freeze_frame):
    """Return the recorded opposing goalkeeper's position, if available."""
    for player in freeze_frame or ():
        if player.get("teammate") is False and player.get("position", {}).get("name") == "Goalkeeper":
            location = player.get("location")
            if location and len(location) >= 2:
                return location[:2]
    return None


def calculate_goalkeeper_distance(freeze_frame):
    position = goalkeeper_position(freeze_frame)
    return math.hypot(120 - position[0], 40 - position[1]) if position is not None else None


def count_defenders_in_goalpost_cone(x, y, freeze_frame):
    """Count recorded opponents in the triangle joining the shot and posts."""
    if not freeze_frame or x >= 120:
        return None
    count = 0
    for player in freeze_frame:
        location = player.get("location")
        if (player.get("teammate") is not False
                or player.get("position", {}).get("name") == "Goalkeeper"
                or not location or len(location) < 2):
            continue
        px, py = location[:2]
        if x < px <= 120:
            fraction = (px - x) / (120 - x)
            low = y + fraction * (36 - y)
            high = y + fraction * (44 - y)
            count += low <= py <= high
    return count


def count_defenders_in_shooting_lane(
    x, y, freeze_frame, lane_width=2.0
):
    """Count opposing outfield players near the shot-to-goal line.

    lane_width is the maximum perpendicular distance from
    the line, in StatsBomb coordinate units.

    Returns None when the freeze frame is unavailable.
    """
    if not freeze_frame:
        return None

    goal_x = 120.0
    goal_y = 40.0

    dx = goal_x - x
    dy = goal_y - y

    line_length_squared = dx**2 + dy**2

    if line_length_squared == 0:
        return None

    count = 0

    for player in freeze_frame:
        if player.get("teammate") is not False:
            continue

        if player.get("position", {}).get("name") == "Goalkeeper":
            continue

        location = player.get("location")

        if not location or len(location) < 2:
            continue

        player_x, player_y = location[:2]

        # Position of the player along the shot-to-goal line.
        t = (
            (player_x - x) * dx +
            (player_y - y) * dy
        ) / line_length_squared

        # Only consider players between shooter and goal.
        if not 0 < t < 1:
            continue

        # Closest point on the shot-to-goal line.
        closest_x = x + t * dx
        closest_y = y + t * dy

        distance_to_line = math.hypot(
            player_x - closest_x,
            player_y - closest_y
        )

        if distance_to_line <= lane_width:
            count += 1

    return count


def timestamp_to_seconds(timestamp):
    """Convert a StatsBomb timestamp into seconds."""

    if timestamp is None:
        return None

    hours, minutes, seconds = timestamp.split(":")

    return (
        int(hours) * 3600
        + int(minutes) * 60
        + float(seconds)
    )


def extract_shots(event_file):
    """Extract basic shot records from one StatsBomb event file."""

    with Path(event_file).open("r", encoding="utf-8") as file:
        events = json.load(file)
        pass_lookup = {
            event["id"]: event
            for event in events
            if event.get("type", {}).get("name") == "Pass"
        }

    shots = []

    for event in events:
        if event.get("type", {}).get("name") != "Shot":
            continue

        shot = event.get("shot", {})

        # Exclude penalty kicks and penalty shootouts.
        if shot.get("type", {}).get("name") == "Penalty":
            continue

        if event.get("period") == 5:
            continue

        outcome = shot.get("outcome", {}).get("name")

        x, y = event["location"][:2]
        distance, angle = calculate_shot_geometry(x, y)

        freeze_frame = shot.get("freeze_frame")

        nearest_defender_distance = calculate_nearest_defender_distance(
            x, y, freeze_frame
        )

        nearby_defenders = count_nearby_defenders(x, y, freeze_frame)

        keeper = goalkeeper_position(freeze_frame)
        keeper_depth = 120 - keeper[0] if keeper is not None else None
        keeper_offset = abs(keeper[1] - 40) if keeper is not None else None
        goalkeeper_distance = math.hypot(keeper_depth, keeper_offset) if keeper is not None else None

        shooting_lane_defenders = count_defenders_in_shooting_lane(
            x, y, freeze_frame
        )

        # Find the pass associated with this shot.
        key_pass_id = shot.get("key_pass_id")
        pass_event = pass_lookup.get(key_pass_id)

        if pass_event is not None:
            pass_data = pass_event.get("pass", {})

            # Existing passing features.
            pass_height = pass_data.get("height", {}).get("name")
            pass_cross = pass_data.get("cross", False)

            # New passing features.
            pass_cutback = pass_data.get("cut_back", False)
            pass_through_ball = pass_data.get("through_ball", False)

            end_location = pass_data.get("end_location")

            if end_location and len(end_location) >= 2:
                pass_end_x, pass_end_y = end_location[:2]
            else:
                pass_end_x = None
                pass_end_y = None

            # Calculate time from pass completion to shot.
            pass_time = timestamp_to_seconds(
                pass_event.get("timestamp")
            )

            shot_time = timestamp_to_seconds(
                event.get("timestamp")
            )

            duration = pass_event.get("duration")

            pass_to_shot_seconds = None

            if (
                pass_time is not None
                and shot_time is not None
                and duration is not None
                and pass_event.get("period") == event.get("period")
            ):
                elapsed = shot_time - (pass_time + duration)

                # Allow small timestamp/duration inconsistencies.
                TIMING_TOLERANCE = 0.1

                if elapsed >= 0:
                    pass_to_shot_seconds = elapsed
                elif elapsed >= -TIMING_TOLERANCE:
                    pass_to_shot_seconds = 0.0
                else:
                    pass_to_shot_seconds = None


        else:
            pass_height = None
            pass_cross = None
            pass_cutback = None
            pass_through_ball = None
            pass_end_x = None
            pass_end_y = None
            pass_to_shot_seconds = None


        shots.append({
            "shot_id": event["id"],
            "match_id": Path(event_file).stem,
            "team": event.get("team", {}).get("name"),
            "player": event.get("player", {}).get("name"),
            "x": event["location"][0],
            "y": event["location"][1],
            "outcome": outcome,
            "goal": int(outcome == "Goal"),
            "statsbomb_xg": shot.get("statsbomb_xg"),
            "distance": distance,
            "angle": angle,
            "key_pass_id": key_pass_id,
            "pass_height": pass_height,
            "pass_cross": pass_cross,
            "pass_cutback": pass_cutback,
            "pass_through_ball": pass_through_ball,
            "pass_end_x": pass_end_x,
            "pass_end_y": pass_end_y,
            "pass_to_shot_seconds": pass_to_shot_seconds,
            "has_freeze_frame": bool(freeze_frame),
            "nearest_defender_distance": nearest_defender_distance,
            "nearby_defenders": nearby_defenders,
            "goalkeeper_distance": goalkeeper_distance,
            "shooting_lane_defenders": shooting_lane_defenders,
            "goalkeeper_depth": keeper_depth,
            "goalkeeper_lateral_offset": keeper_offset,
            "goalpost_cone_defenders": count_defenders_in_goalpost_cone(x, y, freeze_frame),

            "body_part": shot.get("body_part", {}).get("name"),
            "shot_type": shot.get("type", {}).get("name"),
            "technique": shot.get("technique", {}).get("name"),
            "first_time": shot.get("first_time", False),
            "play_pattern": event.get("play_pattern", {}).get("name"),
            "under_pressure": event.get("under_pressure", False),
        })

    return shots
