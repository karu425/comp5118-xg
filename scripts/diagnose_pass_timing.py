
import json
from collections import Counter
from pathlib import Path

from xg_project.dataset import load_match_ids
from xg_project.shots import timestamp_to_seconds


DATA_ROOT = Path(r"C:\statsbomb-data\data")


def diagnose_competition(name, competition_id, season_id):
    match_ids = load_match_ids(
        DATA_ROOT, competition_id, season_id
    )

    reasons = Counter()
    examples = []
    negative_times = []

    for match_id in match_ids:
        path = DATA_ROOT / "events" / f"{match_id}.json"

        with path.open(encoding="utf-8") as file:
            events = json.load(file)

        passes = {
            e["id"]: e
            for e in events
            if e.get("type", {}).get("name") == "Pass"
        }

        for event in events:
            if event.get("type", {}).get("name") != "Shot":
                continue

            shot = event.get("shot", {})

            if shot.get("type", {}).get("name") == "Penalty":
                continue

            if event.get("period") == 5:
                continue

            linked_pass = passes.get(shot.get("key_pass_id"))

            if linked_pass is None:
                continue

            pass_time = timestamp_to_seconds(
                linked_pass.get("timestamp")
            )
            shot_time = timestamp_to_seconds(
                event.get("timestamp")
            )
            duration = linked_pass.get("duration")

            reason = None
            elapsed = None

            if pass_time is None or shot_time is None:
                reason = "Missing timestamp"
            elif duration is None:
                reason = "Missing pass duration"
            elif linked_pass.get("period") != event.get("period"):
                reason = "Different match periods"
            else:
                elapsed = shot_time - (pass_time + duration)

                if elapsed < 0:
                    reason = "Negative elapsed time"
                    negative_times.append(elapsed)

            if reason is None:
                reasons["Valid"] += 1
            else:
                reasons[reason] += 1

                if len(examples) < 8:
                    examples.append(
                        (match_id, reason, elapsed)
                    )

    print(f"\n===== {name} =====")

    for reason, count in reasons.items():
        print(f"{reason}: {count}")

    print("\nExamples:")
    for match_id, reason, elapsed in examples:
        print(
            f"Match {match_id}: "
            f"{reason}, elapsed={elapsed}"
        )
    
    if negative_times:
        print("\nNegative timing analysis:")
        print("Most negative:", round(min(negative_times), 4))
        print("Closest to zero:", round(max(negative_times), 4))

        for threshold in [0.01, 0.05, 0.1, 0.5, 1.0]:
            count = sum(
                abs(value) <= threshold
                for value in negative_times
            )

            print(
                f"Within {threshold} seconds: "
                f"{count}/{len(negative_times)}"
            )



def main():
    diagnose_competition("Premier League", 2, 27)
    diagnose_competition("World Cup", 43, 106)


if __name__ == "__main__":
    main()
