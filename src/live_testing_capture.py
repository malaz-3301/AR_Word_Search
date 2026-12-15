
import csv
from datetime import datetime
from pathlib import Path

import cv2

from video_source import VideoSource


TEST_SCENARIOS = [
    {
        "key": "1",
        "id": "T01",
        "name": "baseline_front",
        "rotation": "approximately 0 degrees",
        "distance": "normal",
        "lighting": "uniform"
    },
    {
        "key": "2",
        "id": "T02",
        "name": "clockwise_10",
        "rotation": "approximately 10 degrees clockwise",
        "distance": "normal",
        "lighting": "uniform"
    },
    {
        "key": "3",
        "id": "T03",
        "name": "counterclockwise_10",
        "rotation": "approximately 10 degrees counterclockwise",
        "distance": "normal",
        "lighting": "uniform"
    },
    {
        "key": "4",
        "id": "T04",
        "name": "clockwise_20",
        "rotation": "approximately 20 degrees clockwise",
        "distance": "normal",
        "lighting": "uniform"
    },
    {
        "key": "5",
        "id": "T05",
        "name": "counterclockwise_20",
        "rotation": "approximately 20 degrees counterclockwise",
        "distance": "normal",
        "lighting": "uniform"
    },
    {
        "key": "6",
        "id": "T06",
        "name": "far_distance",
        "rotation": "approximately 0 degrees",
        "distance": "farther than baseline",
        "lighting": "uniform"
    },
    {
        "key": "7",
        "id": "T07",
        "name": "near_distance",
        "rotation": "approximately 0 degrees",
        "distance": "closer than baseline",
        "lighting": "uniform"
    },
    {
        "key": "8",
        "id": "T08",
        "name": "left_shadow",
        "rotation": "approximately 0 degrees",
        "distance": "normal",
        "lighting": "slight shadow from left"
    },
    {
        "key": "9",
        "id": "T09",
        "name": "right_shadow",
        "rotation": "approximately 0 degrees",
        "distance": "normal",
        "lighting": "slight shadow from right"
    },
    {
        "key": "0",
        "id": "T10",
        "name": "low_light",
        "rotation": "approximately 0 degrees",
        "distance": "normal",
        "lighting": "reduced ambient light"
    }
]


def run_live_testing_capture(
    project_root,
    camera_index=1,
    target_size=(1280, 720)
):
    """
    Capture a structured set of 10 live testing snapshots.

    Keys 1-9 and 0 capture scenarios T01-T10.
    Q or ESC exits.

    Original camera frames are saved without display overlays.
    """

    project_root = Path(project_root)

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    snapshot_dir = (
        project_root
        / "data"
        / "snapshots"
        / "live_testing"
        / f"run_{run_id}"
    )

    snapshot_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_dir = project_root / "reports"
    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        report_dir
        / f"live_testing_{run_id}.csv"
    )

    camera = VideoSource(
        source=camera_index,
        source_type="camera",
        camera_backend=cv2.CAP_MSMF,
        camera_size=target_size
    )

    captured = {}
    metadata = []

    window_name = "T1 - Live Testing Capture"

    print("Live Testing Capture Started")
    print("-" * 45)
    print("Press 1-9 or 0 to capture a scenario.")
    print("Press Q or ESC to exit.")
    print("Each scenario can be captured once per run.")

    try:

        cv2.namedWindow(
            window_name,
            cv2.WINDOW_NORMAL
        )

        while len(captured) < len(TEST_SCENARIOS):

            ret, frame = camera.read()

            if not ret or frame is None:
                print("Frame acquisition failed.")
                break

            # Find the next uncaptured scenario.
            next_scenario = next(
                (
                    item
                    for item in TEST_SCENARIOS
                    if item["id"] not in captured
                ),
                None
            )

            display = frame.copy()

            height, width = frame.shape[:2]

            cv2.putText(
                display,
                f"Resolution: {width}x{height}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                display,
                f"Captured: {len(captured)}/10",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            if next_scenario:

                cv2.putText(
                    display,
                    f"Next: {next_scenario['id']} - "
                    f"{next_scenario['name']}",
                    (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

            cv2.putText(
                display,
                "Press 1-9 or 0 to capture | Q to exit",
                (20, height - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                window_name,
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                print("Capture session stopped.")
                break

            pressed_key = chr(key) if 0 <= key <= 127 else None

            if pressed_key is None:
                continue

            scenario = next(
                (
                    item
                    for item in TEST_SCENARIOS
                    if item["key"] == pressed_key
                ),
                None
            )

            if scenario is None:
                continue

            scenario_id = scenario["id"]

            if scenario_id in captured:
                print(f"{scenario_id} already captured.")
                continue

            # Save original frame without overlay.
            filename = (
                f"{scenario_id}_"
                f"{scenario['name']}.jpg"
            )

            image_path = snapshot_dir / filename

            saved = cv2.imwrite(
                str(image_path),
                frame
            )

            if not saved:
                print(f"Failed to save {scenario_id}.")
                continue

            captured[scenario_id] = image_path

            metadata.append({

                "snapshot_id": scenario_id,
                "filename": filename,
                "captured_at": datetime.now().isoformat(
                    timespec="seconds"
                ),
                "rotation": scenario["rotation"],
                "distance": scenario["distance"],
                "lighting": scenario["lighting"],
                "width": width,
                "height": height,
                "camera_index": camera_index,
                "backend": "MSMF",
                "image_path": str(image_path)
            })

            print(
                f"Saved {scenario_id}: {filename}"
            )

    finally:

        camera.release()
        cv2.destroyAllWindows()

    # Save metadata even if the session was incomplete.
    if metadata:

        with open(
            report_path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            fieldnames = list(metadata[0].keys())

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(metadata)

    missing = [
        item["id"]
        for item in TEST_SCENARIOS
        if item["id"] not in captured
    ]

    print("\n========== LIVE TESTING SUMMARY ==========")
    print("Snapshots Saved:", len(captured))
    print("Snapshots Missing:", missing)
    print("Snapshot Directory:", snapshot_dir)
    print("Metadata Report:", report_path)
    print("Camera Released:", not camera.isOpened())
    print("==========================================")

    return {
        "captured": len(captured),
        "missing": missing,
        "snapshot_dir": snapshot_dir,
        "report_path": report_path,
        "metadata": metadata
    }
