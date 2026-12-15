
from collections import deque
from datetime import datetime
from pathlib import Path
from statistics import median
import time

import cv2


def run_live_loop(
    video_source,
    snapshot_dir,
    detection_max_width=640,
    image_delay_ms=150,
    fps_window=30,
    window_name="AR Word Search - T1 Live Loop",
):
    """
    Display frames from a VideoSource using a unified live loop.

    Keyboard controls:
        Q / ESC : Exit
        SPACE   : Pause / Resume
        S       : Save original frame as snapshot

    The original frame is preserved.
    A separate downscaled copy is prepared for future grid detection.
    """

    if not video_source.isOpened():
        raise RuntimeError("Video source is not open.")

    if detection_max_width <= 0:
        raise ValueError("detection_max_width must be positive.")

    if fps_window < 2:
        raise ValueError("fps_window must be at least 2.")

    snapshot_dir = Path(snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------
    # Performance measurements
    # ----------------------------------

    frame_count = 0
    snapshot_paths = []

    frame_timestamps = deque(maxlen=fps_window)
    fps_samples = []

    previous_frame_time = None

    capture_ms = 0.0
    downscale_ms = 0.0
    display_ms = 0.0
    total_loop_ms = 0.0

    # ----------------------------------
    # Frame state
    # ----------------------------------

    original_frame = None
    detection_frame = None

    paused = False
    start_time = time.perf_counter()

    print("Live Loop started.")
    print("Controls: Q=Exit | SPACE=Pause | S=Snapshot")

    try:

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        while True:

            iteration_start = time.perf_counter()

            # ==================================
            # 1. Frame Acquisition
            # ==================================

            if not paused:

                capture_start = time.perf_counter()

                ret, frame = video_source.read()

                capture_ms = (
                    time.perf_counter() - capture_start
                ) * 1000

                if not ret or frame is None:
                    print("Source ended or frame acquisition failed.")
                    break

                # Keep the original frame untouched.
                original_frame = frame

                # ==================================
                # 2. Downscaling
                # ==================================

                downscale_start = time.perf_counter()

                height, width = original_frame.shape[:2]

                if width > detection_max_width:

                    scale = detection_max_width / width

                    new_width = detection_max_width
                    new_height = max(
                        1,
                        int(height * scale)
                    )

                    detection_frame = cv2.resize(
                        original_frame,
                        (new_width, new_height),
                        interpolation=cv2.INTER_AREA
                    )

                else:

                    detection_frame = original_frame.copy()

                downscale_ms = (
                    time.perf_counter() - downscale_start
                ) * 1000

                frame_count += 1

                # ==================================
                # 3. FPS Measurement
                # ==================================

                current_time = time.perf_counter()

                frame_timestamps.append(current_time)

                if previous_frame_time is not None:

                    delta = current_time - previous_frame_time

                    if delta > 0:
                        fps_samples.append(1.0 / delta)

                previous_frame_time = current_time

                if len(frame_timestamps) >= 2:

                    rolling_fps = (
                        (len(frame_timestamps) - 1)
                        /
                        (
                            frame_timestamps[-1]
                            - frame_timestamps[0]
                        )
                    )

                else:
                    rolling_fps = 0.0

            else:

                # During pause, keep the previous frames.
                rolling_fps = (
                    (len(frame_timestamps) - 1)
                    / (frame_timestamps[-1] - frame_timestamps[0])
                    if len(frame_timestamps) >= 2
                    else 0.0
                )

            if original_frame is None:
                break

            # ==================================
            # 4. Display Preparation
            # ==================================

            display_frame = original_frame.copy()

            height, width = original_frame.shape[:2]

            status = "PAUSED" if paused else "RUNNING"

            color = (
                (0, 165, 255)
                if paused
                else (0, 255, 0)
            )

            # Resolution
            cv2.putText(
                display_frame,
                f"Resolution: {width}x{height}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            # FPS
            cv2.putText(
                display_frame,
                f"FPS: {rolling_fps:.2f}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            # Source status
            cv2.putText(
                display_frame,
                f"Status: {status}",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

            # Stage timings
            cv2.putText(
                display_frame,
                f"Capture: {capture_ms:.2f} ms",
                (20, 145),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display_frame,
                f"Downscale: {downscale_ms:.2f} ms",
                (20, 175),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display_frame,
                f"Display: {display_ms:.2f} ms",
                (20, 205),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display_frame,
                f"Total Loop: {total_loop_ms:.2f} ms",
                (20, 235),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            # Frame counter
            cv2.putText(
                display_frame,
                f"Frames: {frame_count}",
                (20, 270),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            # ==================================
            # 5. Display and Keyboard Events
            # ==================================

            display_start = time.perf_counter()

            cv2.imshow(window_name, display_frame)

            if paused:
                delay = 30
            elif video_source.source_type == "images":
                delay = image_delay_ms
            else:
                delay = 1

            key = cv2.waitKey(delay) & 0xFF

            display_ms = (
                time.perf_counter() - display_start
            ) * 1000

            total_loop_ms = (
                time.perf_counter() - iteration_start
            ) * 1000

            # ==================================
            # 6. Keyboard Controls
            # ==================================

            if key == ord("q") or key == 27:

                print("Exit requested.")
                break

            elif key == 32:

                paused = not paused

                print(
                    "Paused." if paused else "Resumed."
                )

            elif key in (ord("s"), ord("S")):

                timestamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )

                snapshot_path = (
                    snapshot_dir
                    / f"snapshot_{timestamp}.jpg"
                )

                # Save the original frame, without overlays.
                saved = cv2.imwrite(
                    str(snapshot_path),
                    original_frame
                )

                if saved:

                    snapshot_paths.append(snapshot_path)

                    print(
                        f"Snapshot saved: {snapshot_path.name}"
                    )

                else:

                    print("Failed to save snapshot.")

    finally:

        video_source.release()
        cv2.destroyAllWindows()

    # ======================================
    # 7. Final Performance Summary
    # ======================================

    elapsed = time.perf_counter() - start_time

    average_fps = (
        frame_count / elapsed
        if elapsed > 0
        else 0.0
    )

    median_fps = (
        median(fps_samples)
        if fps_samples
        else 0.0
    )

    return {
        "frames_processed": frame_count,
        "snapshots_saved": len(snapshot_paths),
        "snapshot_paths": snapshot_paths,
        "elapsed_seconds": round(elapsed, 2),
        "average_fps": round(average_fps, 2),
        "median_fps": round(median_fps, 2),
        "fps_measurements": len(fps_samples),
        "camera_released": not video_source.isOpened(),
    }
