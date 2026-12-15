
import re
import warnings

from pathlib import Path
from typing import Optional, Union, Iterable

import cv2


class VideoSource:
    """
    Unified interface for reading frames from:
    1. Live camera
    2. Video file
    3. Image folder

    Common methods:
        isOpened()
        read()
        release()
    """

    SUPPORTED_IMAGE_EXTENSIONS = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".tif",
        ".tiff",
        ".webp",
    }

    def __init__(
        self,
        source: Union[int, str, Path],
        source_type: Optional[str] = None,
        camera_backend: int = cv2.CAP_MSMF,
        camera_size: Optional[tuple] = (1280, 720),
        image_extensions: Optional[Iterable[str]] = None,
    ):

        self.source_type = self._detect_source_type(
            source,
            source_type
        )

        self.source = source
        self._capture = None
        self._image_paths = []
        self._image_index = 0
        self._frames_read = 0
        self._current_image_path = None
        self._released = False

        # ----------------------------------
        # 1. Live Camera
        # ----------------------------------

        if self.source_type == "camera":

            if not isinstance(source, int) or isinstance(source, bool):
                raise TypeError(
                    "Camera source must be an integer index."
                )

            if source < 0:
                raise ValueError("Camera index cannot be negative.")

            self._capture = cv2.VideoCapture(
                source,
                camera_backend
            )

            if not self._capture.isOpened():
                self._capture.release()
                self._released = True

                raise RuntimeError(
                    f"Could not open camera index {source}."
                )

            # Request camera resolution.
            # The actual resolution must be verified
            # from the returned frames.

            if camera_size is not None:

                if (
                    len(camera_size) != 2
                    or camera_size[0] <= 0
                    or camera_size[1] <= 0
                ):
                    self.release()
                    raise ValueError(
                        "camera_size must be (width, height) "
                        "with positive values."
                    )

                width, height = camera_size

                self._capture.set(
                    cv2.CAP_PROP_FRAME_WIDTH,
                    width
                )

                self._capture.set(
                    cv2.CAP_PROP_FRAME_HEIGHT,
                    height
                )

        # ----------------------------------
        # 2. Video File
        # ----------------------------------

        elif self.source_type == "video":

            video_path = Path(source).expanduser()

            if not video_path.is_file():
                raise FileNotFoundError(
                    f"Video file not found: {video_path}"
                )

            self.source = video_path

            self._capture = cv2.VideoCapture(
                str(video_path)
            )

            if not self._capture.isOpened():
                self._capture.release()
                self._released = True

                raise RuntimeError(
                    f"Could not open video: {video_path}"
                )

        # ----------------------------------
        # 3. Image Folder
        # ----------------------------------

        elif self.source_type == "images":

            folder_path = Path(source).expanduser()

            if not folder_path.is_dir():
                raise NotADirectoryError(
                    f"Image folder not found: {folder_path}"
                )

            self.source = folder_path

            extensions = (
                image_extensions
                if image_extensions is not None
                else self.SUPPORTED_IMAGE_EXTENSIONS
            )

            extensions = {
                ext.lower() if ext.startswith(".")
                else f".{ext.lower()}"
                for ext in extensions
            }

            self._image_paths = sorted(
                [
                    path
                    for path in folder_path.iterdir()
                    if path.is_file()
                    and path.suffix.lower() in extensions
                ],
                key=self._natural_sort_key
            )

            if not self._image_paths:
                raise ValueError(
                    f"No supported images found in: {folder_path}"
                )

    # ======================================
    # Source Type Detection
    # ======================================

    @staticmethod
    def _detect_source_type(source, source_type):

        allowed_types = {"camera", "video", "images"}

        if source_type is not None:

            source_type = source_type.lower().strip()

            if source_type not in allowed_types:
                raise ValueError(
                    f"source_type must be one of {allowed_types}"
                )

            return source_type

        # Automatically detect integer camera indices.

        if isinstance(source, int) and not isinstance(source, bool):
            return "camera"

        # Automatically detect file or folder.

        path = Path(source).expanduser()

        if path.is_dir():
            return "images"

        if path.is_file():
            return "video"

        raise FileNotFoundError(
            f"Could not identify source: {source}. "
            "Provide a valid camera index, video file, "
            "or image folder."
        )

    # ======================================
    # Natural Sorting
    # ======================================

    @staticmethod
    def _natural_sort_key(path):

        # Example:
        # image1, image2, image10
        # instead of image1, image10, image2

        parts = re.split(
            r"(\d+)",
            path.name.casefold()
        )

        return tuple(
            int(part) if part.isdigit() else part
            for part in parts
        )

    # ======================================
    # Check Source Status
    # ======================================

    def isOpened(self):

        if self._released:
            return False

        if self.source_type == "images":
            return len(self._image_paths) > 0

        return (
            self._capture is not None
            and self._capture.isOpened()
        )

    # ======================================
    # Read Next Frame
    # ======================================

    def read(self):

        if not self.isOpened():
            return False, None

        # Camera or video file.

        if self.source_type in {"camera", "video"}:

            ret, frame = self._capture.read()

            if not ret or frame is None:
                return False, None

            self._frames_read += 1

            return True, frame

        # Image folder.

        while self._image_index < len(self._image_paths):

            image_path = self._image_paths[
                self._image_index
            ]

            self._image_index += 1

            frame = cv2.imread(
                str(image_path),
                cv2.IMREAD_COLOR
            )

            # Skip unreadable images with a warning.

            if frame is None:

                warnings.warn(
                    f"Could not read image: {image_path}",
                    RuntimeWarning
                )

                continue

            self._frames_read += 1
            self._current_image_path = image_path

            return True, frame

        # No more images.

        return False, None

    # ======================================
    # Release Resources
    # ======================================

    def release(self):

        if self._capture is not None:
            self._capture.release()

        self._released = True

    # ======================================
    # Useful Information
    # ======================================

    @property
    def frames_read(self):
        return self._frames_read

    @property
    def total_images(self):
        return len(self._image_paths)

    @property
    def current_image_path(self):
        return self._current_image_path

    # ======================================
    # Context Manager Support
    # ======================================

    def __enter__(self):
        if not self.isOpened():
            raise RuntimeError("Video source is not open.")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()
