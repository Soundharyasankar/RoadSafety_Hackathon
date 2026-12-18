from pathlib import Path

import pytest

from app.video_processing import VideoProcessingError, process_video


def test_invalid_video_is_reported(monkeypatch, tmp_path):
    class ClosedCapture:
        def isOpened(self):
            return False

        def release(self):
            self.released = True

    monkeypatch.setattr("app.video_processing.cv2.VideoCapture", lambda _: ClosedCapture())
    with pytest.raises(VideoProcessingError, match="unable to open video"):
        process_video(Path(tmp_path) / "invalid.mp4", object())
