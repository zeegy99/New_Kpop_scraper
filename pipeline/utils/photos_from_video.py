"""Grab still frames from YouTube videos without downloading the whole video.

Run directly:  python pipeline/utils/photos_from_video.py
From a script in pipeline/:
    from utils.photos_from_video import capture_youtube_frame, capture_youtube_frames
    capture_youtube_frame(url, 10, "photos/stella_10.jpg")
    capture_youtube_frames(url, range(5, 200, 5), name="stella_hearts2hearts")
"""
import json
from pathlib import Path

import cv2
import yt_dlp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHOTOS_DIR = PROJECT_ROOT / "photos"

YDL_OPTS = {
    # YouTube only serves combined audio+video at 360p. The HD/4K streams are
    # video-only, which is all we need. AV1 is skipped because OpenCV builds
    # often can't decode it.
    "format": "bestvideo[vcodec!^=av01]/best",
    "quiet": True,
    "cookiefile": str(PROJECT_ROOT / "cookies.txt"),
    "sleep_interval": 5,
    "max_sleep_interval": 10,
    "sleep_interval_requests": 1,
}


def open_youtube_stream(youtube_url):
    """Return a cv2.VideoCapture for the best quality stream. The caller must release it."""
    with yt_dlp.YoutubeDL(YDL_OPTS) as ydl:
        info = ydl.extract_info(youtube_url, download=False)
    print(f"Using stream {info.get('width')}x{info.get('height')} ({info.get('vcodec')})")

    cap = cv2.VideoCapture(info["url"])
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video stream for {youtube_url}")
    return cap


def save_frame(cap, timestamp_sec, output_path):
    """Save the frame at timestamp_sec. Returns the path, or None if there is no frame there."""
    output_path = Path(output_path)
    if not output_path.suffix:
        # cv2.imwrite picks the image format from the extension
        output_path = output_path.with_name(output_path.name + ".jpg")

    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_sec * 1000)
    success, frame = cap.read()
    if not success:
        print(f"No frame at {timestamp_sec}s (past the end of the video?)")
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # The quality setting only applies to JPEGs
    params = [cv2.IMWRITE_JPEG_QUALITY, 98] if output_path.suffix.lower() in (".jpg", ".jpeg") else []
    # imwrite returns False, rather than raising, when it can't write the file
    if not cv2.imwrite(str(output_path), frame, params):
        raise OSError(f"Could not write {output_path}")
    # print(f"Saved frame at {timestamp_sec}s to {output_path}")
    return output_path


def capture_youtube_frames(youtube_url, timestamps, name="frame", output_dir=PHOTOS_DIR):
    """Save one frame per timestamp as output_dir/<name>_<timestamp>.jpg.

    The video is only looked up once, so use this rather than calling
    capture_youtube_frame in a loop. Returns the list of saved paths.
    """
    cap = open_youtube_stream(youtube_url)
    try:
        paths = [save_frame(cap, t, Path(output_dir) / f"{name}_{t}.jpg") for t in timestamps]
    finally:
        cap.release()
    return [p for p in paths if p is not None]


def capture_youtube_frame(youtube_url, timestamp_sec, output_path=None):
    """Save a single frame (default photos/frame_<timestamp>.jpg). Returns its path or None."""
    if output_path is None:
        output_path = PHOTOS_DIR / f"frame_{timestamp_sec}.jpg"
    cap = open_youtube_stream(youtube_url)
    try:
        return save_frame(cap, timestamp_sec, output_path)
    finally:
        cap.release()


if __name__ == "__main__":
    with open(PROJECT_ROOT / "kpop_info" / "kpop_fancam.json", "r", encoding="utf-8") as file:
        data = json.load(file)
    idol = "stella_hearts2hearts"
    capture_youtube_frame(data[idol][0], 10, PHOTOS_DIR / f"{idol}_10.jpg")
