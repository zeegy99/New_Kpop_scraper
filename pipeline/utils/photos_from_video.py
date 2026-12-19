import cv2
import yt_dlp


def capture_youtube_frame(youtube_url, timestamp_sec, output_path="frame.jpg"):
  # 1. Configure yt-dlp to get the best mp4 stream URL without downloading
  ydl_opts = {
      "format": "best[ext=mp4]",
      "quiet": True,
  }

  with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    info = ydl.extract_info(youtube_url, download=False)
    stream_url = info["url"]

  # 2. Open the stream URL directly with OpenCV
  cap = cv2.VideoCapture(stream_url)

  if not cap.isOpened():
    print("Error: Could not open video stream.")
    return

  # 3. Seek to the exact timestamp (in milliseconds)
  cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_sec * 1000)

  # 4. Read the frame and save it
  success, frame = cap.read()
  if success:
    cv2.imwrite(output_path, frame)
    print(f"Saved frame at {timestamp_sec}s to {output_path}")
  else:
    print("Failed to grab frame at that timestamp.")

  cap.release()


# Example usage: Grab a frame at 45 seconds
if __name__ == "__main__":
    capture_youtube_frame("https://youtube.com", 45)