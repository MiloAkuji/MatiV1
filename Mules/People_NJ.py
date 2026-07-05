"""
Traffic Camera Viewer
---------------------
Supports the two common feed types:
  1. Snapshot cameras  -> a JPEG URL that updates in place (most DOT cams)
  2. Streaming cameras -> an HLS (.m3u8) URL

Usage:
  python traffic_cam_viewer.py --url "https://example.dot.gov/cams/1234.jpg" --interval 5
  python traffic_cam_viewer.py --url "https://example.dot.gov/streams/cam1234.m3u8"

Dependencies:
  pip install requests opencv-python
"""

import argparse
import time
import sys

import cv2
import numpy as np
import requests

HEADERS = {
    # Some DOT servers reject requests without a browser-like User-Agent
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
}


def view_snapshot(url: str, interval: float):
    """Poll a JPEG snapshot URL and display it, refreshing every `interval` seconds."""
    print(f"Polling snapshot camera every {interval}s. Press 'q' to quit.")
    session = requests.Session()
    session.headers.update(HEADERS)

    while True:
        try:
            resp = session.get(url, timeout=10)
            resp.raise_for_status()
            img_array = np.frombuffer(resp.content, dtype=np.uint8)
            frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            if frame is None:
                print("Warning: response was not a decodable image (camera may be down).")
            else:
                h, w = frame.shape[:2]
                cv2.setWindowTitle("Traffic Cam", f"Traffic Cam ({w}x{h})")
                cv2.imshow("Traffic Cam", frame)
        except requests.RequestException as e:
            print(f"Fetch error: {e} — retrying...")

        # Wait for `interval` seconds, but keep the UI responsive
        start = time.time()
        while time.time() - start < interval:
            if cv2.waitKey(100) & 0xFF == ord("q"):
                cv2.destroyAllWindows()
                return


def view_stream(url: str):
    """Open an HLS/RTSP video stream and display frames as they arrive."""
    print("Opening video stream. Press 'q' to quit.")
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        print("Could not open stream. Check the URL, or try installing ffmpeg.")
        sys.exit(1)

    consecutive_failures = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            consecutive_failures += 1
            if consecutive_failures > 50:
                print("Stream appears to have ended or stalled. Reconnecting...")
                cap.release()
                time.sleep(2)
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
                consecutive_failures = 0
            continue
        consecutive_failures = 0

        h, w = frame.shape[:2]
        cv2.setWindowTitle("Traffic Cam", f"Traffic Cam ({w}x{h})")
        cv2.imshow("Traffic Cam", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="View a traffic camera feed.")
    parser.add_argument("--url", required=True, help="Snapshot JPEG URL or HLS .m3u8 URL")
    parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="Refresh interval in seconds for snapshot cameras (default: 5)",
    )
    args = parser.parse_args()

    if ".m3u8" in args.url or args.url.startswith("rtsp://"):
        view_stream(args.url)
    else:
        view_snapshot(args.url, args.interval)


if __name__ == "__main__":
    main()