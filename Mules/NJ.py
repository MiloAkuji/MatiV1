"""
511NJ traffic camera viewer using OpenCV.
Grab a fresh .m3u8 URL from the browser Network tab if the stream stops working
(the otp token expires periodically).
"""

import os
import time
import cv2

# Set headers BEFORE creating VideoCapture (some servers check Referer)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    "headers;Referer: https://511nj.org/\r\nUser-Agent: Mozilla/5.0"
)

URL = (
    "https://nj-511.wink.co/hls/public/30/"  
    "WF01-6478-AAD0-D5C2-B6C8_high/stream.m3u8?otp=921188348483"
)


def main():
    cap = cv2.VideoCapture(URL, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        print("Failed to open stream. Token may have expired -- grab a fresh URL.")
        return

    # Pace playback to the stream's real frame rate
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 60:
        fps = 30
    frame_delay = 1.0 / fps
    print(f"Streaming at {fps:.0f} fps. Press 'q' to quit.")

    while True:
        start = time.time()

        ret, frame = cap.read()
        if not ret:
            print("Stream ended or dropped. Reconnecting...")
            cap.release()
            time.sleep(2)
            cap = cv2.VideoCapture(URL, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                print("Reconnect failed. Token likely expired.")
                break
            continue

        cv2.imshow("511NJ Traffic Cam", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        # Sleep off remaining frame time so playback runs at real speed
        elapsed = time.time() - start
        if elapsed < frame_delay:
            time.sleep(frame_delay - elapsed)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()