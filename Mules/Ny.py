import cv2
import time
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("traffic_cam.log"),
    ],
)
logger = logging.getLogger(__name__)

url = "https://stream-ue1-charlie.dropcam.com/nexus_aac/3fd540d89d234001bc953ff6a5303a8e/playlist.m3u8?public=JKTTcsayyN"

logger.info("Opening stream: %s", url)
cap = cv2.VideoCapture(url)

if not cap.isOpened():
    logger.error("Failed to open stream: %s", url)
    raise SystemExit(1)

fps = cap.get(cv2.CAP_PROP_FPS)
logger.info("Reported FPS: %s", fps)
if fps <= 0 or fps > 60:  # sometimes reported wrong for streams
    logger.warning("Invalid FPS (%s), falling back to 30", fps)
    fps = 30  # fallback guess

frame_delay = 1.0 / fps

consecutive_failures = 0
MAX_FAILURES = 30  # bail out if the stream drops for too long
frame_count = 0

try:
    while True:
        start = time.time()

        ret, frame = cap.read()
        if not ret:
            consecutive_failures += 1
            logger.warning(
                "Frame read failed (%d/%d consecutive)",
                consecutive_failures,
                MAX_FAILURES,
            )
            if consecutive_failures >= MAX_FAILURES:
                logger.error("Too many consecutive failures, giving up")
                break
            time.sleep(0.1)
            continue

        if consecutive_failures:
            logger.info("Stream recovered after %d failed reads", consecutive_failures)
        consecutive_failures = 0
        frame_count += 1

        try:
            cv2.imshow("Traffic Cam", frame)
        except cv2.error:
            logger.exception("Error displaying frame")
            break

        if cv2.waitKey(1) & 0xFF == ord('q'):
            logger.info("Quit requested by user")
            break

        # sleep off the remaining time for this frame
        elapsed = time.time() - start
        if elapsed < frame_delay:
            time.sleep(frame_delay - elapsed)

except KeyboardInterrupt:
    logger.info("Interrupted by keyboard")
except Exception:
    logger.exception("Unexpected error in main loop")
finally:
    logger.info("Shutting down after %d frames", frame_count)
    cap.release()
    cv2.destroyAllWindows()