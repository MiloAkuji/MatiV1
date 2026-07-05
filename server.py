# SENTINEL — real-time traffic camera vehicle tracking server.
#
# Pulls the NYSDOT HLS streams listed in Cameras.txt, runs vehicle detection
# on each feed, draws bounding boxes around every detected car/truck/bus in
# Python, and serves:
#   /            the dashboard (Index.html)
#   /video/<i>   annotated MJPEG stream for camera i
#   /api/status  JSON: per-camera status, detection counts, alert feed
#
# Detector: YOLOv8n (ultralytics) if installed — much better on small,
# distant vehicles — otherwise falls back to MobileNet-SSD via cv2.dnn
# (models/ folder, no extra installs needed).

import os
import threading
import time
from collections import deque
from datetime import datetime, timezone

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory
from scipy.optimize import linear_sum_assignment

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# region -> camera list file in Data/
CAMERA_FILES = [("NY", "NY_Cameras.txt")]

# code -> (display name, zone). Names read off the feeds' burned-in labels.
# Cameras not listed here fall back to their code, zone "Misc".
CAMERA_META = {
    # NY — NYSDOT Region 1 (Albany)
    "R1_050":    ("Wolf Road @ Colonie Center", "Wolf Rd"),
    "R1_048":    ("NY 7 @ Old Loudon Rd", "Routes"),
    "R1_054":    ("I-90 @ Exit 2", "I-90"),
    "R1_055":    ("Wolf Rd @ Sand Creek Rd", "Wolf Rd"),
    "R1_2109":   ("US 9 @ NY 155", "Routes"),
    "R1_079":    ("NY 787 @ Bridge Avenue", "Routes"),
    "R1_016":    ("I-87 NB @ Exit 4 On-Ramp", "I-87"),
    "R1_013":    ("I-90 @ Exit 3 / State Offices", "I-90"),
    "R1_049":    ("I-90 Exit 6 @ US 9 Lark-Dove", "I-90"),
}

# zone fallback for cameras not named above, by NYSDOT code prefix
ZONE_FOR_PREFIX = {"TA": "Thruway", "R1": "Region 1", "R4": "Region 4",
                   "R6": "Region 6", "R8": "Region 8"}


def cam_code_from_url(url, region):
    return url.split("/rtplive/")[-1].split("/")[0]            # R1_050


def load_camera_defs():
    """Read Data/ camera lists. Duplicate camera codes keep the last URL."""
    defs, by_code = [], {}
    for region, fname in CAMERA_FILES:
        path = os.path.join(DATA_DIR, fname)
        if not os.path.exists(path):
            print(f"[data] {fname} missing, skipping")
            continue
        with open(path) as f:
            for line in f:
                url = line.strip()
                if not url:
                    continue
                code = cam_code_from_url(url, region)
                if code in by_code:
                    by_code[code]["url"] = url
                    continue
                fallback_zone = ZONE_FOR_PREFIX.get(code.split("_")[0], "Misc")
                name, zone = CAMERA_META.get(code, (f"511{region} {code}", fallback_zone))
                d = {"region": region, "code": code, "url": url,
                     "name": name, "zone": zone}
                by_code[code] = d
                defs.append(d)
    return defs

JPEG_QUALITY = 80
STREAM_MAX_FPS = 15       # cap outgoing MJPEG frame rate
RECONNECT_DELAY_S = 5.0

BOX_COLOR = (80, 200, 255)   # BGR — amber/yellow, matches dashboard "vehicle" accent
BOX_COLOR_BUS = (120, 255, 160)


# ---------------------------------------------------------------- detectors

FINETUNED_WEIGHTS = os.path.join(MODELS_DIR, "traffic_yolov8n.pt")


class YoloDetector:
    """YOLOv8n via ultralytics. Prefers the fine-tuned champion produced by
    trainer.py (models/traffic_yolov8n.pt) and hot-reloads it whenever the
    trainer promotes a better one. Class ids are mapped by name so the stock
    COCO model and the 4-class fine-tuned model both work."""

    LABEL_FOR = {"car": "CAR", "motorcycle": "MOTO", "bus": "BUS", "truck": "TRUCK"}
    IMGSZ = 640

    def __init__(self):
        # Auto-use the GPU when present: batched inference over 20 cameras is
        # ~15 ms there vs ~800 ms serially on CPU, and per-camera detection
        # cadence is what keeps tracking stable. SENTINEL_DEVICE overrides
        # (e.g. "cpu" to leave the GPU entirely to trainer.py).
        dev = os.environ.get("SENTINEL_DEVICE")
        if dev is None:
            import torch
            dev = "0" if torch.cuda.is_available() else "cpu"
        self.device = dev
        self._load()

    def _load(self):
        from ultralytics import YOLO
        path = FINETUNED_WEIGHTS if os.path.exists(FINETUNED_WEIGHTS) \
            else os.path.join(MODELS_DIR, "yolov8n.pt")
        self.model = YOLO(path)
        self.classes = {}
        for cid, cname in self.model.names.items():
            label = self.LABEL_FOR.get(str(cname).lower())
            if label:
                self.classes[int(cid)] = label
        self._path = path
        self._mtime = os.path.getmtime(path)
        if path == FINETUNED_WEIGHTS:
            tag = "tuned " + datetime.fromtimestamp(self._mtime).strftime("%m/%d %H:%M")
        else:
            tag = "coco"
        dev = "cpu" if str(self.device) == "cpu" else "cuda"
        self.name = f"yolov8n {tag} · {self.IMGSZ}px · {dev}"
        print(f"[detector] loaded {os.path.basename(path)} ({tag}, {dev})")

    def maybe_reload(self):
        """Pick up a newly promoted champion without restarting the server."""
        try:
            if os.path.exists(FINETUNED_WEIGHTS):
                m = os.path.getmtime(FINETUNED_WEIGHTS)
                if self._path != FINETUNED_WEIGHTS or m > self._mtime:
                    self._load()
        except Exception as e:
            print("[detector] reload failed:", e)

    def detect(self, frame):
        return self.detect_batch([frame])[0]

    def detect_batch(self, frames):
        """One batched forward pass over many cameras' frames — the whole
        point of GPU inference: per-camera cadence stays high no matter how
        many cameras are on the wall."""
        # Low confidence floor on purpose: distant cars score 0.2-0.4 here,
        # and the tracker's confirmation logic filters out one-frame noise.
        # agnostic_nms merges the CAR/TRUCK double-boxes on the same vehicle.
        results = self.model.predict(
            frames, imgsz=self.IMGSZ, conf=0.18, verbose=False, device=self.device,
            classes=list(self.classes.keys()), agnostic_nms=True,
        )
        outs = []
        for r in results:
            out = []
            for b in r.boxes:
                x1, y1, x2, y2 = (int(v) for v in b.xyxy[0])
                out.append((x1, y1, x2, y2, self.classes[int(b.cls)], float(b.conf)))
            outs.append(out)
        return outs


class SsdDetector:
    """MobileNet-SSD (VOC) via cv2.dnn, run on 2x3 overlapping tiles so small
    distant vehicles are large enough for the 300x300 input."""

    VEHICLE_CLASSES = {6: "BUS", 7: "CAR", 14: "MOTO"}

    def __init__(self):
        self.net = cv2.dnn.readNetFromCaffe(
            os.path.join(MODELS_DIR, "deploy.prototxt"),
            os.path.join(MODELS_DIR, "mobilenet_iter_73000.caffemodel"),
        )
        self.lock = threading.Lock()
        self.name = "mobilenet-ssd · tiled"

    def _forward(self, img):
        blob = cv2.dnn.blobFromImage(img, 0.007843, (300, 300), 127.5)
        with self.lock:
            self.net.setInput(blob)
            return self.net.forward()

    def detect(self, frame):
        h, w = frame.shape[:2]
        boxes = []
        rows, cols, overlap = 2, 3, 0.15
        th, tw = int(h / rows * (1 + overlap)), int(w / cols * (1 + overlap))
        for r in range(rows):
            for c in range(cols):
                y0 = min(int(r * h / rows), h - th) if r else 0
                x0 = min(int(c * w / cols), w - tw) if c else 0
                y0, x0 = max(y0, 0), max(x0, 0)
                tile = frame[y0:y0 + th, x0:x0 + tw]
                det = self._forward(tile)
                for i in range(det.shape[2]):
                    conf = float(det[0, 0, i, 2])
                    cls = int(det[0, 0, i, 1])
                    if conf < 0.30 or cls not in self.VEHICLE_CLASSES:
                        continue
                    x1, y1, x2, y2 = det[0, 0, i, 3:7] * [tw, th, tw, th]
                    boxes.append((int(x1) + x0, int(y1) + y0, int(x2) + x0,
                                  int(y2) + y0, self.VEHICLE_CLASSES[cls], conf))
        return self._dedupe(boxes)

    @staticmethod
    def _dedupe(boxes, iou_thresh=0.45):
        boxes = sorted(boxes, key=lambda b: -b[5])
        kept = []
        for b in boxes:
            bx = np.array(b[:4], dtype=float)
            keep = True
            for k in kept:
                kx = np.array(k[:4], dtype=float)
                ix1, iy1 = np.maximum(bx[:2], kx[:2])
                ix2, iy2 = np.minimum(bx[2:], kx[2:])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                area = ((bx[2] - bx[0]) * (bx[3] - bx[1])
                        + (kx[2] - kx[0]) * (kx[3] - kx[1]) - inter)
                if area > 0 and inter / area > iou_thresh:
                    keep = False
                    break
            if keep:
                kept.append(b)
        return kept


def make_detector():
    try:
        det = YoloDetector()
        print("[detector] using", det.name)
        return det
    except Exception as e:
        print("[detector] ultralytics unavailable (%s), using MobileNet-SSD" % e)
        det = SsdDetector()
        print("[detector] using", det.name)
        return det


# ---------------------------------------------------------------- tracking

def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area = ((a[2] - a[0]) * (a[3] - a[1])
            + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / area if area > 0 else 0.0


class Track:
    """One vehicle, modelled by a constant-velocity Kalman filter over
    [cx, cy, w, h] + their velocities. The KF smooths detection jitter and
    predicts motion through missed detections far better than blending."""

    _H = np.hstack([np.eye(4), np.zeros((4, 4))])
    _R = np.diag([9.0, 9.0, 25.0, 25.0])          # measurement noise (px^2)

    def __init__(self, tid, det, t):
        cx, cy, w, h = self._cwh(det)
        self.x = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0])
        # generous initial velocity variance: the KF locks onto the true
        # velocity within 2-3 detections
        self.P = np.diag([25.0, 25.0, 25.0, 25.0, 6400.0, 6400.0, 400.0, 400.0])
        self.t = t                 # filter time (advanced by predict)
        self.t_meas = t            # last time a real detection confirmed this track
        self.created = t
        self.id = tid
        self.conf = det[5]
        self.conf_ema = det[5]     # smoothed confidence — display is gated on this
        self.hits = 1
        self.labels = {det[4]: 1}
        self.trail = deque(maxlen=48)   # recent (x, y_bottom) points for motion trails

    @staticmethod
    def _cwh(det):
        x1, y1, x2, y2 = det[:4]
        return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1

    @property
    def label(self):
        # majority vote — keeps the tag from flip-flopping CAR/TRUCK
        return max(self.labels, key=self.labels.get)

    def predict(self, t):
        """Advance the filter state to time t."""
        dt = max(t - self.t, 0.0)
        if dt <= 0:
            return
        F = np.eye(8)
        F[0, 4] = F[1, 5] = F[2, 6] = F[3, 7] = dt
        q = np.array([2.0, 2.0, 1.5, 1.5, 30.0, 30.0, 8.0, 8.0]) ** 2 * dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + np.diag(q)
        self.t = t

    def peek(self, t):
        """Box extrapolated to time t without touching the filter state.
        Extrapolation is capped so stale tracks don't sail off the frame."""
        dt = min(max(t - self.t, 0.0), 0.7)
        cx, cy = self.x[0] + self.x[4] * dt, self.x[1] + self.x[5] * dt
        w = max(self.x[2] + self.x[6] * dt, 1.0)
        h = max(self.x[3] + self.x[7] * dt, 1.0)
        return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

    def correct(self, det, t):
        z = np.array(self._cwh(det))
        H, R = self._H, self._R
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ H) @ self.P
        self.conf = det[5]
        self.conf_ema = 0.65 * self.conf_ema + 0.35 * det[5]
        self.labels[det[4]] = self.labels.get(det[4], 0) + 1
        self.hits += 1
        self.t_meas = t
        self.trail.append((int(self.x[0]), int(self.x[1] + self.x[3] / 2)))


class Tracker:
    """SORT-style tracker: Kalman prediction + Hungarian assignment on a
    combined IoU/center-distance cost. Lifecycle and gating are measured in
    SECONDS since the last confirming detection, not detector rounds — so a
    loaded detector (many cameras, or the GPU busy training) degrades into
    slightly later boxes instead of ghost boxes and identity churn."""

    CONFIRM_HITS = 2       # detections needed before a track is displayed
    DISPLAY_COAST_S = 0.7  # how long an unconfirmed track may stay on screen
    KEEP_ALIVE_S = 2.0     # how long a track is kept for re-association
    DISPLAY_MIN_CONF = 0.25  # smoothed-confidence floor for display
    MIN_DET_PX = 6         # ignore detections smaller than this
    SPEED_HEADROOM = 0.5   # assoc. gate grows by this × frame width per second

    def __init__(self, **tuning):
        """Keyword args override the class-level tuning constants per
        instance, e.g. Tracker(CONFIRM_HITS=3, KEEP_ALIVE_S=3.0) for the
        slower-moving, occlusion-heavy people streams."""
        self.tracks = []
        self.next_id = 1
        self.frame_w = 352     # updated by the camera on first frame
        self.frame_h = 240
        self.lock = threading.Lock()
        self.id_switches = 0                       # fragmentation proxy (see update)
        self.completed_lifetimes = deque(maxlen=100)
        for k, v in tuning.items():
            if not hasattr(type(self), k):
                raise TypeError(f"unknown Tracker tuning key: {k}")
            setattr(self, k, v)

    def update(self, dets, t):
        dets = [d for d in dets
                if d[2] - d[0] >= self.MIN_DET_PX and d[3] - d[1] >= self.MIN_DET_PX]
        with self.lock:
            for tr in self.tracks:
                tr.predict(t)

            matched_t, matched_d = set(), set()
            if self.tracks and dets:
                cost = np.full((len(self.tracks), len(dets)), 1e6)
                for i, tr in enumerate(self.tracks):
                    pb = tr.peek(tr.t)
                    pcx, pcy = (pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2
                    # the longer since we last saw this track, the farther the
                    # vehicle may have travelled — widen the gate accordingly
                    dt_meas = max(t - tr.t_meas, 0.0)
                    slack = self.SPEED_HEADROOM * self.frame_w * min(dt_meas, 1.5)
                    for j, d in enumerate(dets):
                        iou = _iou(pb, d[:4])
                        dcx, dcy = (d[0] + d[2]) / 2, (d[1] + d[3]) / 2
                        dist = ((pcx - dcx) ** 2 + (pcy - dcy) ** 2) ** 0.5
                        gate = 1.6 * max(pb[2] - pb[0], pb[3] - pb[1],
                                         d[2] - d[0], d[3] - d[1]) + 10 + slack
                        if iou > 0.05 or dist < gate:
                            cost[i, j] = 0.55 * (1 - iou) + 0.45 * min(dist / gate, 1.0)
                for i, j in zip(*linear_sum_assignment(cost)):
                    if cost[i, j] < 1.0:
                        self.tracks[i].correct(dets[j], t)
                        matched_t.add(i)
                        matched_d.add(j)

            survivors = []
            for tr in self.tracks:
                if t - tr.t_meas <= self.KEEP_ALIVE_S:
                    survivors.append(tr)
                    continue
                if tr.hits >= self.CONFIRM_HITS:
                    self.completed_lifetimes.append(tr.t_meas - tr.created)
                    # a confirmed track dying away from the frame edges likely
                    # fragmented (identity lost) rather than exited — count it
                    # as an ID switch for the metrics
                    mx, my = 0.08 * self.frame_w, 0.08 * self.frame_h
                    if (mx < tr.x[0] < self.frame_w - mx
                            and my < tr.x[1] < self.frame_h - my):
                        self.id_switches += 1
            self.tracks = survivors

            for j, d in enumerate(dets):
                if j not in matched_d:
                    self.tracks.append(Track(self.next_id, d, t))
                    self.next_id += 1

            self._merge_duplicates()

    def _merge_duplicates(self):
        """Two tracks converging on one vehicle: keep the older one."""
        drop = set()
        for i, a in enumerate(self.tracks):
            for b in self.tracks[i + 1:]:
                if b.id in drop or a.id in drop:
                    continue
                if _iou(a.peek(a.t), b.peek(b.t)) > 0.6:
                    drop.add(b.id if a.hits >= b.hits else a.id)
        if drop:
            self.tracks = [tr for tr in self.tracks if tr.id not in drop]

    def render(self, t, w, h):
        out = []
        with self.lock:
            for tr in self.tracks:
                if (tr.hits < self.CONFIRM_HITS
                        or t - tr.t_meas > self.DISPLAY_COAST_S
                        or tr.conf_ema < self.DISPLAY_MIN_CONF):
                    continue
                x1, y1, x2, y2 = tr.peek(t)
                x1 = max(0, min(int(x1), w - 2))
                y1 = max(0, min(int(y1), h - 2))
                x2 = max(x1 + 1, min(int(x2), w - 1))
                y2 = max(y1 + 1, min(int(y2), h - 1))
                out.append((x1, y1, x2, y2, tr.label, tr.conf_ema, tr.id))
        return out

    def _displayed(self, t):
        return [tr for tr in self.tracks
                if tr.hits >= self.CONFIRM_HITS
                and t - tr.t_meas <= self.DISPLAY_COAST_S
                and tr.conf_ema >= self.DISPLAY_MIN_CONF]

    def trails(self, t):
        """id -> recent motion-trail points for currently displayed tracks."""
        with self.lock:
            return {tr.id: list(tr.trail) for tr in self._displayed(t)
                    if len(tr.trail) >= 2}

    def metrics(self, t):
        with self.lock:
            shown = self._displayed(t)
            active = [tr for tr in self.tracks if tr.hits >= self.CONFIRM_HITS]
            lifetimes = list(self.completed_lifetimes) \
                or [t - tr.created for tr in active]
            return {
                "people_detected": len(shown),
                "active_tracks": len(active),
                "average_confidence": round(
                    sum(tr.conf_ema for tr in shown) / len(shown), 3) if shown else 0.0,
                "id_switches": self.id_switches,
                "track_lifetime": round(
                    sum(lifetimes) / len(lifetimes), 1) if lifetimes else 0.0,
            }


# ---------------------------------------------------------------- cameras

class Camera(threading.Thread):
    def __init__(self, index, cdef, detector):
        super().__init__(daemon=True, name=f"cam-{index}")
        self.index = index
        self.url = cdef["url"]
        self.region = cdef["region"]
        self.cam_code = cdef["code"]
        self.name_label = cdef["name"]
        self.zone = cdef["zone"]
        self.detector = detector

        self.online = False
        self.width = 0
        self.height = 0
        self.fps_est = 0.0
        self.det_ms = 0.0
        self.max_width = None            # downscale frames wider than this
        self.track_fps = 0.0             # detection rounds/sec on this camera
        self.last_det_t = None           # last time the detector saw anything here
        self.boxes = []                  # currently displayed tracks (for API counts)
        self.tracker = Tracker()
        self.raw = None                  # latest clean frame, input for the detector
        self.frame_seq = 0               # bumps on every new frame
        self.detected_seq = -1           # last frame_seq the detector processed
        self.jpeg = None                 # latest annotated frame, JPEG bytes
        self.frame_event = threading.Event()
        self.lock = threading.Lock()

    # Read loop only: pull frames, pace them to the stream's nominal rate
    # (HLS segments decode in bursts far faster than wall-clock), stamp last
    # known boxes on a copy, encode. Detection happens in DetectionLoop so a
    # slow model never backs up the live stream.
    def run(self):
        # stagger startup so 25 streams don't hammer the sources at once
        time.sleep(self.index * 0.4)
        fails = 0
        while True:
            # CAP_FFMPEG explicitly: the Referer/User-Agent headers in
            # OPENCV_FFMPEG_CAPTURE_OPTIONS only apply to this backend.
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                fails += 1
                if fails == 1 or fails % 12 == 0:
                    print(f"[cam {self.cam_code}] open failed x{fails}")
                self._set_offline()
                time.sleep(RECONNECT_DELAY_S * 3)
                continue
            fails = 0

            fps = cap.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 0 or fps > 60:
                fps = 15.0
            frame_delay = 1.0 / fps

            win_start, win_frames = time.time(), 0
            while True:
                t0 = time.time()
                ok, frame = cap.read()
                if not ok:
                    break
                win_frames += 1
                if t0 - win_start >= 2.0:
                    self.fps_est = win_frames / (t0 - win_start)
                    win_start, win_frames = t0, 0
                if self.max_width and frame.shape[1] > self.max_width:
                    s = self.max_width / frame.shape[1]
                    frame = cv2.resize(frame, (self.max_width, int(frame.shape[0] * s)))
                self.height, self.width = frame.shape[:2]
                self.tracker.frame_w = self.width
                self.tracker.frame_h = self.height

                self.raw = frame
                self.frame_seq += 1

                self.boxes = self.tracker.render(time.time(), self.width, self.height)
                annotated = frame.copy()
                self._annotate(annotated)
                ok_enc, buf = cv2.imencode(
                    ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                if ok_enc:
                    with self.lock:
                        self.jpeg = buf.tobytes()
                        self.online = True
                    self.frame_event.set()
                    self.frame_event.clear()

                elapsed = time.time() - t0
                if elapsed < frame_delay:
                    time.sleep(frame_delay - elapsed)

            cap.release()
            self._set_offline()
            print(f"[cam {self.cam_code}] stream ended, reconnecting in {RECONNECT_DELAY_S}s")
            time.sleep(RECONNECT_DELAY_S)

    def _set_offline(self):
        with self.lock:
            self.online = False

    def _annotate(self, frame):
        for (x1, y1, x2, y2, label, conf, tid) in self.boxes:
            color = BOX_COLOR_BUS if label == "BUS" else BOX_COLOR
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
            tag = f"{label}-{tid} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.33, 1)
            ty = y1 - 3 if y1 > th + 4 else y2 + th + 3
            cv2.rectangle(frame, (x1, ty - th - 2), (x1 + tw + 4, ty + 2), (8, 12, 16), -1)
            cv2.putText(frame, tag, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.33, color, 1, cv2.LINE_AA)

    def mjpeg(self):
        boundary = b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
        min_interval = 1.0 / STREAM_MAX_FPS
        last = 0.0
        while True:
            self.frame_event.wait(timeout=2.0)
            with self.lock:
                data = self.jpeg
            if data is None:
                time.sleep(0.2)
                continue
            wait = min_interval - (time.time() - last)
            if wait > 0:
                time.sleep(wait)
            last = time.time()
            yield boundary + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n"


class DetectionLoop(threading.Thread):
    """Round-robins the detector over all cameras' latest frames, so every
    feed gets fresh boxes as fast as the CPU allows without blocking reads."""

    def __init__(self, cameras, detector):
        super().__init__(daemon=True, name="detect-loop")
        self.cameras = cameras
        self.detector = detector

    def run(self):
        last_reload_check = 0.0
        while True:
            # pick up a freshly promoted trainer.py champion without restarting
            if time.time() - last_reload_check > 15:
                last_reload_check = time.time()
                if hasattr(self.detector, "maybe_reload"):
                    self.detector.maybe_reload()

            batch, metas = [], []
            for cam in self.cameras:
                frame, seq = cam.raw, cam.frame_seq
                if frame is None or seq == cam.detected_seq:
                    continue
                batch.append(frame)
                metas.append((cam, seq))
            if not batch:
                time.sleep(0.03)
                continue

            t0 = time.time()
            try:
                if hasattr(self.detector, "detect_batch"):
                    all_dets = self.detector.detect_batch(batch)
                else:
                    all_dets = [self.detector.detect(f) for f in batch]
            except Exception as e:
                print(f"[detect] batch error: {e}")
                time.sleep(0.5)
                continue
            share_ms = (time.time() - t0) * 1000 / len(batch)
            for (cam, seq), dets in zip(metas, all_dets):
                cam.tracker.update(dets, t0)
                cam.det_ms = 0.7 * cam.det_ms + 0.3 * share_ms
                cam.detected_seq = seq


# ---------------------------------------------------------------- people tracking

PEOPLE_CAMERAS_FILE = os.path.join(DATA_DIR, "People_Cameras.txt")

# runtime toggles, mutable via POST /api/people
PEOPLE_CONFIG = {"enabled": True, "boxes": True, "ids": True}


class PersonDetector:
    """Person-only detector on the stock COCO yolov8n weights. The traffic
    champion from trainer.py knows only vehicle classes, so people get their
    own model. imgsz 960: the Nest cam is a wide crowd scene where distant
    people are small."""

    IMGSZ = 960

    def __init__(self):
        from ultralytics import YOLO
        dev = os.environ.get("SENTINEL_DEVICE")
        if dev is None:
            import torch
            dev = "0" if torch.cuda.is_available() else "cpu"
        self.device = dev
        self.model = YOLO(os.path.join(MODELS_DIR, "yolov8n.pt"))
        self.name = f"yolov8n coco/person · {self.IMGSZ}px · " \
                    f"{'cpu' if str(dev) == 'cpu' else 'cuda'}"

    def detect(self, frame):
        results = self.model.predict(
            frame, imgsz=self.IMGSZ, conf=0.25, verbose=False,
            device=self.device, classes=[0], agnostic_nms=True,
        )
        out = []
        for b in results[0].boxes:
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0])
            out.append((x1, y1, x2, y2, "PERSON", float(b.conf)))
        return out


def _id_color(tid):
    """Stable, distinct BGR color per track id (golden-angle hue walk)."""
    hue = int(tid * 47) % 180
    c = cv2.cvtColor(np.uint8([[[hue, 190, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
    return int(c[0]), int(c[1]), int(c[2])


class PeopleCamera(Camera):
    """Camera with person-tuned tracking and richer annotation: per-identity
    colors, motion trails, and detection timestamps. Tuning vs vehicles:
    people move slower (smaller gate headroom), get occluded behind each
    other (longer keep-alive), and false positives are more objectionable
    (3-hit confirmation, higher confidence floor)."""

    def __init__(self, index, cdef, detector):
        super().__init__(index, cdef, detector)
        self.max_width = 960
        self.tracker = Tracker(
            CONFIRM_HITS=3,        # stricter false-positive filter
            DISPLAY_COAST_S=1.0,   # people re-emerge from brief occlusions
            KEEP_ALIVE_S=3.0,      # keep identity through longer occlusions
            DISPLAY_MIN_CONF=0.35,
            SPEED_HEADROOM=0.25,   # people cross frames far slower than cars
        )

    def _annotate(self, frame):
        cfg = PEOPLE_CONFIG
        if not cfg["enabled"]:
            return
        now = time.time()
        trails = self.tracker.trails(now)
        for (x1, y1, x2, y2, label, conf, tid) in self.boxes:
            color = _id_color(tid)
            if cfg["boxes"]:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                pts = trails.get(tid)
                if pts:
                    cv2.polylines(frame, [np.array(pts, dtype=np.int32)],
                                  False, color, 1, cv2.LINE_AA)
            if cfg["ids"]:
                tag = f"ID {tid}  {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                ty = y1 - 5 if y1 > th + 8 else y2 + th + 5
                cv2.rectangle(frame, (x1, ty - th - 4), (x1 + tw + 6, ty + 3),
                              (8, 12, 16), -1)
                cv2.putText(frame, tag, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, color, 1, cv2.LINE_AA)
        stamp = datetime.now().strftime("%H:%M:%S")
        last = (datetime.fromtimestamp(self.last_det_t).strftime("%H:%M:%S")
                if self.last_det_t else "--:--:--")
        bar = f"TRK {stamp}   LAST DET {last}   PERSONS {len(self.boxes)}"
        cv2.rectangle(frame, (0, self.height - 22), (330, self.height), (8, 12, 16), -1)
        cv2.putText(frame, bar, (8, self.height - 7), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (200, 215, 230), 1, cv2.LINE_AA)


class PersonDetectionLoop(threading.Thread):
    def __init__(self, cameras, detector):
        super().__init__(daemon=True, name="people-detect-loop")
        self.cameras = cameras
        self.detector = detector

    def run(self):
        while True:
            worked = False
            for cam in self.cameras:
                if not PEOPLE_CONFIG["enabled"]:
                    continue
                frame, seq = cam.raw, cam.frame_seq
                if frame is None or seq == cam.detected_seq:
                    continue
                t0 = time.time()
                try:
                    dets = self.detector.detect(frame)
                except Exception as e:
                    print(f"[people] detect error: {e}")
                    time.sleep(0.5)
                    continue
                cam.tracker.update(dets, t0)
                took = time.time() - t0
                cam.det_ms = 0.7 * cam.det_ms + 0.3 * took * 1000
                gap = t0 - (cam._prev_det if hasattr(cam, "_prev_det") else t0 - 1)
                cam._prev_det = t0
                cam.track_fps = 0.8 * cam.track_fps + 0.2 * (1.0 / max(gap, 1e-3))
                if dets:
                    cam.last_det_t = t0
                cam.detected_seq = seq
                worked = True
            if not worked:
                time.sleep(0.05)


def load_people_cameras(detector):
    cams = []
    if os.path.exists(PEOPLE_CAMERAS_FILE):
        with open(PEOPLE_CAMERAS_FILE) as f:
            urls = [l.strip() for l in f if l.strip()]
        for i, url in enumerate(urls):
            cdef = {"url": url, "region": "NEST", "code": f"NEST-{i + 1:02d}",
                    "name": f"People Cam {i + 1}", "zone": "People"}
            cams.append(PeopleCamera(i, cdef, None))
    return cams


# ---------------------------------------------------------------- alerts

class AlertLog:
    def __init__(self, cameras):
        self.cameras = cameras
        self.alerts = deque(maxlen=30)
        self._last_state = {}
        threading.Thread(target=self._watch, daemon=True).start()

    def _add(self, sev, cam, msg):
        self.alerts.appendleft({
            "time": datetime.now(timezone.utc).strftime("%H:%M:%S"),
            "sev": sev, "camId": f"CAM-{cam.index + 1:02d}",
            "loc": cam.cam_code, "msg": msg,
        })

    def _watch(self):
        time.sleep(8)
        while True:
            for cam in self.cameras:
                prev = self._last_state.get(cam.index, {"online": None, "n": 0})
                n = len(cam.boxes)
                if cam.online is not prev["online"]:
                    if cam.online:
                        self._add("LOW", cam, "Feed established — stream online")
                    else:
                        self._add("CRIT", cam, "Camera offline — feed lost, reconnecting")
                if cam.online and n >= 8 and prev["n"] < 8:
                    self._add("HIGH", cam, f"Heavy traffic — {n} vehicles in frame")
                elif cam.online and n >= 4 and prev["n"] < 4:
                    self._add("MED", cam, f"Traffic building — {n} vehicles tracked")
                self._last_state[cam.index] = {"online": cam.online, "n": n}
            time.sleep(3)


# ---------------------------------------------------------------- app

import logging
logging.getLogger("werkzeug").setLevel(logging.WARNING)  # snapshot polling floods the access log

app = Flask(__name__)
detector = make_detector()
camera_defs = load_camera_defs()
cameras = [Camera(i, d, detector) for i, d in enumerate(camera_defs)]
alert_log = AlertLog(cameras)

try:
    person_detector = PersonDetector()
    people_cams = load_people_cameras(person_detector)
    print(f"[people] {len(people_cams)} people camera(s) · {person_detector.name}")
except Exception as e:
    print("[people] disabled:", e)
    person_detector, people_cams = None, []


@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "Index.html")


@app.route("/support.js")
def support():
    return send_from_directory(BASE_DIR, "support.js")


@app.route("/video/<int:i>")
def video(i):
    if not 0 <= i < len(cameras):
        return "no such camera", 404
    return Response(cameras[i].mjpeg(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


# Single-frame snapshot. The wall/rail tiles poll this instead of holding
# 9 MJPEG streams open (browsers cap HTTP/1.1 connections at ~6 per host).
@app.route("/frame/<int:i>")
def frame(i):
    if not 0 <= i < len(cameras):
        return "no such camera", 404
    with cameras[i].lock:
        data = cameras[i].jpeg
    if data is None:
        data = _placeholder_jpeg()
    return Response(data, mimetype="image/jpeg",
                    headers={"Cache-Control": "no-store"})


_placeholder = None


def _placeholder_jpeg():
    global _placeholder
    if _placeholder is None:
        img = np.full((240, 352, 3), (13, 9, 6), dtype=np.uint8)
        cv2.putText(img, "ACQUIRING FEED...", (92, 124),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 100, 110), 1, cv2.LINE_AA)
        _placeholder = cv2.imencode(".jpg", img)[1].tobytes()
    return _placeholder


@app.route("/people/video")
def people_video():
    if not people_cams:
        return "no people cameras", 404
    return Response(people_cams[0].mjpeg(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/people/frame")
def people_frame():
    if not people_cams:
        return "no people cameras", 404
    with people_cams[0].lock:
        data = people_cams[0].jpeg
    if data is None:
        data = _placeholder_jpeg()
    return Response(data, mimetype="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.route("/api/people", methods=["GET", "POST"])
def people_api():
    if request.method == "POST":
        body = request.get_json(silent=True) or {}
        for key in ("enabled", "boxes", "ids"):
            if key in body:
                PEOPLE_CONFIG[key] = bool(body[key])
    if not people_cams:
        return jsonify({"available": False})
    cam = people_cams[0]
    metrics = cam.tracker.metrics(time.time())
    metrics["tracking_fps"] = round(cam.track_fps, 1)
    return jsonify({
        "available": True,
        "online": cam.online,
        "res": f"{cam.width}x{cam.height}" if cam.width else "—",
        "streamFps": round(cam.fps_est, 1),
        "detMs": round(cam.det_ms, 1),
        "lastDetection": (datetime.fromtimestamp(cam.last_det_t).strftime("%H:%M:%S")
                          if cam.last_det_t else None),
        "detector": person_detector.name if person_detector else None,
        "config": PEOPLE_CONFIG,
        "metrics": metrics,
    })


@app.route("/api/status")
def status():
    return jsonify({
        "detector": detector.name,
        "cams": [{
            "index": c.index,
            "id": f"CAM-{c.index + 1:02d}",
            "code": c.cam_code,
            "name": c.name_label,
            "zone": c.zone,
            "region": c.region,
            "online": c.online,
            "detections": len(c.boxes),
            "fps": round(c.fps_est, 1),
            "detMs": round(c.det_ms, 1),
            "res": f"{c.width}x{c.height}" if c.width else "—",
        } for c in cameras],
        "alerts": list(alert_log.alerts),
    })


if __name__ == "__main__":
    for cam in cameras:
        cam.start()
    DetectionLoop(cameras, detector).start()
    for cam in people_cams:
        cam.start()
    if people_cams and person_detector:
        PersonDetectionLoop(people_cams, person_detector).start()
    print(f"[server] {len(cameras)} cameras · http://localhost:8000")
    app.run(host="127.0.0.1", port=8000, threaded=True)
