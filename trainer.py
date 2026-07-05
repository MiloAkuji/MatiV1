# SENTINEL trainer — self-improving vehicle detector.
#
# Runs an endless improvement loop on the GPU (RTX 4080 Super):
#
#   1. HARVEST  grab fresh frames from every camera in Data/NY_Cameras.txt
#   2. LABEL    a big frozen teacher (YOLOv8x @ 1280px + test-time aug)
#               auto-annotates the frames — it sees far more than the
#               small live model, especially tiny distant vehicles
#   3. TRAIN    fine-tune the yolov8n student on the growing dataset,
#               starting from the current champion weights
#   4. PROMOTE  candidate and champion are both scored on the same
#               held-out val split; the winner becomes
#               models/traffic_yolov8n.pt — server.py hot-reloads it live
#
# The dataset accumulates across cycles (day, dusk, night, weather...), so
# the longer it runs the better the student gets. Leave it running all day:
#
#   python trainer.py
#
# Quick pipeline check (2 frames/cam, 2 epochs, 1 cycle):
#
#   python trainer.py --smoke
#
# The teacher never changes, so pseudo-label quality is stable — the student
# converges toward "what YOLOv8x sees on these exact cameras" and cannot
# drift from its own mistakes.

import argparse
import hashlib
import json
import os
import shutil
import time
from datetime import datetime

import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CAMERAS_FILE = os.path.join(BASE_DIR, "Data", "NY_Cameras.txt")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# OpenCV's Windows path handling and ultralytics' yaml parsing both choke on
# non-ASCII characters (this project lives under ".../máti/..."), so the
# dataset and training runs go to an ASCII-safe folder in the user profile.
if BASE_DIR.isascii():
    _DATA_HOME = BASE_DIR
else:
    _DATA_HOME = os.path.join(os.path.expanduser("~"), "sentinel_training")
DATASET_DIR = os.path.join(_DATA_HOME, "dataset")
RUNS_DIR = os.path.join(_DATA_HOME, "runs")
STATE_FILE = os.path.join(DATASET_DIR, "state.json")
DATA_YAML = os.path.join(DATASET_DIR, "data.yaml")

TEACHER_WEIGHTS = os.path.join(MODELS_DIR, "yolov8x.pt")
STUDENT_BASE = os.path.join(MODELS_DIR, "yolov8n.pt")
CHAMPION = os.path.join(MODELS_DIR, "traffic_yolov8n.pt")

COCO_TO_LOCAL = {2: 0, 3: 1, 5: 2, 7: 3}
CLASS_NAMES = ["car", "motorcycle", "bus", "truck"]

TEACHER_IMGSZ = 1280
TEACHER_CONF = 0.30
STUDENT_IMGSZ = 640
VAL_FRACTION_MOD = 8          # 1 in 8 harvested frames goes to the val split
KEEP_EMPTY_PROB = 0.3         # keep some vehicle-free frames as negatives
MIN_TRAIN_IMAGES = 150        # don't bother training before this many


# ---------------------------------------------------------------- helpers

def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"cycle": 0, "history": []}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def dataset_dirs():
    for split in ("train", "val"):
        os.makedirs(os.path.join(DATASET_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(DATASET_DIR, "labels", split), exist_ok=True)


def write_data_yaml():
    with open(DATA_YAML, "w", encoding="utf-8") as f:
        f.write(f"path: {DATASET_DIR}\n"
                "train: images/train\n"
                "val: images/val\n"
                f"nc: {len(CLASS_NAMES)}\n"
                f"names: {CLASS_NAMES}\n")


def count_images(split):
    d = os.path.join(DATASET_DIR, "images", split)
    return len([f for f in os.listdir(d) if f.endswith(".jpg")]) if os.path.isdir(d) else 0


def split_for(fname):
    h = int(hashlib.md5(fname.encode()).hexdigest(), 16)
    return "val" if h % VAL_FRACTION_MOD == 0 else "train"


def ensure_val_split(min_val):
    """Early on, the hash split can leave val short — top it up from train."""
    need = min_val - count_images("val")
    if need <= 0:
        return
    train_imgs = sorted(os.listdir(os.path.join(DATASET_DIR, "images", "train")))
    for fname in train_imgs[:max(need, 0)]:
        for kind, ext in (("images", ".jpg"), ("labels", ".txt")):
            src = os.path.join(DATASET_DIR, kind, "train",
                               fname.replace(".jpg", ext))
            dst = os.path.join(DATASET_DIR, kind, "val",
                               fname.replace(".jpg", ext))
            if os.path.exists(src):
                shutil.move(src, dst)


# ---------------------------------------------------------------- harvest

def harvest(urls, per_cam, spacing_frames=45):
    """Sample frames from each camera, spaced ~spacing_frames apart in video
    time so one harvest doesn't collect near-identical images."""
    new_files = []
    for url in urls:
        code = url.split("/rtplive/")[-1].split("/")[0]
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            log(f"harvest: {code} failed to open, skipping")
            continue
        got, n, prev = 0, 0, None
        deadline = time.time() + 90
        while got < per_cam and time.time() < deadline:
            ok, frame = cap.read()
            if not ok:
                break
            if n % spacing_frames == 0:
                small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36))
                if prev is not None and cv2.absdiff(small, prev).mean() < 2.0:
                    n += 1
                    continue  # camera frozen / no change — skip duplicate
                prev = small
                fname = f"{code}_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
                split = split_for(fname)
                path = os.path.join(DATASET_DIR, "images", split, fname)
                if cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                    new_files.append((split, fname))
                    got += 1
                else:
                    log(f"harvest: imwrite FAILED for {path}")
            n += 1
        cap.release()
        log(f"harvest: {code} +{got} frames")
    return new_files


# ---------------------------------------------------------------- labeling

def auto_label(new_files, device):
    """Teacher model annotates the freshly harvested frames."""
    import random

    from ultralytics import YOLO
    teacher = YOLO(TEACHER_WEIGHTS)
    kept = dropped = boxes_total = 0
    for split, fname in new_files:
        img_path = os.path.join(DATASET_DIR, "images", split, fname)
        lbl_path = os.path.join(DATASET_DIR, "labels", split,
                                fname.replace(".jpg", ".txt"))
        res = teacher.predict(
            img_path, imgsz=TEACHER_IMGSZ, conf=TEACHER_CONF, device=device,
            classes=list(COCO_TO_LOCAL.keys()), agnostic_nms=True,
            augment=True, verbose=False,
        )[0]
        lines = []
        for b in res.boxes:
            cx, cy, w, h = (float(v) for v in b.xywhn[0])
            lines.append(f"{COCO_TO_LOCAL[int(b.cls)]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        if not lines and random.random() > KEEP_EMPTY_PROB:
            os.remove(img_path)          # mostly skip empty frames,
            dropped += 1                 # keep ~30% as negatives
            continue
        with open(lbl_path, "w") as f:
            f.write("\n".join(lines))
        kept += 1
        boxes_total += len(lines)
    del teacher                          # free VRAM before training
    _cuda_flush()
    log(f"label: {kept} frames labeled ({boxes_total} vehicles), "
        f"{dropped} empty frames dropped")
    return kept


def _cuda_flush():
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- training

def evaluate(weights, device):
    from ultralytics import YOLO
    m = YOLO(weights).val(data=DATA_YAML, imgsz=STUDENT_IMGSZ, device=device,
                          verbose=False, plots=False)
    _cuda_flush()
    return float(m.box.map)              # mAP50-95


def train_cycle(epochs, device, batch):
    from ultralytics import YOLO
    src = CHAMPION if os.path.exists(CHAMPION) else STUDENT_BASE
    log(f"train: {epochs} epochs from {os.path.basename(src)} "
        f"on {count_images('train')} images (device {device})")
    model = YOLO(src)
    model.train(
        data=DATA_YAML, epochs=epochs, imgsz=STUDENT_IMGSZ, batch=batch,
        device=device, project=RUNS_DIR, name="latest", exist_ok=True,
        lr0=0.002, lrf=0.05, workers=2, plots=False, verbose=False,
    )
    del model
    _cuda_flush()
    return os.path.join(RUNS_DIR, "latest", "weights", "best.pt")


def promote(candidate_weights):
    """Atomic replace so the live server never reads a half-written file."""
    tmp = CHAMPION + ".tmp"
    shutil.copyfile(candidate_weights, tmp)
    os.replace(tmp, CHAMPION)


# ---------------------------------------------------------------- main loop

def run_cycle(state, args, urls, device):
    cycle = state["cycle"] + 1
    log(f"===== cycle {cycle} =====")

    new_files = harvest(urls, per_cam=args.per_cam)
    labeled = auto_label(new_files, device)
    ensure_val_split(args.min_val)
    train_n, val_n = count_images("train"), count_images("val")
    log(f"dataset: {train_n} train / {val_n} val images")

    entry = {"cycle": cycle, "time": datetime.now().isoformat(timespec="seconds"),
             "harvested": labeled, "train_imgs": train_n, "promoted": False}

    if train_n < args.min_train or val_n < args.min_val:
        log(f"not enough data yet (need {args.min_train} train / {args.min_val} val) — "
            "harvesting more next cycle")
    else:
        best = train_cycle(args.epochs, device, args.batch)
        cand_map = evaluate(best, device)
        champ = CHAMPION if os.path.exists(CHAMPION) else STUDENT_BASE
        champ_map = evaluate(champ, device)
        entry["candidate_map"] = round(cand_map, 4)
        entry["champion_map"] = round(champ_map, 4)
        log(f"eval: candidate mAP50-95 {cand_map:.4f} vs champion {champ_map:.4f}")
        if cand_map > champ_map:
            promote(best)
            entry["promoted"] = True
            log(f"PROMOTED — {os.path.basename(CHAMPION)} updated, "
                "live server hot-reloads it within ~30s")
        else:
            log("candidate did not beat champion — keeping current model")

    state["cycle"] = cycle
    state["history"].append(entry)
    save_state(state)


def main():
    ap = argparse.ArgumentParser(description="SENTINEL continuous trainer")
    ap.add_argument("--per-cam", type=int, default=8,
                    help="frames harvested per camera per cycle")
    ap.add_argument("--epochs", type=int, default=30,
                    help="fine-tune epochs per cycle")
    ap.add_argument("--batch", type=int, default=-1,
                    help="batch size (-1 = auto-fit to VRAM)")
    ap.add_argument("--cycles", type=int, default=0,
                    help="stop after N cycles (0 = run forever)")
    ap.add_argument("--pause", type=int, default=120,
                    help="seconds between cycles")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny end-to-end test: 2 frames/cam, 2 epochs, 1 cycle")
    args = ap.parse_args()
    args.min_train, args.min_val = MIN_TRAIN_IMAGES, 10
    if args.smoke:
        args.per_cam, args.epochs, args.cycles, args.pause = 3, 2, 1, 0
        args.min_train, args.min_val = 5, 2

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available — install the GPU build of torch:\n"
                         "  pip install torch torchvision --index-url "
                         "https://download.pytorch.org/whl/cu128")
    device = 0
    log(f"GPU: {torch.cuda.get_device_name(0)}")

    with open(CAMERAS_FILE) as f:
        urls = [l.strip() for l in f if l.strip()]
    dataset_dirs()
    write_data_yaml()
    state = load_state()
    log(f"resuming at cycle {state['cycle']} · "
        f"{count_images('train')} train images on disk")

    while True:
        try:
            run_cycle(state, args, urls, device)
        except KeyboardInterrupt:
            log("stopped by user")
            break
        except Exception as e:
            log(f"cycle failed ({e!r}) — retrying in 60s")
            time.sleep(60)
            continue
        if args.cycles and state["cycle"] >= args.cycles:
            break
        if args.pause:
            log(f"pausing {args.pause}s before next cycle")
            time.sleep(args.pause)


if __name__ == "__main__":
    main()
