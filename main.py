import torch

# Placeholder: load your trained GTSRB CNN model here
class DummySignModel:
    def __init__(self):
        self.labels = {0: "speed_limit", 1: "stop", 2: "yield", 3: "no_entry"}
    def predict(self, img):
        # Dummy: always return no sign
        return None, 0.0

# Replace DummySignModel() with your actual model, e.g. torch.load('gtsrb_cnn.pt')
sign_model = DummySignModel()

def detect_traffic_signs(frame, model=sign_model):
    """Detect and recognize traffic signs in the frame. Returns (label, confidence, box) or None."""
    # For real use: run a detector (YOLO, Haar, etc.) to get candidate sign regions
    # Here: use a placeholder (no detection)
    # Example: return ("stop", 0.98, (x1, y1, x2, y2))
    return None

def draw_sign_alert(frame, label, conf, box):
    x1, y1, x2, y2 = box
    color = (0, 0, 255) if label == "stop" else (0, 255, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    cv2.putText(frame, f"{label.upper()} {conf:.2f}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(frame, "TRAFFIC SIGN ALERT!", (30, 180), cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 3)
def detect_lanes(frame):
    """Detect lane lines using color and edge filtering, Hough transform. Returns overlay image and warning flag."""
    # Convert to grayscale and blur
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # Edge detection
    edges = cv2.Canny(blur, 50, 150)
    h, w = frame.shape[:2]
    # Mask region of interest (bottom half)
    mask = np.zeros_like(edges)
    polygon = np.array([[
        (int(w*0.1), h), (int(w*0.45), int(h*0.6)),
        (int(w*0.55), int(h*0.6)), (int(w*0.9), h)
    ]], np.int32)
    cv2.fillPoly(mask, polygon, 255)
    masked_edges = cv2.bitwise_and(edges, mask)
    # Hough transform to find lines
    lines = cv2.HoughLinesP(masked_edges, 1, np.pi/180, threshold=50, minLineLength=60, maxLineGap=150)
    overlay = frame.copy()
    lane_departure = False
    if lines is not None:
        left_lines, right_lines = [], []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            slope = (y2 - y1) / (x2 - x1 + 1e-6)
            if slope < -0.5:
                left_lines.append(line[0])
            elif slope > 0.5:
                right_lines.append(line[0])
        # Draw lines
        for x1, y1, x2, y2 in left_lines:
            cv2.line(overlay, (x1, y1), (x2, y2), (0, 255, 0), 5)
        for x1, y1, x2, y2 in right_lines:
            cv2.line(overlay, (x1, y1), (x2, y2), (0, 255, 0), 5)
        # Lane departure: if no left or right lines
        if len(left_lines) == 0 or len(right_lines) == 0:
            lane_departure = True
    return overlay, lane_departure
"""
Blind-Spot Detector (simple prototype)
- Uses YOLOv8 (ultralytics) pretrained model to detect objects.
- Marks a configurable ROI (left or right), and raises an alert if vehicles/persons persist in that ROI.
Run:
    python main.py --source 0 --side right
    python main.py --source path/to/video.mp4 --side left
"""

import argparse
import time
import cv2
import numpy as np
from ultralytics import YOLO
import sqlite3
import datetime


# --- Simple SQLite helpers (inlined so this file is standalone) ---
def init_db(db_path: str = "blindspot.db"):
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            event_type TEXT,
            frame INTEGER,
            details TEXT,
            snapshot_path TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def log_event(event_type: str, frame: int, details: str = None, snapshot_path: str = None, db_path: str = "blindspot.db"):
    ts = datetime.datetime.utcnow().isoformat()
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute(
        "INSERT INTO events (timestamp, event_type, frame, details, snapshot_path) VALUES (?, ?, ?, ?, ?)",
        (ts, event_type, frame, details, snapshot_path),
    )
    conn.commit()
    conn.close()

# ------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=str, default="0",
                   help="camera index (0) or path to video file")
    p.add_argument("--side", choices=["left", "right"], default="right",
                   help="which side is the blind spot")
    p.add_argument("--conf", type=float, default=0.35,
                   help="confidence threshold for detections")
    p.add_argument("--persist", type=int, default=3,
                   help="consecutive frames a detection must appear in ROI to trigger an alert")
    p.add_argument("--save", action="store_true",
                   help="save frames when alert occurs")
    return p.parse_args()


def make_roi(frame_shape, side="right"):
    """Return ROI rectangle as (x1,y1,x2,y2) in pixels.
       Default ROI is a fraction of the frame; tune these fractions for your camera.
    """
    h, w = frame_shape[:2]
    if side == "right":
        # tune these fractions if needed
        x1 = int(w * 0.55)
        y1 = int(h * 0.30)
        x2 = int(w * 0.98)
        y2 = int(h * 0.95)
    else:  # left
        x1 = int(w * 0.02)
        y1 = int(h * 0.30)
        x2 = int(w * 0.45)
        y2 = int(h * 0.95)
    return x1, y1, x2, y2


def main():
    # Traffic sign alert cooldown
    sign_cooldown = 60
    last_sign_frame = -999
    # Parameters for forward collision warning
    fcw_classes = {"car", "truck", "bus"}
    fcw_min_box_height = 0.35  # fraction of frame height (tune for your camera)
    fcw_center_xmin = 0.35  # fraction of width for center region
    fcw_center_xmax = 0.65
    fcw_cooldown = 30
    last_fcw_frame = -999
    args = parse_args()

    # initialize database
    init_db()

    # parse source: if numeric string like "0" -> int 0 (webcam)
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print("ERROR: Cannot open source:", args.source)
        return

    # Load model (will download yolov8n.pt if not present)
    print("Loading YOLO model (this may download weights if first run)...")
    model = YOLO("yolov8n.pt")  # tiny/nano models for speed: yolov8n, yolov8s etc.

    # target classes in COCO we care about for blind spot (tweak if desired)
    target_classes = {"car", "truck", "bus", "motorcycle", "bicycle", "person"}

    frame_idx = 0
    persist_frames = 0
    last_alert_frame = -999
    alert_cooldown = 30  # frames before new alert allowed

    save_dir = "alerts"
    if args.save:
        import os
        os.makedirs(save_dir, exist_ok=True)

    print("Press 'q' to quit, 's' to save a snapshot, 'p' to pause/resume.")

    paused = False
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("End of stream or cannot fetch frame.")
                break
            frame_idx += 1

        # Lane detection overlay
        lane_overlay, lane_departure = detect_lanes(frame)
        frame = cv2.addWeighted(frame, 0.7, lane_overlay, 0.3, 0)

        # Traffic sign recognition
        sign_result = detect_traffic_signs(frame)
        sign_alert = False
        if sign_result:
            label, conf, box = sign_result
            # Only alert for critical signs
            if label in ("stop", "speed_limit") and (frame_idx - last_sign_frame) > sign_cooldown:
                draw_sign_alert(frame, label, conf, box)
                print(f"[{time.strftime('%H:%M:%S')}] Traffic sign detected: {label} (frame {frame_idx})!")
                last_sign_frame = frame_idx
                sign_alert = True
                try:
                    import winsound
                    winsound.Beep(2000, 300)
                except Exception:
                    pass
                # save and log sign event
                if args.save:
                    fname = f"{save_dir}/sign_{label}_{frame_idx}.jpg"
                    cv2.imwrite(fname, frame)
                    log_event("traffic_sign", frame_idx, details=f"label={label},conf={conf}", snapshot_path=fname)
                else:
                    log_event("traffic_sign", frame_idx, details=f"label={label},conf={conf}")

        # prepare ROI for this frame
        roi_x1, roi_y1, roi_x2, roi_y2 = make_roi(frame.shape, args.side)

        # lightly shade ROI (visual aid)
        overlay = frame.copy()
        cv2.rectangle(overlay, (roi_x1, roi_y1), (roi_x2, roi_y2), (0, 255, 255), -1)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

        # Run detector on the frame
        results = model(frame, conf=args.conf)[0]
        detections_in_roi = []
        names = model.names
        boxes = results.boxes
        fcw_triggered = False
        if boxes is not None and len(boxes) > 0:
            xyxys = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            for (bx1, by1, bx2, by2), conf, cls_id in zip(xyxys, confs, cls_ids):
                try:
                    label = names[int(cls_id)]
                except Exception:
                    label = names.get(int(cls_id), str(cls_id))
                cx = int((bx1 + bx2) / 2)
                cy = int((by1 + by2) / 2)
                ibx1, iby1, ibx2, iby2 = int(bx1), int(by1), int(bx2), int(by2)
                in_roi = (cx >= roi_x1 and cx <= roi_x2 and cy >= roi_y1 and cy <= roi_y2)
                if label in target_classes:
                    color = (0, 0, 255) if in_roi else (0, 200, 0)
                    cv2.rectangle(frame, (ibx1, iby1), (ibx2, iby2), color, 2)
                    cv2.putText(frame, f"{label} {conf:.2f}", (ibx1, max(iby1 - 6, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                else:
                    cv2.rectangle(frame, (ibx1, iby1), (ibx2, iby2), (100, 255, 100), 1)
                if in_roi and label in target_classes:
                    detections_in_roi.append((ibx1, iby1, ibx2, iby2, label, conf))

                # Forward Collision Warning logic
                if label in fcw_classes:
                    box_h = iby2 - iby1
                    box_h_frac = box_h / frame.shape[0]
                    box_cx_frac = cx / frame.shape[1]
                    # Check if in center region and close (large box)
                    if (fcw_center_xmin <= box_cx_frac <= fcw_center_xmax and
                        box_h_frac >= fcw_min_box_height and
                        (frame_idx - last_fcw_frame) > fcw_cooldown):
                        fcw_triggered = True
                        last_fcw_frame = frame_idx

        # simple persistence logic: require N consecutive frames to avoid flicker
        if len(detections_in_roi) > 0:
            persist_frames += 1
        else:
            persist_frames = 0

        # Trigger alert if persistent and cooldown passed
        if persist_frames >= args.persist and (frame_idx - last_alert_frame) > alert_cooldown:
            last_alert_frame = frame_idx
            cv2.putText(frame, "!!! BLIND SPOT ALERT !!!", (30, 60),
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 255), 3)
            print(f"[{time.strftime('%H:%M:%S')}] Blind spot detected (frame {frame_idx})!")
            if args.save:
                fname = f"{save_dir}/alert_{frame_idx}.jpg"
                cv2.imwrite(fname, frame)
                print("Saved alert snapshot to", fname)
                # log event with snapshot
                log_event("blind_spot", frame_idx, details=f"side={args.side}", snapshot_path=fname)
            else:
                log_event("blind_spot", frame_idx, details=f"side={args.side}")
            try:
                import winsound
                winsound.Beep(1000, 300)
            except Exception:
                pass

        # Forward Collision Warning alert
        if fcw_triggered:
            cv2.putText(frame, "FORWARD COLLISION WARNING!", (30, 140),
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 255), 3)
            print(f"[{time.strftime('%H:%M:%S')}] Forward collision risk detected (frame {frame_idx})!")
            try:
                import winsound
                winsound.Beep(1500, 300)
            except Exception:
                pass
            log_event("fcw", frame_idx, details="forward_risk")

        # Lane departure warning
        if lane_departure:
            cv2.putText(frame, "LANE DEPARTURE WARNING!", (30, 100),
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 165, 255), 3)
            log_event("lane_departure", frame_idx, details="no_left_or_right_line")

        # Info overlays
        cv2.rectangle(frame, (roi_x1, roi_y1), (roi_x2, roi_y2), (0, 155, 255), 2)
        cv2.putText(frame, f"Side: {args.side}  Persist: {persist_frames}/{args.persist}",
                    (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("BlindSpotDetector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            cv2.imwrite(f"snapshot_{frame_idx}.jpg", frame)
            print("Saved snapshot.")
        elif key == ord("p"):
            paused = not paused
            print("Paused" if paused else "Resuming")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main() 