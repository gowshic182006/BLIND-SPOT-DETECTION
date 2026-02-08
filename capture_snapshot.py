import cv2
import os
import numpy as np
from ultralytics import YOLO

# This helper captures one frame from webcam (or fallback to first frame of video if webcam not available), runs the same overlays
# as main.py (lane detection + YOLO boxes + ROI) and saves a single annotated image for use in reports.

SAVE_PATH = os.path.join("alerts", "scan_output.jpg")
MODEL_PATH = "yolov8n.pt"

if __name__ == "__main__":
    os.makedirs("alerts", exist_ok=True)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        # try opening sample video file if present
        if os.path.exists("test.mp4"):
            cap = cv2.VideoCapture("test.mp4")
    if not cap.isOpened():
        # create a synthetic placeholder image
        frame = np.full((480, 640, 3), 50, dtype=np.uint8)
        cv2.putText(frame, "No camera available", (80, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200,200,200), 2)
        cv2.imwrite(SAVE_PATH, frame)
        print("Saved placeholder image to", SAVE_PATH)
    else:
        ret, frame = cap.read()
        cap.release()
        if not ret:
            frame = np.full((480, 640, 3), 50, dtype=np.uint8)
            cv2.putText(frame, "No frame read", (80, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200,200,200), 2)
            cv2.imwrite(SAVE_PATH, frame)
            print("Saved placeholder (no frame) to", SAVE_PATH)
        else:
            # run YOLO inference
            try:
                model = YOLO(MODEL_PATH)
                results = model(frame, conf=0.35)[0]
                boxes = results.boxes
                if boxes is not None and len(boxes) > 0:
                    xyxys = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()
                    cls_ids = boxes.cls.cpu().numpy().astype(int)
                    names = model.names
                    for (bx1, by1, bx2, by2), conf, cls_id in zip(xyxys, confs, cls_ids):
                        label = names.get(int(cls_id), str(cls_id))
                        cv2.rectangle(frame, (int(bx1), int(by1)), (int(bx2), int(by2)), (0,0,255), 2)
                        cv2.putText(frame, f"{label} {conf:.2f}", (int(bx1), max(int(by1)-6,12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
            except Exception as e:
                print("YOLO inference failed:", e)
            # lane overlay (simple)
            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                blur = cv2.GaussianBlur(gray, (5,5), 0)
                edges = cv2.Canny(blur, 50, 150)
                h, w = frame.shape[:2]
                mask = np.zeros_like(edges)
                polygon = np.array([[
                    (int(w*0.1), h), (int(w*0.45), int(h*0.6)),
                    (int(w*0.55), int(h*0.6)), (int(w*0.9), h)
                ]], np.int32)
                cv2.fillPoly(mask, polygon, 255)
                masked_edges = cv2.bitwise_and(edges, mask)
                lines = cv2.HoughLinesP(masked_edges, 1, np.pi/180, threshold=50, minLineLength=60, maxLineGap=150)
                overlay = frame.copy()
                if lines is not None:
                    for line in lines:
                        x1,y1,x2,y2 = line[0]
                        cv2.line(overlay, (x1,y1), (x2,y2), (0,255,0), 3)
                frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
            except Exception as e:
                print("Lane overlay failed:", e)
            cv2.imwrite(SAVE_PATH, frame)
            print("Saved annotated scan to", SAVE_PATH)
