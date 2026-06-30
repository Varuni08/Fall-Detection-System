import cv2
import numpy as np
from ultralytics import YOLO
import time
from datetime import datetime

# Load YOLOv8 pose model
model = YOLO("yolov8n-pose.pt")

# Log file
LOG_FILE = "fall_alerts.txt"

def log_fall(person_id):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, "a") as f:
        f.write(f"[{timestamp}] FALL DETECTED — Person {person_id}\n")
    print(f"[ALERT] Fall detected at {timestamp}")

def get_keypoints(result):
    if result.keypoints is None:
        return None
    kps = result.keypoints.xy.cpu().numpy()
    conf = result.keypoints.conf.cpu().numpy() if result.keypoints.conf is not None else None
    return kps, conf

def is_fallen(keypoints):
    left_shoulder = keypoints[5]
    right_shoulder = keypoints[6]
    left_hip = keypoints[11]
    right_hip = keypoints[12]
    left_ankle = keypoints[15]
    right_ankle = keypoints[16]

    shoulder_mid_y = (left_shoulder[1] + right_shoulder[1]) / 2
    hip_mid_y = (left_hip[1] + right_hip[1]) / 2
    ankle_mid_y = (left_ankle[1] + right_ankle[1]) / 2

    vertical_span = abs(ankle_mid_y - shoulder_mid_y)
    horizontal_span = abs(left_shoulder[0] - right_shoulder[0])

    if vertical_span < horizontal_span * 1.2:
        return True
    if abs(shoulder_mid_y - hip_mid_y) < 40:
        return True

    return False

def get_confidence(boxes, i):
    if boxes is not None and i < len(boxes):
        conf = boxes.conf[i].cpu().numpy()
        return float(conf)
    return 0.0

def run(source="test_video.mp4"):
    cap = cv2.VideoCapture(source)

    # track who already had fall logged to avoid spam
    fall_logged = {}
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        results = model(frame, verbose=False)

        for result in results:
            out = get_keypoints(result)
            if out is None:
                continue
            kps_all, _ = out

            for i, kps in enumerate(kps_all):
                fallen = is_fallen(kps)
                conf = get_confidence(result.boxes, i)
                conf_pct = int(conf * 100)

                label = f"FALLEN ({conf_pct}%)" if fallen else f"OK ({conf_pct}%)"
                color = (0, 0, 255) if fallen else (0, 255, 0)

                # log fall once per person per 60 frames (~2 seconds)
                person_key = f"person_{i}"
                if fallen:
                    last_logged = fall_logged.get(person_key, -999)
                    if frame_count - last_logged > 60:
                        log_fall(i)
                        fall_logged[person_key] = frame_count

                if result.boxes is not None and i < len(result.boxes):
                    box = result.boxes.xyxy[i].cpu().numpy().astype(int)
                    cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)
                    cv2.putText(frame, label, (box[0], box[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        annotated = results[0].plot(boxes=False)

        # overlay frame count
        cv2.putText(annotated, f"Frame: {frame_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Fall Detection", annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run(source="test_video.mp4")