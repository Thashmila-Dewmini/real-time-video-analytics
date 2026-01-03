import cv2
import yaml
from ultralytics import YOLO

# Load config
with open("../configs/roi_config.yaml", "r") as f:
    config = yaml.safe_load(f)

ROIS = config["rois"]
CONF_THRESHOLD = config["confidence_threshold"]

# Load model
model = YOLO("../models/yolov8n.pt")

# Video
cap = cv2.VideoCapture("../data/sample3.mp4")

if not cap.isOpened():
    print("Video not opened")
    exit()

# Optimization params : reduce computation load
FRAME_SKIP = 2   # process every 2nd frame
RESIZE_WIDTH = 960  # resize frames for faster inference (every frame to be 960 pixels wide)

frame_count = 0  # used for frame skipping
roi_id_memory = {roi["name"]: set() for roi in ROIS}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Frame skipping logic
    # Improves FPS(Frame Per Sec) significantly
    frame_count += 1
    if frame_count % FRAME_SKIP != 0:   # Skips intermedicate frames
        continue

    # Resize frame for speed
    h, w, _ = frame.shape  # (height, width, channels)
    scale = RESIZE_WIDTH / w  # Shrink everything to (960/w)% of its original size
    frame = cv2.resize(frame, (RESIZE_WIDTH, int(h * scale)))  # int(h * scale)): height

    results = model.track(
        frame,
        persist=True,
        conf=CONF_THRESHOLD,
        iou=0.5  # overlap threshold for detections
    )

    roi_counts = {roi["name"]: 0 for roi in ROIS}

    for box in results[0].boxes:
        if box.id is None:
            continue

        track_id = int(box.id[0])  # unique person ID
        cls_id = int(box.cls[0])

        if cls_id != 0:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        center_y = (y1 + y2) // 2

        for roi in ROIS:
            roi_name = roi["name"]

            if roi["y_min"] < center_y < roi["y_max"]:
                roi_counts[roi_name] += 1

                # Adds tracking ID to a set
                # Ensures, same person counted only once and works across frames
                roi_id_memory[roi_name].add(track_id)

    annotated_frame = results[0].plot()

    # Draw ROIs and stats
    for idx, roi in enumerate(ROIS):
        cv2.rectangle(
            annotated_frame,
            (0, roi["y_min"]),
            (annotated_frame.shape[1], roi["y_max"]),
            (0, 255 - idx * 60, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            f"{roi['name']} (live): {roi_counts[roi['name']]} | unique: {len(roi_id_memory[roi['name']])}",
            (20, 40 + idx * 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    cv2.imshow("Optimized ROI Analytics", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
