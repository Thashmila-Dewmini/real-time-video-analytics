import cv2
import yaml   # to read configuration from a .yaml file
from ultralytics import YOLO

# Load config
with open("../configs/roi_config.yaml", "r") as f:   # open the yaml file
    config = yaml.safe_load(f)   # converts yaml in to a python dictionary

ROIS = config["rois"]  # list of ROI definitions
CONF_THRESHOLD = config["confidence_threshold"]  # minimum confidence required for detection

# Load model
model = YOLO("../models/yolov8n.pt")

# Open video
cap = cv2.VideoCapture("../data/sample3.mp4")

if not cap.isOpened():
    print("Video not opened")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True)

    roi_counts = {roi["name"]: 0 for roi in ROIS}  # Creates a dictionary

    for box in results[0].boxes:
        if box.id is None:
            continue

        cls_id = int(box.cls[0])
        conf = float(box.conf[0])

        if cls_id != 0 or conf < CONF_THRESHOLD:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        center_y = (y1 + y2) // 2

        for roi in ROIS:   # If person’s center lies inside an ROI, increase ROI count
            if roi["y_min"] < center_y < roi["y_max"]:
                roi_counts[roi["name"]] += 1

    annotated_frame = results[0].plot()

    # Draw ROIs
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
            f"{roi['name']}: {roi_counts[roi['name']]}",
            (20, 40 + idx * 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    cv2.imshow("Multi-ROI People Analytics", annotated_frame)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
