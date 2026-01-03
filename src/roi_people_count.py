import cv2
from ultralytics import YOLO

# Load model
model = YOLO("../models/yolov8n.pt")

cap = cv2.VideoCapture('../data/sample3.mp4')

# ROI(Region of Interest) boundaries - counte only the people inside this region
ROI_Y_MIN = 200  # top boundary
ROI_Y_MAX = 450  # bottom boundary

CONF_THRESHOLD = 0.5   # minimum confidence require to accept a detection

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True)

    roi_person_count = 0

    for box in results[0].boxes:
        if box.id is None:
            continue

        cls_id = int(box.cls[0])
        confidence = float(box.conf[0])   # detection confidence score

        if cls_id != 0 or confidence < CONF_THRESHOLD:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        center_y = (y1 + y2) // 2

        # Check if person is inside ROI 
        if ROI_Y_MIN < center_y < ROI_Y_MAX:
            roi_person_count += 1

    annotated_frame = results[0].plot()

    cv2.rectangle(
        annotated_frame,
        (0, ROI_Y_MIN),
        (annotated_frame.shape[1], ROI_Y_MAX),
        (0, 255, 255),
        2
    )

    # Show count
    cv2.putText(
        annotated_frame,
        f"ROI Persons: {roi_person_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("ROI-based People Counting", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
