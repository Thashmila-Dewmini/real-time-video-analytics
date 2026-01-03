import cv2
from ultralytics import YOLO

model = YOLO('models/yolov8n.pt')

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    result = model.track(frame, persist=True)
    # model.track()
    # - Performs object detection + object tracking
    # - Assigns a unique ID to each detected object
    # - Keeps the same ID for the same object across frames
    # persist=True : Tells YOLO to remember objects from previous frames

    annotated_frame = result[0].plot()

    cv2.imshow("Tracking with IDs", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()