import cv2
from ultralytics import YOLO
# This library handles: Model loading, Object detection, Bounding boxes, Class labels, Confidence scores
# YOLOv8 is pre-trained model

model = YOLO("models/yolov8n.pt")
# yolov8n.pt means: n = nano model, Fastest and lightweight, Lower accuracy than larger models (s, m, l, x)
# Trained on the COCO dataset

cap = cv2.VideoCapture("data/sample1.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame) # Sends the current video frame to the YOLO model.
    # results is a list (even for one image).

    annotated_frame = results[0].plot() # Draw bounding boxes and labels
    # results [0] -> Since you passed one frame, YOLO returns a list of length 1 and results[0] contains detection results for that frame.

    cv2.imshow("YOLO Detection", annotated_frame)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Video Frame -> YOLO Model -> Object Detection -> Bounding Boxes + Labels -> Annotated Frame -> Display