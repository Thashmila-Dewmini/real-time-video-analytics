import cv2
from ultralytics import YOLO

model = YOLO("models/yolov8n.pt")

cap = cv2.VideoCapture("data/sample1.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True)

    person_count = 0

    for box in results[0].boxes:  # .boxes -> all detected object bounding boxes
        cls_id = int(box.cls[0])
        # box.cls → tensor containing class ID
        # [0] → first value

        if cls_id == 0: # 0 = person , 2 = car, 5 = bus 
            person_count += 1

    
    annotated_frame = results[0].plot()

    cv2.putText(
        annotated_frame,
        f"Persons: {person_count}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("People Counting", annotated_frame)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()