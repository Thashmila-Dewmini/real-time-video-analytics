import cv2
from ultralytics import YOLO

model = YOLO("models/yolov8n.pt")
cap = cv2.VideoCapture("data/sample2.mp4")

line_y = 300         # Horizontal line at y=300 pixels
# Entry - crossing the line downward
# Exit - crossing the line upward
entry_count = 0      
exit_count = 0       

track_history = {}   # store previous y position of each tracked person

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True)

    # Draw counting line
    cv2.line(frame, (0, line_y), (frame.shape[1], line_y), (255, 0, 0), 2)
    # From left (0, line_y) , To right (frame width, line_y) , color blue (255, 0, 0), thickness - 2

    for box in results[0].boxes:
        if box.id is None:    # YOLO detects an object but can't assign an ID, and ignored them
            continue          

        track_id = int(box.id[0])  # Extract tracking ID
        cls_id = int(box.cls[0])   # Extract class ID

        if cls_id != 0:  # Ignore non-person obj 
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])    # (x1, y1): top-left corner , (x2, y2): bottom-right corner
        center_y = (y1 + y2) // 2  # vertical center of the person (to check whether the person crossed the line)

        if track_id not in track_history:      # first time appears the person and save their current vertical position
            track_history[track_id] = center_y
        else:
            prev_y = track_history[track_id]  # retrieves previous center position of the same person

            # Entry
            if prev_y < line_y and center_y >= line_y:    # person moves from the above the line to below, counted as entry
                entry_count += 1

            # Exit
            elif prev_y > line_y and center_y <= line_y:  # person moves from below the line to above, counted as exit
                exit_count += 1
            
            track_history[track_id] = center_y  # save current position

    
    annotated_frame = results[0].plot()

    cv2.putText(annotated_frame, f"Entry: {entry_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(annotated_frame, f"Exit: {exit_count}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    cv2.imshow("Entry Exit Counter", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()