import cv2

video_path = "data/sample1.mp4"

cap = cv2.VideoCapture(video_path)
# cap is an object : Reads video frame by frame, Controls video playback


while True:
    ret, frame = cap.read()
    # ret -> True if frame is read successfully, False otherwise
    # frame -> actual image of the frame

    if not ret:
        print("Video finished or cannot read")
        break

    cv2.imshow("My first video", frame) # Displays the current video frame inside the window

    if cv2.waitKey(30) & 0xFF == ord('q'):
        # Waits 30 milliseconds
        break

cap.release()   # Frees the video file, Always do this to avoid memory leaks.
cv2.destroyAllWindows()  # Closes all OpenCV display windows


# If the video plays too fast or too slow, change cv2.waitKey(30)
# Smaller number → faster
# Larger number → slower