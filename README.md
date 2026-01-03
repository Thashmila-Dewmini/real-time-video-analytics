# 🎥 Real-Time Video Analytics System

An advanced, production-style real-time video analytics system built using Computer Vision and Deep Learning techniques.  
This project performs multi-ROI people counting, entry/exit analytics, tracking-based unique counting, and performance-optimized real-time inference pipeline.


---

## 🚀 Key Features

- Real-time object detection using **YOLOv8**
- Multi-object tracking with **unique IDs**
- ROI-based people counting
- Multi-ROI analytics via **YAML configuration**
- Entry / Exit counting
- Tracking-based stable counts (no flicker)
- Performance optimizations (frame skipping, resizing)
- Works with **webcam or video files**


---

## ⭐ Project Highlights

- Built end-to-end real-time video analytics pipeline from scratch
- Designed scalable ROI-based analytics using external YAML configuration
- Implemented ID-based tracking to prevent duplicate counting
- Optimized inference for real-time performance on CPU
- Dockerized application for reproducible deployment

---

## 🧠 Technologies Used

- Python
- OpenCV
- YOLOv8 (Ultralytics)
- NumPy
- PyYAML

---

## 📁 Project Structure
```text
real-time-video-analytics/
├── configs/
│   └── roi_config.yaml
├── src/
│   ├── optimized_roi_analytics.py
│   ├── multi_roi_people_count.py
│   ├── roi_people_count.py
│   ├── entry_exit_counter.py
│   ├── people_count.py
│   ├── tracking.py
│   └── webcam_detect.py
├── models/
│   └── yolov8n.pt
├── requirements.txt
└── README.md
```



## ⚙️ Installation

```bash
git clone https://github.com/<your-username>/real-time-video-analytics.git
cd real-time-video-analytics
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 📥 Download YOLO Model

```
mkdir models
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```
Move the downloaded file to:
```
models/yolov8n.pt
```
## ▶️ Run Examples
Optimized Multi-ROI Analytics
```
python src/optimized_roi_analytics.py
```
Entry / Exit Counting
```
python src/entry_exit_counter.py
```

## 🐳 Run with Docker

⚠️ Note: GUI-based OpenCV windows require display support.
For full Docker GUI support, use native execution or X11 forwarding.

### Build Image
```bash
docker build -t video-analytics .
```

### Run Container
```
docker run --rm -it \
    -v $(pwd)/models:/app/models \
    video-analytics
```

## 🎯 Use Cases

- Smart surveillance systems

- Retail footfall analysis

- Crowd monitoring

- Office/building occupancy analytics

## 👤 Author

Thashmila Dewmini </br>
Computer Vision & Machine Learning Enthusiast