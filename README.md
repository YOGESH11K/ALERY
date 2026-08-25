# EMPIRE - AI Study Companion

An AI-powered study monitor that detects drowsiness and phone usage in real-time using your webcam.

## Features

- **Drowsiness Detection** - Monitors eye aspect ratio to detect when you're falling asleep
- **Phone Detection** - Uses YOLOv8 to detect cell phone usage
- **Face Detection** - Alerts when face is not visible or covered
- **Live Alarm** - Audio alerts for violations
- **Beautiful Web Dashboard** - Modern dark UI with real-time stats

## Tech Stack

- **Backend:** Python, Flask, OpenCV
- **AI/ML:** YOLOv8 (Ultralytics), MediaPipe FaceMesh, cvzone
- **Frontend:** HTML5, CSS3, JavaScript

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the web dashboard
python server.py

# Or run the desktop version
python app.py
```

Open `http://localhost:5000` in your browser.

## How It Works

1. **Eye Aspect Ratio** - Tracks eye openness. If ratio drops below 18, drowsiness is detected.
2. **YOLOv8 Object Detection** - Scans each frame for cell phones (COCO class 67).
3. **Face Mesh** - Uses 468 face landmarks to calculate eye dimensions.
4. **Alarm System** - Plays alert sound via pygame when violations occur.

## License

MIT
