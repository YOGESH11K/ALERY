import os
import io
import math
import struct
import wave
import time
import json
import threading
import urllib.request
from collections import deque

import cv2
import cvzone
from cvzone.FaceMeshModule import FaceMeshDetector
from ultralytics import YOLO
import pygame
from flask import Flask, Response, render_template, jsonify, request

# ── Audio Setup ──────────────────────────────────────────────────────────────
AUDIO_FILE = "alarm.wav"
AUDIO_URL = "https://raw.githubusercontent.com/yadav-kuldeep/alert-sounds/main/alarm.mp3"


def create_fallback_alarm(path):
    sample_rate = 22050
    duration_seconds = 2
    total_frames = sample_rate * duration_seconds
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        for i in range(total_frames):
            t = i / sample_rate
            frequency = 880 if (i // 220) % 2 == 0 else 660
            sample = int(32767 * 0.35 * math.sin(2 * math.pi * frequency * t))
            wf.writeframes(struct.pack("<h", sample))


if not os.path.exists(AUDIO_FILE):
    print("[ALERT] Alarm sound missing. Downloading...")
    try:
        urllib.request.urlretrieve(AUDIO_URL, AUDIO_FILE)
        print("[OK] Downloaded alarm sound.")
    except Exception as e:
        print(f"[WARN] Download failed: {e}. Generating fallback...")
        create_fallback_alarm(AUDIO_FILE)

pygame.mixer.init()
alarm_sound = pygame.mixer.Sound(AUDIO_FILE) if os.path.exists(AUDIO_FILE) else None

# ── Models ───────────────────────────────────────────────────────────────────
print("[INFO] Loading YOLO model...")
yolo_model = YOLO("yolov8n.pt")
print("[INFO] Loading FaceMesh detector...")
face_detector = FaceMeshDetector(maxFaces=1)

EYE_RATIO_THRESHOLD = 18
SLEEP_FRAMES_TRIGGER = 10

# ── State ────────────────────────────────────────────────────────────────────
state_lock = threading.Lock()
app_state = {
    "eye_ratio": 0,
    "status": "NO FACE",
    "alarm_playing": False,
    "phone_detected": False,
    "phone_confidence": 0,
    "sleep_counter": 0,
    "face_missing": False,
    "alerts_log": deque(maxlen=20),
}

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[WARN] No camera found.")
    cap = None


def play_alarm():
    if alarm_sound and not pygame.mixer.channel(0).get_busy():
        pygame.mixer.channel(0).play(alarm_sound)


def log_alert(msg):
    ts = time.strftime("%H:%M:%S")
    with state_lock:
        app_state["alerts_log"].appendleft({"time": ts, "message": msg})


def process_frame():
    if cap is None:
        return None

    success, img = cap.read()
    if not success:
        return None

    img_display = img.copy()
    img_mesh, faces = face_detector.findFaceMesh(img, draw=False)

    phone_detected = False
    phone_conf = 0
    eye_ratio = 0
    status = "NO FACE"
    face_missing = True

    # Face / Drowsiness Detection
    if faces:
        face_missing = False
        face = faces[0]
        leftUp = face[159]
        leftDown = face[145]
        leftLeft = face[33]
        leftRight = face[133]

        lengthVer, _ = face_detector.findDistance(leftUp, leftDown)
        lengthHor, _ = face_detector.findDistance(leftLeft, leftRight)

        eye_ratio = int((lengthVer / lengthHor) * 100)

        # Draw eye ratio indicator
        cv2.rectangle(img_display, (20, 50), (220, 95), (0, 0, 0), cv2.FILLED)
        bar_width = int((eye_ratio / 50) * 180)
        bar_width = min(max(bar_width, 0), 180)
        color = (0, 200, 0) if eye_ratio >= EYE_RATIO_THRESHOLD else (0, 0, 255)
        cv2.rectangle(img_display, (25, 55), (25 + bar_width, 90), color, cv2.FILLED)
        cv2.putText(img_display, f'Eye: {eye_ratio}', (30, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        if eye_ratio < EYE_RATIO_THRESHOLD:
            status = "DROWSY"
        else:
            status = "ALERT"

    # Phone Detection (YOLO)
    results = yolo_model(img_display, stream=True, verbose=False)
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            if cls == 67 and conf > 0.4:
                phone_detected = True
                phone_conf = int(conf * 100)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(img_display, (x1, y1), (x2, y2), (255, 0, 255), 3)
                cv2.putText(img_display, f'Phone {phone_conf}%', (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

    # Status overlay
    if face_missing:
        color = (0, 0, 255)
        cv2.rectangle(img_display, (10, 10), (500, 45), color, cv2.FILLED)
        cv2.putText(img_display, "NO FACE DETECTED - SIT IN FRONT!", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        play_alarm()
    elif phone_detected:
        color = (0, 0, 255)
        cv2.rectangle(img_display, (10, 10), (460, 45), color, cv2.FILLED)
        cv2.putText(img_display, "PUT THE PHONE AWAY!", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        play_alarm()
    elif eye_ratio < EYE_RATIO_THRESHOLD:
        color = (0, 0, 255)
        cv2.rectangle(img_display, (10, 10), (440, 45), color, cv2.FILLED)
        cv2.putText(img_display, "WAKE UP & STUDY!", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        play_alarm()
    else:
        color = (0, 180, 0)
        cv2.rectangle(img_display, (10, 10), (350, 45), color, cv2.FILLED)
        cv2.putText(img_display, "STUDY MODE - KEEP GOING!", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Update state
    alarm_active = pygame.mixer.channel(0).get_busy()
    with state_lock:
        app_state["eye_ratio"] = eye_ratio
        app_state["status"] = status
        app_state["alarm_playing"] = alarm_active
        app_state["phone_detected"] = phone_detected
        app_state["phone_confidence"] = phone_conf
        app_state["face_missing"] = face_missing

    return img_display


def generate_frames():
    while True:
        frame = process_frame()
        if frame is None:
            # Show placeholder
            placeholder = 480 * np.zeros((640, 3), dtype=np.uint8) if 'np' in dir() else None
            if placeholder is None:
                import numpy as np
                placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(placeholder, "NO CAMERA", (180, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
                cv2.putText(placeholder, "Connect a webcam to start", (150, 290),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 2)
            ret, buffer = cv2.imencode('.jpg', placeholder, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ret:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.5)
            continue

        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ret:
            continue
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


import numpy as np

app = Flask(__name__)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/status')
def api_status():
    with state_lock:
        data = dict(app_state)
        data["alerts_log"] = list(data["alerts_log"])
    return jsonify(data)


@app.route('/api/snooze', methods=['POST'])
def api_snooze():
    pygame.mixer.channel(0).stop()
    return jsonify({"ok": True})


@app.route('/api/stop_alarm', methods=['POST'])
def api_stop_alarm():
    pygame.mixer.channel(0).stop()
    return jsonify({"ok": True})


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  ALERY - Smart Study Monitor (Web)")
    print("  Open http://localhost:5000 in your browser")
    print("=" * 60 + "\n")
    app.run(host='0.0.0.0', port=5000, threaded=True, debug=False)
