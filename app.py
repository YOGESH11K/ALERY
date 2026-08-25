import os
import urllib.request
import cv2
import cvzone
from cvzone.FaceMeshModule import FaceMeshDetector
from ultralytics import YOLO
import pygame
import math
import struct
import wave

# 1. Automatic Sound File Downloader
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
    print("Alarm sound missing. Downloading automatically...")
    try:
        urllib.request.urlretrieve(AUDIO_URL, AUDIO_FILE)
        print("Download completed successfully!")
    except Exception as e:
        print(f"Failed to download audio: {e}")
        print("Generating fallback alarm sound locally...")
        create_fallback_alarm(AUDIO_FILE)

# 2. Pygame Audio Initialization
pygame.mixer.init()
alarm_sound = None
if os.path.exists(AUDIO_FILE):
    alarm_sound = pygame.mixer.Sound(AUDIO_FILE)

# 3. Model & Video Setup
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("No camera found. Backend can still generate alarm audio, but webcam detection is unavailable on this device.")
    cap.release()
    cap = None

detector = FaceMeshDetector(maxFaces=1)
model = YOLO("yolov8n.pt")  # YOLO model auto-downloads on first run

EYE_RATIO_THRESHOLD = 18
sleep_counter = 0


def play_alarm():
    if alarm_sound and not pygame.mixer.channel(0).get_busy():
        pygame.mixer.channel(0).play(alarm_sound)


if cap is None:
    print("Camera not available. Simulating alert backend only.")
    play_alarm()
    print("Alarm backend check: sound is ready and playback was attempted.")
else:
    while True:
        success, img = cap.read()
        if not success:
            break

        img, faces = detector.findFaceMesh(img, draw=False)

        # Check 1: Drowsiness & Face Cover
        if faces:
            face = faces[0]
            leftUp = face[159]
            leftDown = face[145]
            leftLeft = face[33]
            leftRight = face[133]

            lengthVer, _ = detector.findDistance(leftUp, leftDown)
            lengthHor, _ = detector.findDistance(leftLeft, leftRight)

            eye_ratio = int((lengthVer / lengthHor) * 100)

            # Eye Ratio Display
            cv2.rectangle(img, (20, 50), (170, 90), (255, 0, 255), cv2.FILLED)
            cv2.putText(img, f'Eye Ratio: {eye_ratio}', (25, 78),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            if eye_ratio < EYE_RATIO_THRESHOLD:
                sleep_counter += 1
                if sleep_counter > 10:
                    play_alarm()
                    cv2.rectangle(img, (20, 110), (380, 160), (0, 0, 255), cv2.FILLED)
                    cv2.putText(img, "WAKE UP & STUDY!", (30, 145),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
            else:
                sleep_counter = 0
        else:
            # Face Covered/Missing Alert
            play_alarm()
            cv2.rectangle(img, (20, 110), (410, 160), (0, 0, 255), cv2.FILLED)
            cv2.putText(img, "DON'T COVER YOUR FACE!", (30, 145),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Check 2: Phone Detection
        results = model(img, stream=True, verbose=False)
        phone_detected = False

        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])

                # COCO class 67 is cell phone
                if cls == 67 and conf > 0.4:
                    phone_detected = True
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 2)
                    cv2.putText(img, f'Phone {int(conf*100)}%', (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)

        if phone_detected:
            play_alarm()
            cv2.rectangle(img, (20, 170), (380, 220), (0, 0, 255), cv2.FILLED)
            cv2.putText(img, "PUT THE PHONE AWAY!", (30, 205),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)

        cv2.imshow("Smart Study Monitor", img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()