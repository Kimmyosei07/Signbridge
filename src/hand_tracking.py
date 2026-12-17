
import cv2
import mediapipe as mp
import os
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Locate the hand landmark model
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "hand_landmarker.task")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

# Configure hand detection
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)

detector = vision.HandLandmarker.create_from_options(options)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not access webcam.")

print("SignBridge hand tracking started!")
print("Press Q to quit.")

start_time = time.time()
frame_count = 0

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Could not read camera frame.")
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int((time.time() - start_time) * 1000)

        result = detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        if result.hand_landmarks:
            for hand in result.hand_landmarks:
                height, width, _ = frame.shape

                points = []

                for landmark in hand:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)
                    points.append((x, y))

                # Draw landmark points
                for x, y in points:
                    cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

                # Draw connections
                for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:
                    start = points[connection.start]
                    end = points[connection.end]

                    cv2.line(frame, start, end, (255, 0, 0), 2)

                cv2.putText(
                    frame,
                    "Hand Detected!",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

        cv2.imshow("SignBridge - Hand Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    detector.close()
    cv2.destroyAllWindows()
