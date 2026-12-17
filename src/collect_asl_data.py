
import cv2
import mediapipe as mp
import os
import csv
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from hand_tracking_util import normalize_landmarks

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "hand_landmarker.task")
SAVE_PATH = os.path.join(BASE_DIR, "data", "raw", "asl_alphabet.csv")

os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

LETTERS = list("ABCDEFGHI") + list("KLMNOPQRSTUVWXY")
SAMPLES_PER_LETTER = 30

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not access webcam.")

file_exists = os.path.exists(SAVE_PATH)

with open(SAVE_PATH, "a", newline="") as file:
    writer = csv.writer(file)

    if not file_exists:
        writer.writerow(
            ["label"] + [f"feature_{i}" for i in range(63)]
        )

    try:
        start_time = time.time()
        for letter in LETTERS:
            print(f"\nShow the ASL letter: {letter}")
            print("Press C to collect samples. Press Q to quit.")

            collecting = False
            collected = 0
            last_capture = 0
            

            while True:
                success, frame = camera.read()

                if not success:
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp = int((time.time() - start_time) * 1000)
                result = detector.detect_for_video(mp_image, timestamp)

                if result.hand_landmarks:
                    hand = result.hand_landmarks[0]

                    for landmark in hand:
                        x = int(landmark.x * frame.shape[1])
                        y = int(landmark.y * frame.shape[0])
                        cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

                    if collecting and time.time() - last_capture >= 0.1:
                        features = normalize_landmarks(hand)

                        writer.writerow([letter] + features)
                        file.flush()

                        collected += 1
                        last_capture = time.time()

                        if collected >= SAMPLES_PER_LETTER:
                            collecting = False
                            print(f"Saved {collected} samples for {letter}.")
                            break

                cv2.putText(
                    frame,
                    f"Letter: {letter} | Samples: {collected}/{SAMPLES_PER_LETTER}",
                    (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.imshow("SignBridge - ASL Data Collection", frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("c") and not collecting:
                    collecting = True
                    collected = 0
                    last_capture = 0
                    print(f"Collecting samples for {letter}...")

                elif key == ord("q"):
                    raise KeyboardInterrupt

            else:
                continue

            # Move to the next letter after successful collection.

    except KeyboardInterrupt:
        print("\nCollection stopped by user.")

    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()

print("Dataset collection finished.")
