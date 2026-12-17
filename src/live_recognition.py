
import cv2
import mediapipe as mp
import joblib
import os
import time
from collections import deque, Counter

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from hand_tracking_util import normalize_landmarks

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "asl_alphabet_model.pkl"
)

HAND_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "hand_landmarker.task"
)

# Load trained model
model = joblib.load(MODEL_PATH)

# Configure MediaPipe
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=HAND_MODEL_PATH
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)

# Open webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    detector.close()
    raise RuntimeError("Could not access webcam.")

# Store recent predictions
predictions = deque(maxlen=10)

start_time = time.time()

print("\nSIGNBRIDGE LIVE RECOGNITION")
print("---------------------------")
print("Show an ASL alphabet sign.")
print("Press Q to quit.\n")

last_printed_prediction = None

try:
    while True:

        success, frame = camera.read()

        if not success:
            print("Could not read webcam frame.")
            break

        # Mirror webcam
        frame = cv2.flip(frame, 1)

        # Convert image for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int((time.time() - start_time) * 1000)

        # Detect hand
        result = detector.detect_for_video(
            mp_image, timestamp
        )

        height, width, _ = frame.shape

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            # Extract hand features
            features = normalize_landmarks(hand)

            # Predict letter
            prediction = model.predict([features])[0]

            probabilities = model.predict_proba([features])[0]

            confidence = max(probabilities)

            # Get top three predictions
            top_indices = probabilities.argsort()[-3:][::-1]

            top_predictions = [
                (
                    model.classes_[i],
                    probabilities[i] * 100
                )
                for i in top_indices
            ]

            # Print only when top prediction changes
            if top_predictions[0][0] != last_printed_prediction:
                print("\nTop predictions:")

                for letter, probability in top_predictions:
                    print(f"{letter}: {probability:.2f}%")

                last_printed_prediction = top_predictions[0][0]

            # Smooth predictions
            predictions.append(prediction)

            most_common = Counter(
                predictions
            ).most_common(1)[0][0]

            # Draw hand landmarks
            for landmark in hand:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

            # Display prediction
            if confidence >= 0.70:
                display_text = f"Letter: {most_common}"
                display_color = (0, 255, 0)
            else:
                display_text = "Uncertain sign"
                display_color = (0, 165, 255)

            cv2.putText(
                frame,
                display_text,
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                display_color,
                3
            )

            cv2.putText(
                frame,
                f"Confidence: {confidence * 100:.1f}%",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            # Display top three predictions
            for position, (letter, probability) in enumerate(
                top_predictions
            ):

                text = f"{letter}: {probability:.1f}%"

                cv2.putText(
                    frame,
                    text,
                    (20, 140 + position * 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

        else:

            predictions.clear()
            last_printed_prediction = None

            cv2.putText(
                frame,
                "Show your hand",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )

        # Show webcam
        cv2.imshow(
            "SignBridge - Live ASL Recognition",
            frame
        )

        # Quit using Q
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    camera.release()
    detector.close()
    cv2.destroyAllWindows()

    print("\nSignBridge recognition stopped.")
