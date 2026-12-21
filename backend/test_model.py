
import os
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf

from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

MODEL_PATH = os.path.join(BASE_DIR, "gesture_model_48.keras")
ACTIONS_PATH = os.path.join(BASE_DIR, "actions_48.npy")

HAND_MODEL_PATH = os.path.join(
    PROJECT_DIR, "models", "hand_landmarker.task"
)


# ==========================================
# 2. SETTINGS
# ==========================================

SEQUENCE_LENGTH = 30
FEATURES = 126
NUM_HANDS = 2

CONFIDENCE_THRESHOLD = 0.40
SMOOTHING_FRAMES = 3


# ==========================================
# 3. CHECK FILES
# ==========================================

for path in [MODEL_PATH, ACTIONS_PATH, HAND_MODEL_PATH]:
    if not os.path.isfile(path):
        raise FileNotFoundError("Required file not found: " + path)


# ==========================================
# 4. LOAD MODEL AND ACTIONS
# ==========================================

print("Loading gesture model...")

model = tf.keras.models.load_model(MODEL_PATH)
actions = np.load(ACTIONS_PATH, allow_pickle=False)

if model.output_shape[-1] != len(actions):
    raise ValueError(
        "Model output count does not match the number of gesture labels."
    )

print("Model loaded successfully!")
print("Total gestures:", len(actions))


# ==========================================
# 5. CREATE MEDIAPIPE DETECTOR
# ==========================================

base_options = python.BaseOptions(
    model_asset_path=HAND_MODEL_PATH
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=NUM_HANDS,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = vision.HandLandmarker.create_from_options(options)


# ==========================================
# 6. LANDMARK EXTRACTION
# SAME LOGIC AS extract_landmarks.py
# ==========================================

def extract_landmarks(result):

    hands = np.zeros(
        (NUM_HANDS, 21, 3),
        dtype=np.float32
    )

    assigned_slots = set()
    unassigned = []

    landmarks_list = result.hand_landmarks or []
    handedness_list = result.handedness or []

    for hand_index, landmarks in enumerate(landmarks_list):

        label = None

        if (
            hand_index < len(handedness_list)
            and handedness_list[hand_index]
        ):
            label = handedness_list[hand_index][0].category_name

        if label == "Left":
            slot = 0
        elif label == "Right":
            slot = 1
        else:
            slot = None

        if slot is None or slot in assigned_slots:
            unassigned.append(landmarks)
            continue

        hands[slot] = np.array(
            [[lm.x, lm.y, lm.z] for lm in landmarks],
            dtype=np.float32
        )

        assigned_slots.add(slot)

    # Fallback for missing or duplicate labels
    for landmarks in unassigned:

        available = [
            slot for slot in range(NUM_HANDS)
            if slot not in assigned_slots
        ]

        if not available:
            break

        slot = available[0]

        hands[slot] = np.array(
            [[lm.x, lm.y, lm.z] for lm in landmarks],
            dtype=np.float32
        )

        assigned_slots.add(slot)

    return hands.reshape(FEATURES)


# ==========================================
# 7. START CAMERA
# ==========================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    detector.close()
    raise RuntimeError("Camera not found. Check your webcam.")


# ==========================================
# 8. VARIABLES
# ==========================================

sequence = deque(maxlen=SEQUENCE_LENGTH)
predictions = deque(maxlen=SMOOTHING_FRAMES)

current_word = "Waiting..."
confidence = 0.0

global_timestamp = 0
frame_counter = 0

print("\nCamera started!")
print("Show a gesture in front of the camera.")
print("Press Q to quit.")


# ==========================================
# 9. MAIN CAMERA LOOP
# ==========================================

try:

    while camera.isOpened():

        success, frame = camera.read()

        if not success:
            print("Unable to read camera frame.")
            break

        # Mirror camera
        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        global_timestamp += 33

        result = detector.detect_for_video(
            mp_image,
            global_timestamp
        )

        # ==================================
        # DRAW HAND LANDMARKS
        # ==================================

        if result.hand_landmarks:

            for hand in result.hand_landmarks:

                for point in hand:

                    x = int(point.x * frame.shape[1])
                    y = int(point.y * frame.shape[0])

                    cv2.circle(
                        frame,
                        (x, y),
                        4,
                        (0, 255, 0),
                        -1
                    )

        # ==================================
        # EXTRACT FEATURES
        # ==================================

        landmarks = extract_landmarks(result)

        sequence.append(landmarks)

        # ==================================
        # PREDICTION
        # ==================================

        if len(sequence) == SEQUENCE_LENGTH:

            input_data = np.array(
                sequence,
                dtype=np.float32
            )

            input_data = np.expand_dims(
                input_data,
                axis=0
            )

            prediction = model.predict(
                input_data,
                verbose=0
            )[0]

            predicted_index = int(np.argmax(prediction))

            new_confidence = float(
                prediction[predicted_index]
            )

            frame_counter += 1

            if frame_counter % 15 == 0:

                print(
                    "Prediction:",
                    actions[predicted_index],
                    "| Confidence:",
                    round(new_confidence * 100, 2),
                    "%"
                )

            if new_confidence >= CONFIDENCE_THRESHOLD:

                predictions.append(predicted_index)

                if (
                    len(predictions) == SMOOTHING_FRAMES
                    and len(set(predictions)) == 1
                ):

                    current_word = str(
                        actions[predicted_index]
                    )

                    confidence = new_confidence

            else:

                predictions.clear()
                current_word = "Waiting..."
                confidence = new_confidence

        # ==================================
        # DISPLAY INFORMATION
        # ==================================

        cv2.rectangle(
            frame,
            (0, 0),
            (frame.shape[1], 115),
            (30, 30, 30),
            -1
        )

        cv2.putText(
            frame,
            "ISL GESTURE RECOGNITION",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Word: " + current_word,
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Confidence: "
            + str(round(confidence * 100, 2))
            + "%",
            (20, 103),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.putText(
            frame,
            "Press Q to quit",
            (frame.shape[1] - 190, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.imshow(
            "Signed Language to Text Conversion",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


finally:

    camera.release()
    cv2.destroyAllWindows()
    detector.close()

    print("\nCamera closed.")
