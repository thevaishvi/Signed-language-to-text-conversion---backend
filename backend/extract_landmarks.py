import os
import cv2
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. PROJECT PATHS
# ==========================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)

DATASET_DIR = os.path.join(BASE_DIR, "isl_dataset")
OUTPUT_DIR = SCRIPT_DIR

SEQUENCE_LENGTH = 30
FEATURES = 126
NUM_HANDS = 2


# ==========================================
# 2. FIND HAND LANDMARKER MODEL
# ==========================================

def find_model():
    for root, dirs, files in os.walk(BASE_DIR):
        dirs[:] = [
            d for d in dirs
            if d not in {"__pycache__", ".git", ".venv", "venv"}
        ]

        for filename in files:
            if filename.lower() == "hand_landmarker.task":
                return os.path.join(root, filename)

    return None


MODEL_PATH = find_model()

if MODEL_PATH is None:
    raise FileNotFoundError(
        f"Could not find hand_landmarker.task under: {BASE_DIR}"
    )

if not os.path.isdir(DATASET_DIR):
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_DIR}"
    )

print("Hand model:", MODEL_PATH)
print("Dataset:", DATASET_DIR)


# ==========================================
# 3. MEDIAPIPE HELPERS
# ==========================================

def create_landmarker():
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=MODEL_PATH
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=NUM_HANDS,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def extract_features(result):
    """
    Returns 126 values:
    left-hand landmarks (21 x 3), then right-hand landmarks (21 x 3).

    Missing hands are represented by zeros.
    """
    hands = np.zeros((NUM_HANDS, 21, 3), dtype=np.float32)
    assigned_slots = set()
    unassigned = []

    landmarks_list = result.hand_landmarks or []
    handedness_list = result.handedness or []

    for hand_index, landmarks in enumerate(landmarks_list):
        label = None

        if hand_index < len(handedness_list) and handedness_list[hand_index]:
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
            dtype=np.float32,
        )
        assigned_slots.add(slot)

    # Fallback for missing or duplicate handedness labels.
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
            dtype=np.float32,
        )
        assigned_slots.add(slot)

    return hands.reshape(FEATURES)


# ==========================================
# 4. GET GESTURE FOLDERS
# ==========================================

gesture_folders = sorted(
    folder
    for folder in os.listdir(DATASET_DIR)
    if os.path.isdir(os.path.join(DATASET_DIR, folder))
    and not folder.startswith(".")
)

if not gesture_folders:
    raise ValueError(f"No gesture-class folders found in: {DATASET_DIR}")

print("Gesture classes:", len(gesture_folders))


# ==========================================
# 5. EXTRACT DATASET
# ==========================================

X = []
y = []
failed_videos = []

for action in gesture_folders:
    action_path = os.path.join(DATASET_DIR, action)

    video_files = sorted(
        filename
        for filename in os.listdir(action_path)
        if filename.lower().endswith(".mp4")
    )

    print(f"\nProcessing: {action} | Videos found: {len(video_files)}")
    successful = 0

    for video_file in video_files:
        video_path = os.path.join(action_path, video_file)
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print("  Cannot open:", video_file)
            failed_videos.append(video_path)
            cap.release()
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        if total_frames <= 0:
            print("  Invalid video:", video_file)
            failed_videos.append(video_path)
            cap.release()
            continue

        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0

        frame_indices = np.linspace(
            0,
            total_frames - 1,
            SEQUENCE_LENGTH,
        ).astype(int)

        sequence = []
        last_timestamp_ms = -1

        # A new landmarker per video prevents tracking state from carrying
        # over from the previous clip.
        try:
            with create_landmarker() as landmarker:
                for frame_index in frame_indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                    success, frame = cap.read()

                    if not success:
                        sequence.append(
                            np.zeros(FEATURES, dtype=np.float32)
                        )
                        continue

                    timestamp_ms = int(round(frame_index * 1000.0 / fps))
                    timestamp_ms = max(timestamp_ms, last_timestamp_ms + 1)
                    last_timestamp_ms = timestamp_ms

                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb_frame,
                    )

                    result = landmarker.detect_for_video(
                        mp_image,
                        timestamp_ms,
                    )
                    sequence.append(extract_features(result))

        except Exception as exc:
            print(f"  Error processing {video_file}: {exc}")
            failed_videos.append(video_path)
            cap.release()
            continue

        cap.release()

        if len(sequence) == SEQUENCE_LENGTH:
            X.append(sequence)
            y.append(action)
            successful += 1
        else:
            print("  Skipped incomplete sequence:", video_file)
            failed_videos.append(video_path)

    print(f"  Successfully processed: {successful}")


# ==========================================
# 6. VALIDATE AND SAVE
# ==========================================

if not X:
    raise RuntimeError(
        "No videos were processed successfully. Check the dataset paths "
        "and whether the videos can be opened."
    )

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y, dtype=str)
actions = np.asarray(gesture_folders, dtype=str)

if X.shape[1:] != (SEQUENCE_LENGTH, FEATURES):
    raise ValueError(f"Unexpected X shape: {X.shape}")

np.save(os.path.join(OUTPUT_DIR, "X_raw.npy"), X)
np.save(os.path.join(OUTPUT_DIR, "y_raw.npy"), y)
np.save(os.path.join(OUTPUT_DIR, "actions_raw.npy"), actions)

print("\nExtraction completed.")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Classes:", actions.tolist())
print("Failed videos:", len(failed_videos))
print("Saved files in:", OUTPUT_DIR)
