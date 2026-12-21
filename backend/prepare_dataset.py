
import os
import glob
import numpy as np

# =====================================
# SETTINGS AND PATHS
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Your own dataset is outside the backend folder
DATASET_DIR = os.path.join(
    os.path.dirname(BASE_DIR),
    "dataset"
)

SEQUENCE_LENGTH = 30
FEATURES = 126

# =====================================
# CHECK DATASET FOLDER
# =====================================

if not os.path.isdir(DATASET_DIR):
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_DIR}"
    )

gesture_folders = sorted([
    folder for folder in os.listdir(DATASET_DIR)
    if os.path.isdir(os.path.join(DATASET_DIR, folder))
])

if len(gesture_folders) == 0:
    raise ValueError("No gesture folders found.")

print("\n========== YOUR DATASET ==========")
print("Dataset location:", DATASET_DIR)
print("Total gestures:", len(gesture_folders))

# =====================================
# LOAD ALL SEQUENCES
# =====================================

X = []
y = []
actions = []

for gesture in gesture_folders:

    gesture_path = os.path.join(DATASET_DIR, gesture)

    sequence_files = sorted(
        glob.glob(os.path.join(gesture_path, "sequence_*.npy"))
    )

    if len(sequence_files) == 0:
        print(f"WARNING: No sequences found for {gesture}")
        continue

    class_index = len(actions)
    
    valid_count = 0

    for file_path in sequence_files:

        sequence = np.load(file_path, allow_pickle=False)

        if sequence.shape != (SEQUENCE_LENGTH, FEATURES):
            raise ValueError(
                f"Wrong shape in {file_path}: {sequence.shape}"
            )

        if not np.issubdtype(sequence.dtype, np.number):
            raise TypeError(f"Non-numeric data in {file_path}")

        if not np.isfinite(sequence).all():
            raise ValueError(f"NaN or infinite values in {file_path}")

        X.append(sequence.astype(np.float32))
        y.append(class_index)
        valid_count += 1

    if valid_count > 0:
        actions.append(gesture)

    print(f"{gesture:20} : {valid_count} sequences")

# =====================================
# CONVERT TO NUMPY ARRAYS
# =====================================

if len(X) == 0:
    raise ValueError("No valid sequences found.")

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)
actions = np.array(actions)

# =====================================
# FINAL VALIDATION
# =====================================

if len(actions) == 0:
    raise ValueError("No valid gesture sequences found.")

print("\nEmpty folders skipped:", len(gesture_folders) - len(actions))

if X.shape[1:] != (SEQUENCE_LENGTH, FEATURES):
    raise ValueError(f"Unexpected final shape: {X.shape}")

if len(X) != len(y):
    raise ValueError("X and y sample counts do not match.")

# =====================================
# SAVE PREPARED DATA
# =====================================

np.save(os.path.join(BASE_DIR, "X.npy"), X)
np.save(os.path.join(BASE_DIR, "y.npy"), y)
np.save(os.path.join(BASE_DIR, "actions.npy"), actions)

print("\n========== PREPARATION COMPLETED ==========")
print("Total gestures:", len(actions))
print("Total sequences:", len(X))
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Actions:", actions.tolist())

print("\nSaved successfully:")
print("X.npy")
print("y.npy")
print("actions.npy")
