import os
import numpy as np

# Project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")

print("=" * 70)
print("HAND BALANCE CHECK")
print("=" * 70)

# Each hand has 63 values:
# 21 landmarks × (x, y, z)
HAND_FEATURES = 63

total_sequences = 0

for gesture in sorted(os.listdir(DATASET_PATH)):

    gesture_path = os.path.join(DATASET_PATH, gesture)

    if not os.path.isdir(gesture_path):
        continue

    left_hand_sequences = 0
    right_hand_sequences = 0
    both_hand_sequences = 0
    no_hand_sequences = 0

    total_left_frames = 0
    total_right_frames = 0

    sequence_files = [
        f for f in os.listdir(gesture_path)
        if f.endswith(".npy")
    ]

    for file in sequence_files:

        file_path = os.path.join(gesture_path, file)
        sequence = np.load(file_path)

        has_left = False
        has_right = False

        for frame in sequence:

            left = frame[:HAND_FEATURES]
            right = frame[HAND_FEATURES:]

            # Check whether hand contains landmark data
            left_present = np.any(left != 0)
            right_present = np.any(right != 0)

            if left_present:
                has_left = True
                total_left_frames += 1

            if right_present:
                has_right = True
                total_right_frames += 1

        # Count sequences
        if has_left and has_right:
            both_hand_sequences += 1
        elif has_left:
            left_hand_sequences += 1
        elif has_right:
            right_hand_sequences += 1
        else:
            no_hand_sequences += 1

    total = (
        left_hand_sequences
        + right_hand_sequences
        + both_hand_sequences
        + no_hand_sequences
    )

    total_sequences += total

    if total == 0:
        continue

    print(f"\n{gesture}")
    print("-" * 40)
    print(f"Total sequences : {total}")
    print(f"Left only       : {left_hand_sequences}")
    print(f"Right only      : {right_hand_sequences}")
    print(f"Both hands      : {both_hand_sequences}")
    print(f"No hands        : {no_hand_sequences}")
    print(f"Left frames     : {total_left_frames}")
    print(f"Right frames    : {total_right_frames}")

print("\n" + "=" * 70)
print(f"TOTAL DATASET SEQUENCES: {total_sequences}")
print("=" * 70)