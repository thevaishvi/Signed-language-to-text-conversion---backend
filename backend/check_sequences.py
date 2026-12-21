import os
import numpy as np

# ============================================================
# SETTINGS
# ============================================================

DATASET_PATH = "dataset"

# Number of zero-valued features expected for one missing hand
HAND_FEATURES = 63

# ============================================================
# COUNTERS
# ============================================================

total_sequences = 0
sequences_with_zero_frames = 0
total_zero_frames = 0

print("=" * 60)
print("SEQUENCE QUALITY CHECK")
print("=" * 60)

# ============================================================
# CHECK ALL GESTURES
# ============================================================

for gesture in sorted(os.listdir(DATASET_PATH)):

    gesture_path = os.path.join(DATASET_PATH, gesture)

    if not os.path.isdir(gesture_path):
        continue

    print()
    print("Gesture:", gesture)

    gesture_sequences = 0
    gesture_zero_sequences = 0
    gesture_zero_frames = 0

    files = sorted(
        file for file in os.listdir(gesture_path)
        if file.endswith(".npy")
    )

    for file in files:

        file_path = os.path.join(
            gesture_path,
            file
        )

        sequence = np.load(file_path)

        total_sequences += 1
        gesture_sequences += 1

        # ----------------------------------------------------
        # CHECK SHAPE
        # ----------------------------------------------------

        if sequence.shape != (30, 126):

            print(
                "  WARNING:",
                file,
                "has shape",
                sequence.shape
            )

        # ----------------------------------------------------
        # CHECK ZERO FRAMES
        # ----------------------------------------------------

        zero_count = 0

        for frame in sequence:

            # Entire frame has no landmark information
            if np.all(frame == 0):

                zero_count += 1

        if zero_count > 0:

            sequences_with_zero_frames += 1
            total_zero_frames += zero_count

            gesture_zero_sequences += 1
            gesture_zero_frames += zero_count

    print(
        "  Sequences:",
        gesture_sequences
    )

    print(
        "  Sequences containing completely empty frames:",
        gesture_zero_sequences
    )

    print(
        "  Total empty frames:",
        gesture_zero_frames
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 60)
print("FINAL SUMMARY")
print("=" * 60)

print(
    "Total sequences:",
    total_sequences
)

print(
    "Sequences with completely empty frames:",
    sequences_with_zero_frames
)

print(
    "Total empty frames:",
    total_zero_frames
)

if total_sequences > 0:

    percentage = (
        sequences_with_zero_frames
        / total_sequences
    ) * 100

    print(
        f"Percentage of affected sequences: {percentage:.2f}%"
    )

print("=" * 60)