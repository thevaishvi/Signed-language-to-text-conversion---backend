import os
import numpy as np

# ============================================================
# PREVIEW DATASET CLEANING
# This script ONLY checks the dataset.
# It does NOT delete or move any files.
# ============================================================

DATASET_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "dataset"
)

# Cleaning rule for preview
REMOVE_THRESHOLD = 11

print("=" * 70)
print("DATASET CLEANING PREVIEW")
print("=" * 70)

total_sequences = 0
total_keep = 0
total_remove = 0

for gesture in sorted(os.listdir(DATASET_PATH)):

    gesture_path = os.path.join(DATASET_PATH, gesture)

    if not os.path.isdir(gesture_path):
        continue

    sequence_files = [
        f for f in os.listdir(gesture_path)
        if f.endswith(".npy")
    ]

    if len(sequence_files) == 0:
        continue

    keep = 0
    remove = 0

    remove_files = []

    for file in sorted(sequence_files):

        file_path = os.path.join(gesture_path, file)

        try:
            sequence = np.load(file_path)

            # Make sure sequence has correct shape
            if sequence.shape != (30, 126):
                print(
                    f"\nWARNING: {gesture}/{file} "
                    f"has shape {sequence.shape}"
                )
                continue

            # Count completely empty frames
            empty_frames = 0

            for frame in sequence:
                if np.all(frame == 0):
                    empty_frames += 1

            # Decide what would happen
            if empty_frames >= REMOVE_THRESHOLD:
                remove += 1
                remove_files.append(
                    (file, empty_frames)
                )
            else:
                keep += 1

        except Exception as e:
            print(
                f"\nERROR reading {gesture}/{file}: {e}"
            )

    total = keep + remove

    total_sequences += total
    total_keep += keep
    total_remove += remove

    print(f"\n{gesture}")
    print("-" * 50)
    print(f"Original sequences : {total}")
    print(f"Would KEEP         : {keep}")
    print(f"Would REMOVE       : {remove}")

    # Show files that would be removed
    if remove_files:
        print("Files that would be removed:")

        for file, empty_frames in remove_files:
            print(
                f"  {file} -> "
                f"{empty_frames} empty frames"
            )

print("\n" + "=" * 70)
print("FINAL PREVIEW")
print("=" * 70)

print(f"Total sequences : {total_sequences}")
print(f"Would KEEP      : {total_keep}")
print(f"Would REMOVE    : {total_remove}")

if total_sequences > 0:
    keep_percentage = (total_keep / total_sequences) * 100
    remove_percentage = (total_remove / total_sequences) * 100

    print(f"Keep percentage   : {keep_percentage:.2f}%")
    print(f"Remove percentage : {remove_percentage:.2f}%")

print("=" * 70)
print("NO FILES WERE DELETED OR MODIFIED.")
print("=" * 70)