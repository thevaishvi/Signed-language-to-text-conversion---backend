import os
import numpy as np

DATASET_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "dataset"
)

print("=" * 70)
print("BAD SEQUENCE ANALYSIS")
print("=" * 70)

total_bad = 0

for gesture in sorted(os.listdir(DATASET_PATH)):

    gesture_path = os.path.join(DATASET_PATH, gesture)

    if not os.path.isdir(gesture_path):
        continue

    bad_sequences = []

    for file in sorted(os.listdir(gesture_path)):

        if not file.endswith(".npy"):
            continue

        file_path = os.path.join(gesture_path, file)

        try:
            sequence = np.load(file_path)

            if sequence.shape != (30, 126):
                continue

            empty_frames = 0

            for frame in sequence:
                if np.all(frame == 0):
                    empty_frames += 1

            if empty_frames > 0:
                bad_sequences.append((file, empty_frames))

        except Exception:
            continue

    if bad_sequences:
        total_bad += len(bad_sequences)

        print(f"\n{gesture}")
        print("-" * 40)

        for file, empty_frames in bad_sequences:
            print(f"{file}: {empty_frames} empty frames")

print("\n" + "=" * 70)
print(f"Total affected sequences: {total_bad}")
print("=" * 70)