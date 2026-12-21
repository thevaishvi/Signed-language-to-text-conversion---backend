import os
import shutil
import numpy as np

# ============================================================
# SAFE DATASET CLEANING
# Moves severely damaged sequences to a backup folder.
# DOES NOT permanently delete anything.
# ============================================================

PROJECT_PATH = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATASET_PATH = os.path.join(PROJECT_PATH, "dataset")

BACKUP_PATH = os.path.join(
    PROJECT_PATH,
    "dataset_backup_bad_sequences"
)

REMOVE_THRESHOLD = 11

os.makedirs(BACKUP_PATH, exist_ok=True)

total_moved = 0

print("=" * 70)
print("SAFE DATASET CLEANING")
print("=" * 70)

for gesture in sorted(os.listdir(DATASET_PATH)):

    gesture_path = os.path.join(DATASET_PATH, gesture)

    if not os.path.isdir(gesture_path):
        continue

    files = [
        f for f in os.listdir(gesture_path)
        if f.endswith(".npy")
    ]

    if not files:
        continue

    moved_for_gesture = 0

    for file in sorted(files):

        file_path = os.path.join(
            gesture_path,
            file
        )

        try:
            sequence = np.load(file_path)

            if sequence.shape != (30, 126):
                continue

            empty_frames = 0

            for frame in sequence:
                if np.all(frame == 0):
                    empty_frames += 1

            if empty_frames >= REMOVE_THRESHOLD:

                # Create backup gesture folder
                backup_gesture_path = os.path.join(
                    BACKUP_PATH,
                    gesture
                )

                os.makedirs(
                    backup_gesture_path,
                    exist_ok=True
                )

                # Move file to backup
                backup_file_path = os.path.join(
                    backup_gesture_path,
                    file
                )

                shutil.move(
                    file_path,
                    backup_file_path
                )

                moved_for_gesture += 1
                total_moved += 1

                print(
                    f"MOVED: {gesture}/{file} "
                    f"({empty_frames} empty frames)"
                )

        except Exception as e:

            print(
                f"ERROR: {gesture}/{file} -> {e}"
            )

    if moved_for_gesture > 0:

        print(
            f"{gesture}: "
            f"{moved_for_gesture} sequence(s) moved"
        )

print("\n" + "=" * 70)
print("CLEANING COMPLETE")
print("=" * 70)

print(f"Total sequences moved: {total_moved}")

print("\nOriginal files were NOT permanently deleted.")

print(
    f"Backup location:\n"
    f"{BACKUP_PATH}"
)

print("=" * 70)