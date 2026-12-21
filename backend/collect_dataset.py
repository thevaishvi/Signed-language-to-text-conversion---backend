import cv2
import mediapipe as mp
import numpy as np
import os


# ============================================================
# SETTINGS
# ============================================================

ACTIONS = [
    "HELLO",
    "HELP",
    "NO",
    "YES",
    "THANK_YOU",
    "GOOD",
    "BAD",
    "PLEASE",
    "SORRY",
    "WELCOME",
    "GOOD_MORNING",
    "GOOD_NIGHT",
    "HOW",
    "I_AM_FINE",
    "WHAT",
    "WHERE",
    "WHEN",
    "WHY",
    "WHICH",
    "WHO",
    "HI",
    "AGAIN",
    "HOW_ARE_YOU",
    "EAT",
    "DRINK",
    "STOP",
    "START",
    "WAIT",
    "FINISH",
    "WANT",
    "GIVE",
    "COME_HERE",
    "LOOK",
    "LISTEN",
    "UNDERSTAND",
    "SLEEP",              
    "WAKE_UP",
    "COME",
    "GO",
    "SIT",
    "STAND",
    "WORK",
    "STUDY",
    "HOME",
    "SCHOOL",
    "FRIEND",
    "FAMILY",
    "HAPPY"
]

# Total sequences wanted for each phrase
TOTAL_SEQUENCES = 50

# Number of frames in one sequence
SEQUENCE_LENGTH = 30


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)


# ============================================================
# DATASET PATH
# ============================================================

DATASET_PATH = os.path.join(
    PROJECT_PATH,
    "dataset"
)


# ============================================================
# MEDIAPIPE MODEL PATH
# ============================================================

MODEL_PATH = os.path.join(
    PROJECT_PATH,
    "models",
    "hand_landmarker.task"
)


# ============================================================
# CREATE ALL PHRASE FOLDERS
# ============================================================

for action in ACTIONS:

    phrase_path = os.path.join(
        DATASET_PATH,
        action
    )

    os.makedirs(
        phrase_path,
        exist_ok=True
    )


# ============================================================
# MEDIAPIPE SETUP
# ============================================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=RunningMode.IMAGE,
    num_hands=2
)


detector = HandLandmarker.create_from_options(
    options
)


# ============================================================
# OPEN WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ERROR: Could not open webcam.")

    detector.close()

    exit()


# ============================================================
# INFORMATION
# ============================================================

print()
print("==============================================")
print("     SIGNED LANGUAGE DATASET COLLECTION")
print("==============================================")
print()

print("Target:", TOTAL_SEQUENCES, "sequences per phrase")

print()

print("Phrases:")

for action in ACTIONS:
    print(" -", action)

print()

print("Each frame:")
print("Left hand  = 63 values")
print("Right hand = 63 values")
print("Total      = 126 values")

print()

print("Sequence length:", SEQUENCE_LENGTH, "frames")

print()

print("Press R = Start recording")
print("Press Q = Quit")

print()

print("==============================================")
print()


# ============================================================
# MAIN DATA COLLECTION
# ============================================================

quit_program = False


for action in ACTIONS:

    # --------------------------------------------------------
    # PHRASE PATH
    # --------------------------------------------------------

    phrase_path = os.path.join(
        DATASET_PATH,
        action
    )


    # --------------------------------------------------------
    # FIND EXISTING FILES
    # --------------------------------------------------------

    existing_files = [
        file
        for file in os.listdir(phrase_path)
        if file.endswith(".npy")
    ]

    existing_count = len(existing_files)


    # --------------------------------------------------------
    # IF ALREADY 50, SKIP
    # --------------------------------------------------------

    if existing_count >= TOTAL_SEQUENCES:

        print()
        print(
            action,
            "already has",
            existing_count,
            "sequences."
        )

        print("Skipping", action)

        continue


    # --------------------------------------------------------
    # NEXT SEQUENCE NUMBER
    # --------------------------------------------------------

    sequence_number = existing_count + 1


    print()
    print("==============================================")
    print("CURRENT PHRASE:", action)
    print("Existing:", existing_count)
    print("Target:", TOTAL_SEQUENCES)
    print(
        "Need to collect:",
        TOTAL_SEQUENCES - existing_count
    )
    print("==============================================")
    print()


    # ========================================================
    # COLLECT ALL SEQUENCES FOR CURRENT PHRASE
    # ========================================================

    while sequence_number <= TOTAL_SEQUENCES:

        sequence = []

        recording = False


        # ----------------------------------------------------
        # WAIT FOR USER TO PRESS R
        # ----------------------------------------------------

        print(
            "Ready:",
            action,
            "Sequence",
            sequence_number,
            "/",
            TOTAL_SEQUENCES
        )

        print("Press R to start recording.")
        print("Press Q to quit.")


        while not recording:

            success, frame = cap.read()

            if not success:

                print("ERROR: Could not read webcam frame.")

                quit_program = True

                break


            # Mirror camera
            frame = cv2.flip(frame, 1)


            # ------------------------------------------------
            # CONVERT BGR → RGB
            # ------------------------------------------------

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )


            # ------------------------------------------------
            # CREATE MEDIAPIPE IMAGE
            # ------------------------------------------------

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )


            # ------------------------------------------------
            # DETECT HANDS
            # ------------------------------------------------

            result = detector.detect(
                mp_image
            )


            # ------------------------------------------------
            # DISPLAY INFORMATION
            # ------------------------------------------------

            cv2.putText(
                frame,
                "Phrase: " + action,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Sequence: "
                + str(sequence_number)
                + "/"
                + str(TOTAL_SEQUENCES),
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "READY - Press R",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Hands: "
                + str(len(result.hand_landmarks)),
                (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Q = Quit",
                (20, 195),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )


            # ------------------------------------------------
            # SHOW WEBCAM
            # ------------------------------------------------

            cv2.imshow(
                "Two-Hand Signed Language Dataset Collection",
                frame
            )


            # ------------------------------------------------
            # KEYBOARD
            # ------------------------------------------------

            key = cv2.waitKey(1) & 0xFF


            # Start recording
            if key == ord("r"):

                print()
                print("----------------------------------------------")
                print("Recording started!")
                print("Perform:", action)
                print("Sequence:", sequence_number)
                print("----------------------------------------------")
                print()

                sequence = []

                recording = True


            # Quit
            elif key == ord("q"):

                print()
                print("Stopping dataset collection...")

                quit_program = True

                break


        # ----------------------------------------------------
        # STOP EVERYTHING IF Q WAS PRESSED
        # ----------------------------------------------------

        if quit_program:
            break


        # ====================================================
        # RECORD 30 FRAMES
        # ====================================================

        while recording:

            success, frame = cap.read()

            if not success:

                print("ERROR: Could not read webcam frame.")

                recording = False

                quit_program = True

                break


            # Mirror camera
            frame = cv2.flip(frame, 1)


            # ------------------------------------------------
            # CONVERT BGR → RGB
            # ------------------------------------------------

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )


            # ------------------------------------------------
            # CREATE MEDIAPIPE IMAGE
            # ------------------------------------------------

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )


            # ------------------------------------------------
            # DETECT HANDS
            # ------------------------------------------------

            result = detector.detect(
                mp_image
            )


            # ------------------------------------------------
            # EMPTY HAND DATA
            # ------------------------------------------------

            left_hand = np.zeros(
                63,
                dtype=np.float32
            )

            right_hand = np.zeros(
                63,
                dtype=np.float32
            )


            # ------------------------------------------------
            # PROCESS HANDS
            # ------------------------------------------------

            if result.hand_landmarks:

                for i, hand_landmarks in enumerate(
                    result.hand_landmarks
                ):

                    hand_data = []


                    # ----------------------------------------
                    # GET 21 LANDMARKS
                    # ----------------------------------------

                    for landmark in hand_landmarks:

                        hand_data.append(
                            landmark.x
                        )

                        hand_data.append(
                            landmark.y
                        )

                        hand_data.append(
                            landmark.z
                        )


                    hand_data = np.array(
                        hand_data,
                        dtype=np.float32
                    )


                    # ----------------------------------------
                    # DETERMINE LEFT / RIGHT HAND
                    # ----------------------------------------

                    handedness = result.handedness[i][0]

                    hand_label = (
                        handedness.category_name
                    )


                    if hand_label == "Left":

                        left_hand = hand_data

                    elif hand_label == "Right":

                        right_hand = hand_data


                    # ----------------------------------------
                    # DRAW LANDMARKS
                    # ----------------------------------------

                    for landmark in hand_landmarks:

                        x = int(
                            landmark.x *
                            frame.shape[1]
                        )

                        y = int(
                            landmark.y *
                            frame.shape[0]
                        )

                        cv2.circle(
                            frame,
                            (x, y),
                            5,
                            (0, 255, 0),
                            -1
                        )


            # ------------------------------------------------
            # COMBINE LEFT + RIGHT HAND
            # ------------------------------------------------

            combined_landmarks = np.concatenate(
                [
                    left_hand,
                    right_hand
                ]
            )


            # ------------------------------------------------
            # CHECK 126 VALUES
            # ------------------------------------------------

            if len(combined_landmarks) != 126:

                print(
                    "ERROR: Expected 126 values but got",
                    len(combined_landmarks)
                )

                recording = False

                break


            # ------------------------------------------------
            # ADD FRAME
            # ------------------------------------------------

            sequence.append(
                combined_landmarks
            )


            # ------------------------------------------------
            # DISPLAY RECORDING PROGRESS
            # ------------------------------------------------

            cv2.putText(
                frame,
                "Phrase: " + action,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Sequence: "
                + str(sequence_number)
                + "/"
                + str(TOTAL_SEQUENCES),
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Recording: "
                + str(len(sequence))
                + "/"
                + str(SEQUENCE_LENGTH),
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Hands: "
                + str(len(result.hand_landmarks)),
                (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Q = Quit",
                (20, 195),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )


            # ------------------------------------------------
            # SHOW WEBCAM
            # ------------------------------------------------

            cv2.imshow(
                "Two-Hand Signed Language Dataset Collection",
                frame
            )


            # ------------------------------------------------
            # KEYBOARD
            # ------------------------------------------------

            key = cv2.waitKey(1) & 0xFF


            # Quit during recording
            if key == ord("q"):

                print()
                print("Stopping dataset collection...")

                recording = False

                quit_program = True

                break


            # ------------------------------------------------
            # FINISHED 30 FRAMES
            # ------------------------------------------------

            if len(sequence) == SEQUENCE_LENGTH:

                sequence_array = np.array(
                    sequence,
                    dtype=np.float32
                )


                # --------------------------------------------
                # SAVE FILE
                # --------------------------------------------

                file_name = (
                    f"sequence_{sequence_number:03d}.npy"
                )


                file_path = os.path.join(
                    phrase_path,
                    file_name
                )


                np.save(
                    file_path,
                    sequence_array
                )


                print()
                print("==============================================")
                print("Sequence saved successfully!")
                print("Phrase:", action)
                print("Sequence:", sequence_number)
                print("File:", file_path)
                print("Shape:", sequence_array.shape)
                print("==============================================")
                print()


                # --------------------------------------------
                # NEXT SEQUENCE
                # --------------------------------------------

                sequence_number += 1

                sequence = []

                recording = False


        # ----------------------------------------------------
        # STOP IF Q WAS PRESSED
        # ----------------------------------------------------

        if quit_program:
            break


        # ----------------------------------------------------
        # READY FOR NEXT SEQUENCE
        # ----------------------------------------------------

        if sequence_number <= TOTAL_SEQUENCES:

            print()
            print("----------------------------------------------")
            print(
                "Sequence saved.",
                "Webcam is still open."
            )
            print(
                "Press R for next",
                action,
                "sequence."
            )
            print("----------------------------------------------")
            print()


    # ========================================================
    # STOP IF Q WAS PRESSED
    # ========================================================

    if quit_program:
        break


    # ========================================================
    # PHRASE COMPLETED
    # ========================================================

    print()
    print("**********************************************")
    print(action, "COMPLETED!")
    print("Total sequences:", TOTAL_SEQUENCES)
    print("**********************************************")
    print()


# ============================================================
# CLEANUP
# ============================================================

cap.release()

detector.close()

cv2.destroyAllWindows()


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("==============================================")
print("       DATA COLLECTION COMPLETED")
print("==============================================")
print()

for action in ACTIONS:

    phrase_path = os.path.join(
        DATASET_PATH,
        action
    )

    files = [
        file
        for file in os.listdir(phrase_path)
        if file.endswith(".npy")
    ]

    print(
        action,
        "->",
        len(files),
        "sequences"
    )

print()

print("Target: 50 sequences per phrase")

print("==============================================")
#testing automatic github upload