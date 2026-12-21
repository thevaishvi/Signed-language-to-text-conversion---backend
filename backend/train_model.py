import os
import numpy as np
import tensorflow as tf

from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


# ==========================================
# 1. PATHS AND SETTINGS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SEQUENCE_LENGTH = 30
FEATURES = 126
EPOCHS = 100
BATCH_SIZE = 16
RANDOM_STATE = 42

MODEL_NAME = "gesture_model_48.keras"
ACTIONS_NAME = "actions_48.npy"


# ==========================================
# 2. LOAD DATA
# ==========================================

X = np.load(os.path.join(BASE_DIR, "X.npy"))
y = np.load(os.path.join(BASE_DIR, "y.npy"))
actions = np.load(os.path.join(BASE_DIR, "actions.npy"))

NUM_CLASSES = len(actions)

print("\n========== DATASET ==========")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Number of gestures:", NUM_CLASSES)

if X.ndim != 3 or X.shape[1:] != (SEQUENCE_LENGTH, FEATURES):
    raise ValueError("Incorrect X shape. Expected (samples, 30, 126).")

if len(X) != len(y):
    raise ValueError("X and y sample counts do not match.")

if NUM_CLASSES < 2:
    raise ValueError("At least two gesture classes are required.")

if not np.isfinite(X).all():
    raise ValueError("Dataset contains NaN or infinite values.")

if np.any(y < 0) or np.any(y >= NUM_CLASSES):
    raise ValueError("Invalid class labels found.")


# ==========================================
# 3. CHECK GESTURE COUNTS
# ==========================================

counts = Counter(y.tolist())

print("\n========== GESTURE COUNTS ==========")

for i, action in enumerate(actions):
    print(f"{action:20} : {counts.get(i, 0)}")

missing_classes = [
    i for i in range(NUM_CLASSES)
    if counts.get(i, 0) == 0
]

if missing_classes:
    raise ValueError(
        "Some gestures have no videos: "
        + str([actions[i] for i in missing_classes])
    )


# ==========================================
# 4. TRAIN AND TEST SPLIT
# ==========================================

rng = np.random.default_rng(RANDOM_STATE)

train_indices = []
test_indices = []

for label in range(NUM_CLASSES):

    indices = np.where(y == label)[0]
    indices = rng.permutation(indices)

    if len(indices) == 1:
        train_indices.extend(indices)
    else:
        test_count = max(1, round(len(indices) * 0.20))
        test_count = min(test_count, len(indices) - 1)

        test_indices.extend(indices[:test_count])
        train_indices.extend(indices[test_count:])

train_indices = np.array(train_indices, dtype=int)
test_indices = np.array(test_indices, dtype=int)

rng.shuffle(train_indices)
rng.shuffle(test_indices)

X_train_all = X[train_indices]
y_train_all = y[train_indices]

X_test = X[test_indices]
y_test = y[test_indices]

print("\nTraining samples:", len(X_train_all))
print("Testing samples:", len(X_test))


# ==========================================
# 5. VALIDATION SPLIT
# ==========================================

training_indices = []
validation_indices = []

for label in range(NUM_CLASSES):

    indices = np.where(y_train_all == label)[0]
    indices = rng.permutation(indices)

    if len(indices) >= 5:
        val_count = max(1, round(len(indices) * 0.20))
        val_count = min(val_count, len(indices) - 1)

        validation_indices.extend(indices[:val_count])
        training_indices.extend(indices[val_count:])
    else:
        training_indices.extend(indices)

training_indices = np.array(training_indices, dtype=int)
validation_indices = np.array(validation_indices, dtype=int)

rng.shuffle(training_indices)
rng.shuffle(validation_indices)

X_train = X_train_all[training_indices]
y_train = y_train_all[training_indices]

X_val = X_train_all[validation_indices]
y_val = y_train_all[validation_indices]

if len(X_val) == 0:
    raise ValueError(
        "Not enough videos to create a validation set. "
        "Add more samples to your dataset."
    )

print("Final training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Training classes:", len(np.unique(y_train)))


# ==========================================
# 6. CLASS WEIGHTS
# ==========================================

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(label): float(min(weight, 10.0))
    for label, weight in zip(classes, weights)
}

print("\nClass weights calculated.")


# ==========================================
# 7. BUILD LSTM MODEL
# ==========================================

model = Sequential([
    Input(shape=(SEQUENCE_LENGTH, FEATURES)),

    LSTM(64, return_sequences=True),
    Dropout(0.3),

    LSTM(64),
    Dropout(0.3),

    Dense(64, activation="relu"),
    Dropout(0.3),

    Dense(NUM_CLASSES, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0005
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ==========================================
# 8. CALLBACKS
# ==========================================

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=15,
        restore_best_weights=True
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        patience=5,
        factor=0.5,
        min_lr=0.00001
    )
]


# ==========================================
# 9. TRAIN MODEL
# ==========================================

print("\n========== TRAINING STARTED ==========")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)


# ==========================================
# 10. TEST MODEL
# ==========================================

print("\n========== TESTING ==========")

loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("Test loss:", loss)
print("Test accuracy:", accuracy * 100, "%")


# ==========================================
# 11. CLASSIFICATION REPORT
# ==========================================

predictions = model.predict(X_test, verbose=0)
predicted_labels = np.argmax(predictions, axis=1)

print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(
    y_test,
    predicted_labels,
    labels=np.arange(NUM_CLASSES),
    target_names=actions.tolist(),
    zero_division=0
))


# ==========================================
# 12. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    predicted_labels,
    labels=np.arange(NUM_CLASSES)
)

np.save(
    os.path.join(BASE_DIR, "confusion_matrix_48.npy"),
    cm
)

print("Confusion matrix shape:", cm.shape)


# ==========================================
# 13. SAVE MODEL AND LABELS
# ==========================================

model.save(
    os.path.join(BASE_DIR, MODEL_NAME)
)

np.save(
    os.path.join(BASE_DIR, ACTIONS_NAME),
    actions
)

print("\n========== TRAINING COMPLETED ==========")
print("Number of gestures:", NUM_CLASSES)
print("Model saved:", MODEL_NAME)
print("Labels saved:", ACTIONS_NAME)

print(
    "Best validation accuracy:",
    max(history.history["val_accuracy"]) * 100,
    "%"
)
