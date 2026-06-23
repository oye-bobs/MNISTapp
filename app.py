from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from PIL import Image

import numpy as np
import cv2
import os

import tensorflow as tf
from tensorflow import keras

# ============================================================
# MODEL
# ============================================================

MODEL_PATH = "mnist_model.keras"

if os.path.exists(MODEL_PATH):
    print("Loading pretrained MNIST model...")
    model = keras.models.load_model(MODEL_PATH)
    print("Model loaded.")
else:
    print("Training MNIST model...")

    model = keras.Sequential([
        keras.layers.Input(shape=(28, 28, 1)),
        keras.layers.Conv2D(32, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),

        keras.layers.Conv2D(64, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),

        keras.layers.Flatten(),

        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.3),

        keras.layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = x_train.reshape((-1, 28, 28, 1))
    x_test = x_test.reshape((-1, 28, 28, 1))

    model.fit(
        x_train,
        y_train,
        epochs=5,
        batch_size=128,
        verbose=1
    )

    loss, acc = model.evaluate(x_test,y_test, verbose=0)
    print(f"Accuracy: {acc:.4f}")

    model.save(MODEL_PATH)
    print("Model saved.")

# ============================================================
# FLASK APP
# ============================================================

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ============================================================
# HELPERS
# ============================================================

def allowed_file(filename):
    return (
        "." in filename and
        filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def preprocess_image(image_array):

    if len(image_array.shape) == 3:

        if image_array.shape[2] == 4:
            gray = cv2.cvtColor(image_array, cv2.COLOR_RGBA2GRAY)
        else:
            gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)

    else:
        gray = image_array

    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    kernel = np.ones((3, 3), np.uint8)

    thresh = cv2.morphologyEx(
        thresh,
        cv2.MORPH_CLOSE,
        kernel
    )

    return thresh


def extract_digits(thresh):

    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = sorted(
        contours,
        key=lambda c: cv2.boundingRect(c)[0]
    )

    digits = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < 150:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        if w < 8 or h < 8:
            continue

        padding = 10

        x1 = max(0, x - padding)
        y1 = max(0, y - padding)

        x2 = min(thresh.shape[1], x + w + padding)
        y2 = min(thresh.shape[0], y + h + padding)

        digit_img = thresh[y1:y2, x1:x2]

        digits.append((x, digit_img))

    return digits


def prepare_digit_for_mnist(digit_img):

    h, w = digit_img.shape

    size = max(h, w)

    square = np.zeros((size, size), dtype=np.uint8)

    y_offset = (size - h) // 2
    x_offset = (size - w) // 2

    square[
        y_offset:y_offset + h,
        x_offset:x_offset + w
    ] = digit_img

    resized = cv2.resize(
        square,
        (28, 28),
        interpolation=cv2.INTER_AREA
    )

    normalized = resized.astype("float32") / 255.0

    return normalized.reshape(1, 28, 28, 1)


# ============================================================
# ROUTES
# ============================================================

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload_file():

    if "file" not in request.files:
        return jsonify({
            "success": False,
            "error": "No file uploaded"
        }), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({
            "success": False,
            "error": "No file selected"
        }), 400

    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "error": "Only PNG, JPG and JPEG files are allowed"
        }), 400

    try:

        image = Image.open(file.stream)

        image_array = np.array(image)

        thresh = preprocess_image(image_array)

        digit_regions = extract_digits(thresh)

        recognized_digits = []

        for _, digit_img in digit_regions:

            digit_input = prepare_digit_for_mnist(digit_img)

            prediction = model.predict(
                digit_input,
                verbose=0
            )[0]

            digit = int(np.argmax(prediction))
            confidence = float(np.max(prediction))

            if confidence >= 0.70:
                recognized_digits.append({
                    "digit": digit,
                    "confidence": round(confidence, 4)
                })

        extracted_text = "".join(
            str(d["digit"])
            for d in recognized_digits
        )

        filename = secure_filename(file.filename)

        save_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        image.save(save_path)

        return jsonify({
            "success": True,
            "filename": filename,
            "extracted_text": extracted_text if extracted_text else "(No digits detected)",
            "recognized_digits": recognized_digits
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    app.run(debug=True)