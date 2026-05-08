from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import cv2
import os
import base64
from werkzeug.utils import secure_filename
from skimage.measure import shannon_entropy

# ─────────────────────────────────────────────
# Flask App Configuration
# ─────────────────────────────────────────────
app = Flask(__name__)

# Upload folder
UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# External Dataset Path (for future retraining)
DATASET_PATH = r"D:\liverscan-ai_dataset"

# Allowed image formats
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

# Image size (must match training)
IMG_SIZE = 256

# ─────────────────────────────────────────────
# Load Trained Model
# ─────────────────────────────────────────────
print("Loading AI model...")
model = tf.keras.models.load_model("liver_model.keras")
print("Model loaded successfully!")

# ─────────────────────────────────────────────
# Class Labels
# ─────────────────────────────────────────────
CLASS_LABELS = {
    0: "F0 – No Fibrosis",
    1: "F1 – Portal Fibrosis",
    2: "F2 – Periportal Fibrosis",
    3: "F3 – Septal Fibrosis",
    4: "F4 – Cirrhosis",
}

SEVERITY = {
    0: "normal",
    1: "mild",
    2: "moderate",
    3: "severe",
    4: "critical",
}

# ─────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────

def allowed_file(filename):
    return "." in filename and \
           filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ─────────────────────────────────────────────
# Image Preprocessing
# ─────────────────────────────────────────────
def preprocess_image(image_path):
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError("Image could not be loaded")

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    return img


# ─────────────────────────────────────────────
# Physics-Based Feature Extraction
# ─────────────────────────────────────────────
def extract_features(image_path):

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise ValueError("Feature extraction failed")

    img = cv2.resize(img, (224, 224))

    # Mean intensity
    mean_intensity = float(np.mean(img))

    # Entropy
    entropy = float(shannon_entropy(img))

    # Standard deviation
    std_dev = float(np.std(img))

    # Attenuation
    top = np.mean(img[:50, :])
    bottom = np.mean(img[-50:, :])
    attenuation = float(top - bottom)

    # Sharpness using Laplacian
    laplacian_var = float(cv2.Laplacian(img, cv2.CV_64F).var())

    # Scan Quality Index (SQI)
    sqi = min(
        100,
        round(
            (laplacian_var / 500) * 40 +
            (std_dev / 80) * 40 +
            (entropy / 8) * 20,
            1
        )
    )

    return {
        "mean": round(mean_intensity, 2),
        "entropy": round(entropy, 2),
        "std": round(std_dev, 2),
        "attenuation": round(attenuation, 2),
        "sqi": sqi,
    }


# ─────────────────────────────────────────────
# Encode Image for Frontend Display
# ─────────────────────────────────────────────
def encode_image(image_path):

    with open(image_path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("utf-8")

    return encoded


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():

    try:

        file = request.files.get("file")

        # Validate upload
        if not file or file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        if not allowed_file(file.filename):
            return jsonify({"error": "Unsupported file format"}), 400

        # Secure filename
        filename = secure_filename(file.filename)

        # Save image
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        # Preprocess image
        img = preprocess_image(filepath)

        # AI Prediction
        preds = model.predict(img)

        class_id = int(np.argmax(preds))
        confidence = float(np.max(preds)) * 100

        # Probability distribution
        all_probs = []

        for i, p in enumerate(preds[0]):
            all_probs.append({
                "label": CLASS_LABELS[i],
                "prob": round(float(p) * 100, 1)
            })

        # Physics Features
        features = extract_features(filepath)

        # Encode image
        img_b64 = encode_image(filepath)

        # Response
        return jsonify({
            "prediction": CLASS_LABELS[class_id],
            "class_id": class_id,
            "severity": SEVERITY[class_id],
            "confidence": round(confidence, 1),
            "all_probs": all_probs,
            "features": features,
            "image_b64": img_b64,
        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


# ─────────────────────────────────────────────
# Run App
# ─────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True)