import os
from pathlib import Path

from flask import Flask, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from train import load_model, predict_image


ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"}
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
DEFAULT_MODEL_PATH = BASE_DIR / "outputs" / "best_model.pth"

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MODEL = None
DEVICE = None
MODEL_ERROR = None


def allowed_file(filename: str) -> bool:
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def init_model() -> None:
    global MODEL, DEVICE, MODEL_ERROR

    model_path = os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH))
    if not Path(model_path).exists():
        MODEL_ERROR = f"Model not found at: {model_path}. Train first or set MODEL_PATH environment variable."
        return

    try:
        MODEL, DEVICE = load_model(model_path)
        MODEL_ERROR = None
    except Exception as exc:  # noqa: BLE001
        MODEL_ERROR = f"Failed to load model: {exc}"


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    class_probs = None
    image_url = None
    error = MODEL_ERROR

    if request.method == "POST":
        if MODEL is None:
            error = MODEL_ERROR or "Model is not loaded."
        elif "image" not in request.files:
            error = "No file part found in request."
        else:
            file = request.files["image"]
            if file.filename == "":
                error = "Please choose an image file."
            elif not allowed_file(file.filename):
                error = "Unsupported file type. Use png/jpg/jpeg/bmp/tif/tiff/webp."
            else:
                filename = secure_filename(file.filename)
                save_path = UPLOAD_DIR / filename
                file.save(save_path)

                try:
                    prediction, confidence, class_probs = predict_image(
                        str(save_path),
                        model=MODEL,
                        device=DEVICE,
                        return_probs=True,
                    )
                    image_url = f"/uploads/{filename}"
                except Exception as exc:  # noqa: BLE001
                    error = f"Prediction failed: {exc}"

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        class_probs=class_probs,
        image_url=image_url,
        error=error,
    )


@app.route("/uploads/<path:filename>")
def uploaded_file(filename: str):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


if __name__ == "__main__":
    init_model()
    app.run(host="127.0.0.1", port=5000, debug=False)
