"""
app.py - the Flask web server (the "brain" of the website).

HOW FLASK WORKS (beginner explanation)
  * A "route" connects a web address (URL) to a Python function.
      @app.route("/about")  ->  when the browser opens /about, run about()
  * render_template("about.html") builds an HTML page from the files in /templates.
  * jsonify({...}) sends data (not a page) back to JavaScript.

PAGES      /  /analyze  /about  /team
API        GET  /api/status    -> is the trained model connected?
           POST /api/analyze   -> upload image, get prediction + Grad-CAM

Run with:   python app.py      then open http://127.0.0.1:5000
"""
import json
import logging

from flask import Flask, jsonify, render_template, request

import config
import content
from model.gradcam import GradCAM, colorize, describe_heatmap, overlay
from model.loader import get_model_state
from model.predictor import predict
from utils.preprocessing import (colorfulness_warning, load_image, to_data_url,
                                 to_model_array, to_square_resized)
from utils.samples import list_samples
from utils.validation import ValidationError, validate_upload

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("neuroscan")


def create_app() -> Flask:
    app = Flask(__name__)
    # Flask itself refuses requests bigger than this (small allowance for form overhead).
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_BYTES + 1024 * 1024

    # ------------------------------ PAGES ------------------------------
    @app.route("/")
    def home():
        return render_template("index.html", active="home")

    @app.route("/analyze")
    def analyze():
        return render_template("analyze.html", active="analyze", max_mb=config.MAX_UPLOAD_MB,
                               max_bytes=config.MAX_UPLOAD_BYTES, min_side=config.MIN_IMAGE_SIDE)

    @app.route("/about")
    def about():
        return render_template("about.html", active="about", objectives=content.OBJECTIVES,
                               methodology=content.METHODOLOGY, papers=content.PAPERS, tech=content.TECH)

    @app.route("/team")
    def team():
        return render_template("team.html", active="team", group=content.GROUP,
                               guide=content.GUIDE, members=content.TEAM_MEMBERS)

    @app.route("/samples")
    def samples():
        return render_template("samples.html", active="samples")

    # ------------------------------ API ------------------------------
    @app.route("/api/samples")
    def api_samples():
        """List the sample images found in static/img/samples/<class>/ (nothing is invented)."""
        items = list_samples()
        counts = {k: sum(1 for i in items if i["class"] == k) for k in config.SAMPLE_CLASSES}
        return jsonify({"ok": True, "samples": items, "counts": counts, "credit": content.SAMPLES_CREDIT})

    @app.route("/api/status")
    def status():
        """Tells the frontend honestly whether the trained model is connected."""
        return jsonify({"ok": True, "model": get_model_state().public()})

    @app.route("/api/metrics")
    def api_metrics():
        """Real test-set results from training (model/weights/metrics.json). Nothing is shown if the file is absent."""
        path = config.METRICS_PATH
        if not path.is_file():
            return jsonify({"ok": True, "available": False})
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return jsonify({"ok": True, "available": False, "error": "metrics.json could not be read"})
        return jsonify({"ok": True, "available": True, "metrics": data})

    @app.route("/api/analyze", methods=["POST"])
    def api_analyze():
        # STEP 1: validate the upload (raises ValidationError if bad)
        try:
            data = validate_upload(request.files.get("image"))
        except ValidationError as err:
            return _error(err.message, err.code, 400)

        # STEP 2: preprocess (Pillow + OpenCV + NumPy)
        try:
            rgb = to_square_resized(load_image(data))      # uint8 (224, 224, 3) for display
            array = to_model_array(rgb)                    # float32 (3, 224, 224) for the model
        except Exception:  # noqa: BLE001
            log.exception("Preprocessing failed")
            return _error("The image could not be processed.", "preprocess_failed", 422)

        warnings = []
        warn = colorfulness_warning(rgb)
        if warn:
            warnings.append(warn)

        state = get_model_state()
        response = {
            "ok": True,
            "model_status": state.public(),
            "prediction": None,          # stays None unless the REAL model produced one
            "explanation": None,
            "gradcam_message": None,
            "warnings": warnings,
            "images": {"original": to_data_url(rgb), "heatmap": None, "overlay": None},
        }

        # STEP 3: model not connected -> be honest, show NO prediction
        if not state.ready:
            response["gradcam_message"] = ("Grad-CAM needs the trained model. It will appear here "
                                           "automatically once the model is connected.")
            return jsonify(response)

        # STEP 4: real prediction
        try:
            result = predict(state.model, array)
        except Exception:  # noqa: BLE001
            log.exception("Prediction failed")
            return _error("The model failed while analysing this image.", "inference_failed", 500)
        response["prediction"] = result

        # STEP 5: Grad-CAM for the predicted class (failure here must not hide the prediction)
        try:
            cam = GradCAM(state.model, config.GRADCAM_TARGET_LAYER).generate(array, result["class_index"])
            response["images"]["heatmap"] = to_data_url(colorize(cam))
            response["images"]["overlay"] = to_data_url(overlay(rgb, cam))
            response["explanation"] = describe_heatmap(cam)["text"]
        except Exception as exc:  # noqa: BLE001
            log.exception("Grad-CAM failed")
            response["gradcam_message"] = f"Grad-CAM could not be generated: {exc}"
        return jsonify(response)

    # --------------------------- ERROR HANDLING ---------------------------
    @app.errorhandler(413)
    def too_big(_e):
        return _error(f"File is too large. Maximum size is {config.MAX_UPLOAD_MB} MB.", "too_large", 413)

    @app.errorhandler(404)
    def not_found(_e):
        if request.path.startswith("/api/"):
            return _error("Not found.", "not_found", 404)
        return render_template("error.html", active="", code=404, text="Page not found."), 404

    @app.errorhandler(405)
    def bad_method(_e):
        return _error("Method not allowed.", "method_not_allowed", 405)

    @app.errorhandler(500)
    def server_error(_e):
        if request.path.startswith("/api/"):
            return _error("Unexpected server error.", "server_error", 500)
        return render_template("error.html", active="", code=500, text="Something went wrong."), 500

    return app


def _error(message: str, code: str, http_status: int):
    return jsonify({"ok": False, "error": {"code": code, "message": message}}), http_status


app = create_app()

if __name__ == "__main__":
    log.info("Model status: %s", get_model_state().public())
    # debug=True reloads on code changes. Turn it OFF for the final demo.
    app.run(host="127.0.0.1", port=5000, debug=True)
