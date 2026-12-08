"""
Flask app: spine and pelvis measurements in, screening result out.

The model (model/pipeline.joblib) and its decision rule (model/metadata.json) come from
analysis/evaluate.py --save. The app says "Normal" only if P(Normal) reaches the
threshold stored in metadata.json; otherwise it names the more likely disease and
recommends a follow-up. Missing a disease is treated as the costlier error.

History logging to PostgreSQL is optional: set DATABASE_URL in .env (see .env.example and
schema.sql). Without it the app still predicts and stores nothing.

Run:  venv/bin/python app_ortho.py     → http://127.0.0.1:2070
"""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from flask import Flask, render_template, request, send_from_directory

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

MODEL = joblib.load(ROOT / "model" / "pipeline.joblib")
META = json.loads((ROOT / "model" / "metadata.json").read_text())
FEATURES = META["features"]
THRESHOLD = META["normal_threshold"]
RANGES = META["input_range_seen_in_training"]

# form field -> dataset column; PI is not asked: it is always PT + SS
FIELDS = {"PT": "pelvic_tilt", "LLA": "lumbar_lordosis_angle", "SS": "sacral_slope",
          "PR": "pelvic_radius", "DS": "degree_spondylolisthesis"}
LABELS = {"pelvic_incidence": "Pelvic incidence", "pelvic_tilt": "Pelvic tilt",
          "lumbar_lordosis_angle": "Lumbar lordosis angle", "sacral_slope": "Sacral slope",
          "pelvic_radius": "Pelvic radius", "degree_spondylolisthesis": "Grade of spondylolisthesis"}

app = Flask(__name__, static_folder="templates/image", static_url_path="/img")


def save_record(profile: dict, values: dict, result: dict) -> str:
    """Insert one row into `record`. Returns a status line for the result page."""
    url = os.getenv("DATABASE_URL")
    if not url:
        return "History is off (no DATABASE_URL in .env), so nothing was stored."
    import psycopg
    try:
        with psycopg.connect(url, connect_timeout=3) as conn:  # commits on success
            conn.execute(
                "INSERT INTO record (name, gender, age, height, weight, job, pelvic_incidence, pelvic_tilt,"
                " lumbar_lordosis, sacral_slope, pelvic_radius, degree_spondylolisthesis, predicted_class,"
                " p_hernia, p_normal, p_spondylolisthesis)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (profile["Name"] or None, profile["Gender"] or None, profile["Age"], profile["Height"],
                 profile["Weight"], profile["Job"] or None, values["pelvic_incidence"],
                 values["pelvic_tilt"], values["lumbar_lordosis_angle"], values["sacral_slope"],
                 values["pelvic_radius"], values["degree_spondylolisthesis"], result["label"],
                 *[round(result["proba"][c], 4) for c in ("Hernia", "Normal", "Spondylolisthesis")]))
        return "Saved to the history table."
    except Exception as e:  # the prediction is still shown if the database is down
        app.logger.warning("Database insert failed: %s", e)
        return f"Could not save to the history table ({type(e).__name__})."


def parse(form) -> tuple:
    """Returns (values, errors). values holds all 6 measurements; PI = PT + SS."""
    values, errors = {}, []
    for field, col in FIELDS.items():
        raw = (form.get(field) or "").strip().replace(",", ".")
        try:
            v = float(raw)
            if not np.isfinite(v):
                raise ValueError
            values[col] = v
        except ValueError:
            errors.append(f"{LABELS[col]}: enter a number.")
    if not errors:
        values["pelvic_incidence"] = values["pelvic_tilt"] + values["sacral_slope"]
    return values, errors


def opt_number(form, key):
    try:
        return float(form.get(key)) if form.get(key) not in (None, "") else None
    except ValueError:
        return None


def predict(values: dict) -> dict:
    x = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
    proba = dict(zip(MODEL.classes_, MODEL.predict_proba(x)[0].tolist()))
    if proba["Normal"] >= THRESHOLD:
        label = "Normal"
    else:
        label = max(("Hernia", "Spondylolisthesis"), key=proba.get)
    most_likely = max(proba, key=proba.get)
    return {"label": label, "proba": proba, "most_likely": most_likely,
            "shifted": label != most_likely}  # the safety rule changed the answer


def out_of_range(values: dict) -> list:
    return [f"{LABELS[c]} {values[c]:.1f} is outside the range in the training data ({lo} to {hi})."
            for c, (lo, hi) in RANGES.items() if not lo <= values[c] <= hi]


@app.route("/bootstrap/<path:name>")
def bootstrap_files(name):
    return send_from_directory(ROOT / "bootstrap", name)


@app.route("/")
def home():
    return render_template("home.html", meta=META)


@app.route("/form")
def form():
    return render_template("form.html", ranges=RANGES, labels=LABELS, data={}, errors=[])


@app.route("/predict", methods=["GET", "POST"])
def predict_page():
    if request.method == "GET":
        return form()
    values, errors = parse(request.form)
    if errors:
        return render_template("form.html", ranges=RANGES, labels=LABELS, data=request.form,
                               errors=errors), 400
    result = predict(values)
    profile = {"Name": request.form.get("Name", "").strip(), "Gender": request.form.get("Gender", ""),
               "Age": opt_number(request.form, "Age"), "Height": opt_number(request.form, "Height"),
               "Weight": opt_number(request.form, "Weight"), "Job": request.form.get("Job", "").strip()}
    status = save_record(profile, values, result)
    return render_template("result.html", values=values, labels=LABELS, profile=profile, result=result,
                           threshold=THRESHOLD, meta=META, warnings=out_of_range(values), status=status)


if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG") == "1", port=2070)
