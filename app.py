from __future__ import annotations

from flask import Flask, render_template, request
import pandas as pd

from ml_pipeline import FEATURES, LABELS, build_suggestion, load_model


app = Flask(__name__)
bundle = load_model()
model = bundle["model"]


def _parse_int(form, key: str) -> int:
    value = form.get(key, "0").strip()
    return int(value) if value else 0


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    form_data = {feature: 0 for feature in FEATURES}
    form_data["age"] = 30

    if request.method == "POST":
        form_data = {feature: _parse_int(request.form, feature) for feature in FEATURES}
        frame = pd.DataFrame([form_data])
        predicted_class = int(model.predict(frame)[0])
        probabilities = model.predict_proba(frame)[0]
        result = {
            "label": LABELS[predicted_class],
            "confidence": f"{max(probabilities) * 100:.1f}%",
            "suggestion": build_suggestion(predicted_class),
        }

    return render_template("index.html", result=result, form_data=form_data)


if __name__ == "__main__":
    app.run(debug=True)
