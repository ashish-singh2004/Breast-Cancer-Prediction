# BreastCare AI

A working machine learning mini project for breast health risk screening using symptom inputs.

## What this project does

- takes symptom data from a web form
- predicts `Low Risk`, `Moderate Risk`, or `High Risk`
- gives a suggestion based on the predicted class
- runs as a small Flask web app

## Important note

This project is for academic demonstration only. It does not diagnose breast cancer and should not be used as a medical tool.

## Files

- `app.py` - Flask web app
- `ml_pipeline.py` - dataset generation, model training, model loading
- `train_model.py` - trains and saves the ML model
- `templates/index.html` - frontend page
- `static/style.css` - frontend styling

## How to run

1. Install dependencies:
   `pip install -r requirements.txt`
2. Train the model:
   `python train_model.py`
3. Run the app:
   `python app.py`
4. Open:
   `http://127.0.0.1:5000`

## Suggested viva explanation

This mini project uses a Random Forest classifier trained on a synthetic symptom dataset. It predicts breast health risk levels from symptoms such as lump, discharge, pain, dimpling, and family history. The model is integrated with a Flask frontend for real-time predictions.
