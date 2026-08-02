# 🌱 Crop Recommendation System

An **inference-only** web application that predicts the most suitable crop for a piece of land based on soil and environmental parameters and explains *why* with SHAP and a natural-language (NLG) explanation.

Built with **Streamlit**, **XGBoost**, and **SHAP**.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Train the model (optional)](#train-the-model-optional)
  - [Run the application](#run-the-application)
- [Usage](#usage)
- [Model & Artifacts](#model--artifacts)
- [Milestones](#milestones)
- [Documentation](#documentation)

---

## Overview

Given seven soil/environment inputs:

- **N** — Nitrogen
- **P** — Phosphorus
- **K** — Potassium
- **Temperature** (°C)
- **Humidity** (%)
- **pH**
- **Rainfall** (mm)

the application returns:

1. A **recommended crop** and the model's **confidence**.
2. A **natural-language explanation** describing which factors drove the decision.
3. A **SHAP bar chart** visualizing each feature's contribution (red = positive, blue = negative).

---

## Project Structure

```
dssproject/
├── dataset/
│   └── Crop_recommendation.csv          # raw training data
├── docs/
│   ├── implementation.md
│   └── ui-spec.md
├── model/
│   ├── xgb_model.json                   # trained XGBoost model
│   ├── scaler.pkl                       # fitted StandardScaler
│   └── label_encoder.pkl                # fitted LabelEncoder
├── notebooks/
│   └── train.ipynb                      # original research notebook (unchanged)
├── output/                              # notebook outputs (plots, metrics)
├── src/
│   ├── __init__.py
│   ├── model.py                         # load model + prediction
│   ├── nlg.py                           # natural-language explanation
│   └── train_model.py                   # train & save the model (run once)
├── app/
│   └── main.py                          # Streamlit application
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## How It Works

1. **Model loading** (`src/model.py`)
   - Uses `XGBClassifier.load_model` on `model/xgb_model.json`.
   - Loads the fitted `StandardScaler` and `LabelEncoder` via `joblib`.

2. **Prediction** (`src/model.py`)
   - Repeats the exact preprocessing from the notebook:
     - Orders features → scales with the saved scaler → predicts.
   - Returns the crop label and class probability.

3. **Explainability** (`app/main.py`)
   - Builds a `shap.TreeExplainer` from the model (cached).
   - Computes SHAP values for the input instance.
   - Plots the contributions for the predicted class.

4. **NLG** (`src/nlg.py`)
   - Recapitulates the notebook's explanation logic:
     - High confidence (≥80%) → "highly recommends".
     - Lists the top positive (supporting) and negative (warning) SHAP factors with their actual values.

---

## Getting Started

### Prerequisites

- **Python** >= 3.12
- **[uv](https://docs.astral.sh/uv/)** (recommended) — the project uses `uv.lock`
  > Tradeoff with your package manager if you prefer; the project is Python and package-agnostic.

### Installation

```bash
# Install dependencies (uses uv, per the lock file)
uv sync

# Activate the virtual environment
source .venv/bin/activate
```

Alternatively with `pip`:

```bash
pip install -e .
```

> The app also imports `scikit-learn` (transitively pulled in by `xgboost`) for
> `StandardScaler` / `LabelEncoder`.

### Train the model (optional)

Trained artifacts already commit in `model/` (see [Model & Artifacts](#model--artifacts)),
so you can skip this step. To regenerate them:

```bash
python src/train_model.py
```

This reproduces the notebook's training, runs `RandomizedSearchCV` over an
XGBoost classifier, and saves `xgb_model.json`, `scaler.pkl`, and
`label_encoder.pkl` into `model/`.

### Run the application

```bash
streamlit run app/main.py
```

Open the printed URL (default: `http://localhost:8501`).

---

## Usage

1. Fill in the seven soil/environment fields.
2. Click **Predict Crop**.
3. Read the recommendation, the NLG explanation, and the SHAP chart.

---

## Model & Artifacts

| File                    | Description                                  |
|-------------------------|----------------------------------------------|
| `model/xgb_model.json`  | Trained XGBoost classifier (multi-class)      |
| `model/scaler.pkl`      | Fitted `StandardScaler`                       |
| `model/label_encoder.pkl` | Fitted `LabelEncoder` (crop labels)         |

> **Note:** The original `notebooks/train.ipynb` does **not** save the model.
> The `src/train_model.py` script is the source of the committed artifacts.

---

## Milestones

1. **Load trained model** — `src/model.py` (`load_model`, `predict_crop`).
2. **Streamlit UI** — `app/main.py` input form + prediction display.
3. **SHAP integration** — `TreeExplainer` visualization in the UI.
4. **NLG explanation** — `src/nlg.py` readable recommendation text in the UI.

---

## Documentation

See `docs/` for additional implementation and UI-spec notes.

---

## License

Not specified yet — contact the project owner before reuse.