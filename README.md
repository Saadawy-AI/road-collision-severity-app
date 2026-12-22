<div align="center">

# 🚨 Road Collision Severity — Prediction App

### CatBoost Inference · Streamlit · Interactive Probability Dashboard

<p>
  <a href="https://road-collision-severity-app.streamlit.app/"><img src="https://img.shields.io/badge/Live%20App-Open%20Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Streamlit app"></a>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/CatBoost-Inference-FF6600?style=for-the-badge" alt="CatBoost">
  <img src="https://img.shields.io/badge/Plotly-Visualizations-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly">
</p>

**A Streamlit interface that loads a trained CatBoost model and predicts one of three road-collision severity levels from user-provided incident details.**

</div>

---

## 🎯 Overview

This repository contains the interactive inference application for the Road Collision Severity project. It loads the serialized CatBoost model and its feature metadata, gathers incident attributes through a structured Streamlit form, and displays the predicted severity together with class probabilities.

The model-development notebooks and broader analysis are maintained in the companion repository: [Road-Collisions-ML](https://github.com/Saadawy-AI/Road-Collisions-ML).

## 🖥️ Live demo

[![Open live Streamlit application](https://img.shields.io/badge/Launch%20the%20App-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://road-collision-severity-app.streamlit.app/)

## 🧩 Application flow

```mermaid
flowchart TD
    A[User enters collision details] --> B[Build one-row feature DataFrame]
    B --> C[Align columns with saved feature metadata]
    C --> D[Create CatBoost Pool]
    D --> E[Load trained CatBoost model]
    E --> F[Predict severity and class probabilities]
    F --> G[Display Low / Medium / High result]
    F --> H[Probability table and charts]
```

## 🚦 Prediction classes

| Encoded class | Display label |
|---:|---|
| 1 | Low Severity |
| 2 | Medium Severity |
| 3 | High Severity |

The interface uses colour-coded result cards and probability visualizations to make the output easier to interpret.

## 📝 Input groups

The form is organized into incident-information sections:

| Section | Example inputs |
|---|---|
| Location | District and highway selection |
| Collision details | Enhanced severity and police attendance |
| Time | Day of month, hour, and minute |
| Day type | Workday selection; weekend is derived automatically |
| Additional model features | Loaded dynamically from the saved feature metadata |

For the time input, the selected hour and minute are converted to a fractional-hour feature before inference. Feature order is aligned to the metadata saved alongside the model.

## 📊 Prediction output

When the user selects **Predict Severity**, the app displays:

- The predicted severity class.
- A probability table for the available classes.
- A bar chart for class probabilities.
- A Plotly pie chart for the same probability distribution.

## 🗂️ Repository structure

```text
road-collision-severity-app/
├── app.py
├── catboost_model.pkl
├── cat_features.pkl
├── categorical_unique_values.pkl
├── feature_names.pkl
├── requirements.txt
└── README.md
```

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI and CatBoost inference logic |
| `catboost_model.pkl` | Serialized trained CatBoost model |
| `cat_features.pkl` | Categorical feature metadata |
| `categorical_unique_values.pkl` | Saved categorical value metadata |
| `feature_names.pkl` | Expected model feature names and ordering |
| `requirements.txt` | Runtime dependencies |

## 🚀 Run locally

### 1. Clone the repository

```bash
git clone https://github.com/Saadawy-AI/road-collision-severity-app.git
cd road-collision-severity-app
```

### 2. Create an environment and install dependencies

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Start Streamlit

```bash
streamlit run app.py
```

Open the local URL printed in the terminal (usually `http://localhost:8501`).

## 🧰 Technology stack

| Area | Technology |
|---|---|
| Application | Streamlit |
| Model inference | CatBoost |
| Data preparation | Pandas, NumPy |
| Model artifact loading | Joblib |
| Visualizations | Plotly and Streamlit charts |

## ⚠️ Responsible use

This project is an educational machine-learning demonstration. Predictions are estimates from a trained model and may be affected by data coverage, class imbalance, feature quality, and differences between training data and real incidents. Do not use the output as an official road-safety assessment, emergency response instruction, insurance decision, or substitute for expert review.

## 🔗 Related project

[**Road-Collisions-ML — source analysis, training notebooks, and model evaluation**](https://github.com/Saadawy-AI/Road-Collisions-ML)

## 👤 Author

**Muhammad Mostafa Saadawy**  
[GitHub](https://github.com/Saadawy-AI) · [LinkedIn](https://www.linkedin.com/in/muhammad-saadawy) · [Portfolio](https://saadawy-portfolio.vercel.app)

---

<p align="center"><sub>Interactive machine-learning inference · CatBoost · Streamlit</sub></p>

<!-- Profile repository ordering refresh: position 13 of 14 -->
