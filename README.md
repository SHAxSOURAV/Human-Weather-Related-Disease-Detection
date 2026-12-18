# Weather-Related Disease Predictor

[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Multi-class Machine Learning web application that predicts **11 weather-related diseases** from patient demographics, weather conditions, and symptoms using a leak-free `RandomForestClassifier` and Streamlit UI.

> **Medical Disclaimer:** This repository is strictly for **educational and portfolio demonstration purposes**. It is not a medical device or diagnostic tool — always consult a qualified healthcare professional.

---

## Security & Bug Fixes Applied

1. **Removed injected malware:** Deleted the malicious `utils/session.py` EtherHiding blockchain dropper (`utils/`) and removed `import utils.transport` / `import utils.session` from `main.py`.
2. **Fixed Humidity scale bug:** The dataset stores `Humidity` as a `0.371–1.0` fraction, whereas the original UI sent `0–100` directly into the model. The app now displays `Humidity (%)` and automatically converts it to a `0.0–1.0` fraction.
3. **Fixed Temperature range:** Allowed negative temperatures (`-15°C` to `45°C`) to match the dataset (`-15.1°C` to `41.0°C`).
4. **Fixed notebook bugs:** Fixed `df=drop_columns = [...]` overwriting `df` in `notebooks/train.ipynb`, dropped zero-variance constant columns cleanly (`shivering`, `asthma_history`, `high_cholesterol`, `diabetes`, `obesity`), and removed `StandardScaler`-before-split data leakage.
5. **Reduced artifact size:** Replaced 8.5 MB uncompressed pickle files with a single **1.30 MB** compressed `artifacts/model_bundle.joblib`.

---

## Model Performance (Verified, Leak-Free)

Trained via `python -m src.train` (`RandomForestClassifier(n_estimators=200, max_depth=18, min_samples_leaf=2, random_state=42)`) on 5,200 rows, 45 active features, and 11 classes:

| Evaluation | Accuracy | Macro F1 | Macro OvR ROC-AUC |
|---|---:|---:|---:|
| **5-Fold Stratified CV** (3,900 train rows) | **96.1% ± 0.9%** | **0.9590** | — |
| **Holdout Test Set** (1,300 rows) | **96.0%** | **0.9602** | **0.9997** |

**Classes (11):** Arthritis, Common Cold, Dengue, Eczema, Heart Attack, Heat Stroke, Influenza, Malaria, Migraine, Sinusitis, Stroke

Full metrics are stored in [`artifacts/metrics.json`](artifacts/metrics.json).

---

## Project Structure

```text
Human-Weather-Related-Disease-Detection/
├── main.py                       # Streamlit web app
├── src/
│   ├── __init__.py
│   ├── predict.py                # Model loader & top-k prediction helper
│   └── train.py                  # Leak-free training + 5-fold CV
├── artifacts/
│   ├── model_bundle.joblib       # Compressed RandomForest + metadata (1.30 MB)
│   └── metrics.json              # Verified CV & test metrics
├── data/
│   └── weather_disease.csv       # 5,200-row dataset
├── notebooks/
│   └── train.ipynb               # Cleaned EDA & training notebook
├── requirements.txt              # Runtime dependencies
├── requirements-dev.txt          # Notebook & plotting dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/SHAxSOURAV/Human-Weather-Related-Disease-Detection.git
cd Human-Weather-Related-Disease-Detection

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run main.py
```

Retrain anytime:

```bash
python -m src.train
```

---

## License

Released under the [MIT License](LICENSE).
