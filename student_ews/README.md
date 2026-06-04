# Student Early Warning System
## UEL-DS-7010 | MSc Data Science Dissertation
### Predicting Student Dropout Risk — XGBoost + SHAP

---

## Quick start (3 commands)

```bash
pip install flask numpy
python app.py
# Open http://127.0.0.1:5000
```

---

## Full step-by-step setup guide

### Step 1 — Check Python is installed
Open Terminal (Mac/Linux) or Command Prompt (Windows) and run:
```
python --version
```
You need Python 3.8 or higher. If not installed, download from https://www.python.org/downloads/

---

### Step 2 — Open a terminal in the project folder
- **Windows**: Right-click the `student_ews` folder → "Open in Terminal" or "Open PowerShell window here"
- **Mac**: Right-click the `student_ews` folder → "New Terminal at Folder"
- **Linux**: Navigate to the folder and open your terminal

---

### Step 3 — (Recommended) Create a virtual environment
```bash
# Mac / Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```
You will see `(venv)` appear at the start of your prompt. This keeps packages isolated.

---

### Step 4 — Install dependencies
```bash
pip install -r requirements.txt
```
This installs Flask and NumPy — the only two packages needed.

---

### Step 5 — Run the application
```bash
python app.py
```
You will see:
```
=======================================================
  Student Early Warning System — UEL-DS-7010
  XGBoost + SHAP | MSc Data Science Dissertation
=======================================================

  Open your browser at:  http://127.0.0.1:5000
```

---

### Step 6 — Open in your browser
Navigate to:  **http://127.0.0.1:5000**

The application has four sections:
- **Predict** — enter student data and run a prediction
- **Results** — view risk score, SHAP explanation, and recommendations
- **Case Log** — running table of all predictions (for dissertation testing)
- **Model Info** — performance metrics and global SHAP feature chart

---

### Step 7 — Stop the application
Press `Ctrl + C` in the terminal window.

---

## Using the application for dissertation testing

### Scenario 1 — High-risk student
Set: Units Approved Sem 1 = 1, Units Approved Sem 2 = 0,
     Tuition Fees = No, Debtor = Yes, Scholarship = No
Expected: High dropout risk (>55%), multiple red recommendations

### Scenario 2 — Low-risk student
Set: Units Approved Sem 1 = 7, Units Approved Sem 2 = 6,
     Tuition Fees = Yes, Scholarship = Yes, Grade Avg = 14.0
Expected: Low risk, green circle, single monitoring note

### Scenario 3 — Borderline case
Set: Units Approved Sem 1 = 3, Units Approved Sem 2 = 3,
     Tuition Fees = Yes, Scholarship = No, Age = 28
Expected: Moderate risk, amber circle, mixed recommendations

---

## Integrating your trained XGBoost model

Once you have run the Jupyter notebook (`Dissertation_Analysis_Script.ipynb`)
and trained the real XGBoost model, you can replace the simulated weights with
your actual trained model:

1. In the Jupyter notebook, after training, add this cell:
```python
import joblib
joblib.dump(xgb_model, 'models/xgb_model.pkl')
print('Model saved.')
```

2. In app.py, replace the `predict()` function body with:
```python
import joblib
import pandas as pd

MODEL = joblib.load('models/xgb_model.pkl')
FEATURE_ORDER = [...]  # list your 36 features in the order your model expects

def predict(inputs):
    row = pd.DataFrame([{f: inputs.get(f, FEATURE_MEANS[f]) for f in FEATURE_ORDER}])
    probs = MODEL.predict_proba(row)[0]
    # then compute SHAP with TreeExplainer as shown in the notebook
```

---

## Project structure

```
student_ews/
├── app.py                  Main Flask application (backend)
├── requirements.txt        Python dependencies
├── README.md               This file
├── templates/
│   └── index.html          HTML template
├── static/
│   ├── css/
│   │   └── style.css       Stylesheet
│   └── js/
│       └── app.js          Frontend JavaScript
├── models/                 Place your trained .pkl model here
└── data/                   Place your CSV datasets here
```

---

## References

- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. KDD 2016.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS 2017.
- Realinho, V., et al. (2022). Predicting student dropout and academic success. Data, 7(11), 146.
- Tinto, V. (1987). Leaving college. University of Chicago Press.
- EU AI Act (2024). Regulation (EU) 2024/1689. European Parliament.
