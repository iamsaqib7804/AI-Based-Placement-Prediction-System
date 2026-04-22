# PlaceIQ — Placement Prediction System

A beautiful ML-powered web application that predicts student placement chances using a Voting Classifier (Random Forest + Gradient Boosting + Logistic Regression) with a rule-based adjustment layer.

---

## 🚀 Quick Start (VS Code)

### Step 1 — Open Folder
Open the `placement_app` folder in VS Code.

### Step 2 — Create Virtual Environment (recommended)
Open the integrated terminal (`Ctrl+`` ` ``) and run:

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Run the App
```bash
python app.py
```

### Step 5 — Open in Browser
Navigate to: **http://127.0.0.1:5000**

---

## 📁 Project Structure

```
placement_app/
├── app.py                   # Flask backend + ML models
├── placements_dataset.csv   # Training data (10,000 students)
├── requirements.txt         # Python dependencies
├── README.md                # This file
└── templates/
    └── index.html           # Full frontend UI
```

---

## ✨ Features

- **Predict Panel** — Enter student profile, select skills, get instant placement prediction
- **Animated Score Ring** — Visual score from 0–100% with live counter animation
- **Salary Estimation** — Predicted annual salary for likely placements
- **Rule Insights** — Positive/negative factors affecting your score
- **Recommendations** — Personalised improvement tips
- **Profile Comparison** — Your stats vs average placed student
- **Statistics Panel** — Dataset overview, top companies, placement rates by internships

---

## 🧠 ML Model

| Component | Details |
|---|---|
| Classifier | VotingClassifier (soft voting) |
| Models | Random Forest (3x) + Gradient Boosting (2x) + Logistic Regression (1x) |
| Salary Predictor | Gradient Boosting Regressor |
| Dataset | 10,000 student records |
| Features | Year, Backlogs, Projects, Internships, Gender, 14 Skills |

---

## 💡 Tips

- The model trains on startup (~20–30 seconds)
- Model accuracy is displayed in the header badge
- You can test multiple students without restarting
