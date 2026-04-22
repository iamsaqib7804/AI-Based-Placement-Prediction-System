from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, GradientBoostingRegressor, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

app = Flask(__name__)

CSV_PATH = "placements_dataset.csv"

SKILLS = [
    'ML/AI', 'Data Science', 'Python', 'Java', 'C++',
    'Cloud (AWS/Azure/GCP)', 'DevOps', 'Blockchain',
    'Cybersecurity', 'Web Dev (Full Stack)',
    'Digital Marketing', 'Networking', 'Embedded Systems', 'UI/UX Design'
]

# ── Global model state ─────────────────────────────────────────────────────────
df_global = None
model_global = None
salary_model_global = None
mlb_global = None
feature_cols_global = None
accuracy_global = None


def load_data():
    df = pd.read_csv(CSV_PATH)
    df['is_placed'] = (df['Companies Placed'].notna() & (df['Companies Placed'] != '')).astype(int)
    df['Skills_list'] = df['Skills'].fillna('').apply(lambda x: [s.strip() for s in x.split(',') if s.strip()])
    for col in ['Backlogs', 'Projects Completed', 'Internships', 'Year', 'Salary']:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    return df


def build_features(df):
    mlb = MultiLabelBinarizer()
    skills_encoded = mlb.fit_transform(df['Skills_list'])
    skills_df = pd.DataFrame(skills_encoded, columns=[f"skill_{s}" for s in mlb.classes_])

    df['gender_num']     = (df['Gender'].str.strip().str.lower() == 'male').astype(int)
    df['skill_count']    = df['Skills_list'].apply(len)
    df['has_internship'] = (df['Internships'] > 0).astype(int)
    df['clean_record']   = (df['Backlogs'] == 0).astype(int)
    df['good_portfolio'] = (df['Projects Completed'] >= 5).astype(int)
    df['internship_sq']  = df['Internships'] ** 2
    df['high_backlogs']  = (df['Backlogs'] >= 3).astype(int)

    base = ['Year', 'Backlogs', 'Projects Completed', 'Internships',
            'gender_num', 'skill_count', 'has_internship',
            'clean_record', 'good_portfolio', 'internship_sq', 'high_backlogs']

    X = pd.concat([df[base].reset_index(drop=True), skills_df.reset_index(drop=True)], axis=1)
    y = df['is_placed'].reset_index(drop=True)
    return X, y, mlb, base


def train_models(X, y, df):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    rf = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=2,
                                class_weight='balanced', random_state=42, n_jobs=-1)
    gb = GradientBoostingClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42)
    lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)

    model = VotingClassifier(estimators=[('rf', rf), ('gb', gb), ('lr', lr)],
                             voting='soft', weights=[3, 2, 1])
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))

    placed_mask = df['Salary'].reset_index(drop=True) > 0
    salary_model = GradientBoostingRegressor(n_estimators=150, max_depth=5, random_state=42)
    salary_model.fit(X[placed_mask], df['Salary'].reset_index(drop=True)[placed_mask])

    return model, salary_model, accuracy


def apply_rules(user):
    bonus = 0
    messages = []

    if user['backlogs'] == 0:
        bonus += 10
        messages.append({"text": "No backlogs: clean academic record", "delta": "+10%", "positive": True})
    if user['backlogs'] >= 3:
        bonus -= 18
        messages.append({"text": "3+ backlogs: many companies auto-filter these", "delta": "-18%", "positive": False})

    if user['internships'] >= 3:
        bonus += 15
        messages.append({"text": "3+ internships: excellent industry exposure", "delta": "+15%", "positive": True})
    elif user['internships'] == 2:
        bonus += 8
        messages.append({"text": "2 internships: good industry exposure", "delta": "+8%", "positive": True})

    if user['internships'] == 0 and user['projects'] < 3:
        bonus -= 12
        messages.append({"text": "No internship and few projects: very low practical exposure", "delta": "-12%", "positive": False})

    hot_skills = {'ML/AI', 'Data Science', 'Cloud (AWS/Azure/GCP)', 'DevOps', 'Cybersecurity'}
    matched = hot_skills & set(user['skills'])
    if matched:
        bonus += 8
        messages.append({"text": f"High-demand skills: {', '.join(matched)}", "delta": "+8%", "positive": True})

    if len(user['skills']) >= 4:
        bonus += 5
        messages.append({"text": f"{len(user['skills'])} skills: versatile profile", "delta": "+5%", "positive": True})

    if user['projects'] >= 8:
        bonus += 7
        messages.append({"text": f"{user['projects']} projects: strong portfolio", "delta": "+7%", "positive": True})

    return bonus, messages


def encode_user(user, mlb, feature_cols):
    skills_enc = mlb.transform([user['skills']])[0]
    skill_dict = {f"skill_{s}": v for s, v in zip(mlb.classes_, skills_enc)}

    row = {
        'Year': user['year'],
        'Backlogs': user['backlogs'],
        'Projects Completed': user['projects'],
        'Internships': user['internships'],
        'gender_num': 1 if user['gender'].lower() == 'male' else 0,
        'skill_count': len(user['skills']),
        'has_internship': int(user['internships'] > 0),
        'clean_record': int(user['backlogs'] == 0),
        'good_portfolio': int(user['projects'] >= 5),
        'internship_sq': user['internships'] ** 2,
        'high_backlogs': int(user['backlogs'] >= 3),
    }
    row.update(skill_dict)
    return pd.DataFrame([row]).reindex(columns=feature_cols, fill_value=0)


# ── Initialise ────────────────────────────────────────────────────────────────
def init():
    global df_global, model_global, salary_model_global, mlb_global, feature_cols_global, accuracy_global
    print("Loading data…")
    df_global = load_data()
    print("Building features…")
    X, y, mlb_global, base_cols = build_features(df_global)
    feature_cols_global = base_cols + [f"skill_{s}" for s in mlb_global.classes_]
    print("Training models…")
    model_global, salary_model_global, accuracy_global = train_models(X, y, df_global)
    print(f"Ready — accuracy: {accuracy_global * 100:.2f}%")


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html', skills=SKILLS, accuracy=round(accuracy_global * 100, 2))


@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    user = {
        'name':        data.get('name', 'Student'),
        'gender':      data.get('gender', 'Male'),
        'year':        int(data.get('year', 2024)),
        'backlogs':    int(data.get('backlogs', 0)),
        'internships': int(data.get('internships', 0)),
        'projects':    int(data.get('projects', 0)),
        'skills':      data.get('skills', []),
    }

    vec = encode_user(user, mlb_global, feature_cols_global)
    ml_prob = model_global.predict_proba(vec)[0][1] * 100
    bonus, rule_messages = apply_rules(user)
    final_score = max(5.0, min(97.0, ml_prob + bonus))
    estimated_salary = max(0, int(salary_model_global.predict(vec)[0])) if final_score >= 45 else 0

    if final_score >= 75:
        verdict = "VERY HIGH CHANCE"
        verdict_sub = "Apply to top companies confidently."
        verdict_level = "high"
    elif final_score >= 55:
        verdict = "GOOD CHANCE"
        verdict_sub = "Minor improvements will help."
        verdict_level = "good"
    elif final_score >= 35:
        verdict = "MODERATE CHANCE"
        verdict_sub = "Work on upskilling before applying."
        verdict_level = "moderate"
    else:
        verdict = "LOW CHANCE"
        verdict_sub = "Focus on improvement before applying."
        verdict_level = "low"

    placed_df = df_global[df_global['is_placed'] == 1]
    avg_internships = placed_df['Internships'].mean()
    avg_projects = placed_df['Projects Completed'].mean()

    recommendations = []
    if user['backlogs'] > 0:
        recommendations.append("Clear your backlogs. Top companies require 0 backlogs.")
    if user['internships'] == 0:
        recommendations.append("Complete at least 1 internship before applying.")
    if user['projects'] < 3:
        recommendations.append("Build at least 3 projects to show practical skills.")
    if len(user['skills']) < 2:
        recommendations.append("Learn Python or Java as a foundation skill.")
    if 'ML/AI' not in user['skills'] and 'Data Science' not in user['skills']:
        recommendations.append("Consider learning ML/AI or Data Science — very high demand.")
    if user['backlogs'] == 0 and user['internships'] >= 2 and len(user['skills']) >= 3:
        recommendations.append("Strong profile! Keep building experience and apply confidently.")

    return jsonify({
        'ml_prob': round(ml_prob, 1),
        'bonus': bonus,
        'final_score': round(final_score, 1),
        'estimated_salary': estimated_salary,
        'verdict': verdict,
        'verdict_sub': verdict_sub,
        'verdict_level': verdict_level,
        'rule_messages': rule_messages,
        'recommendations': recommendations,
        'avg_internships': round(avg_internships, 1),
        'avg_projects': round(avg_projects, 1),
    })


@app.route('/stats')
def stats():
    df = df_global
    placed = int(df['is_placed'].sum())
    total = len(df)
    salaries = df[df['Salary'] > 0]['Salary']
    top_companies = df['Companies Placed'].dropna()
    top_companies = top_companies[top_companies != ''].value_counts().head(6).to_dict()

    placement_by_internship = {}
    for n in sorted(df['Internships'].unique()):
        group = df[df['Internships'] == n]
        pct = round(group['is_placed'].mean() * 100, 1)
        placement_by_internship[int(n)] = pct

    return jsonify({
        'total': total,
        'placed': placed,
        'placed_pct': round(placed / total * 100, 1),
        'avg_salary': int(salaries.mean()),
        'median_salary': int(salaries.median()),
        'top_companies': top_companies,
        'placement_by_internship': placement_by_internship,
    })


if __name__ == '__main__':
    init()
    app.run(debug=True, port=5000)
