"""Data generation, training and prediction (synthetic data, educational only)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

FEATURES = ["age", "bmi", "heart_rate", "sleep", "salt", "activity", "stress", "sbp", "dbp"]
TARGETS = ["next_sbp", "next_dbp"]

def make_data(n=4000, seed=42):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({
        "age": r.integers(18, 81, n), "bmi": r.uniform(18, 40, n),
        "heart_rate": r.uniform(55, 110, n), "sleep": r.uniform(3, 10, n),
        "salt": r.uniform(2, 15, n), "activity": r.uniform(0, 120, n),
        "stress": r.integers(1, 11, n)})
    d["sbp"] = 90 + .4*d.age + .8*(d.bmi-22) + r.normal(0, 9, n)
    d["dbp"] = 40 + .55*d.sbp + r.normal(0, 5, n)
    change = (.7*(d.salt-7) + .8*(d.stress-5) - 1.3*(d.sleep-7)
              - .05*(d.activity-40) + .08*(d.heart_rate-75))
    d["next_sbp"] = d.sbp + change + r.normal(0, 4, n)
    d["next_dbp"] = d.dbp + .6*change + r.normal(0, 3, n)
    return d

def load_csv(path):
    d = pd.read_csv(path).dropna(subset=FEATURES + TARGETS)
    if len(d) < 50: raise ValueError("يلزم 50 سجلاً على الأقل")
    return d

def train(d=None):
    d = make_data() if d is None else d
    xtr, xte, ytr, yte = train_test_split(d[FEATURES], d[TARGETS], test_size=.2, random_state=1)
    models = {"Linear Regression": LinearRegression(),
              "Random Forest": RandomForestRegressor(n_estimators=150, min_samples_leaf=3, random_state=1),
              "Gradient Boosting": MultiOutputRegressor(GradientBoostingRegressor(random_state=1))}
    scores = {}
    for name, m in models.items():
        p = m.fit(xtr, ytr).predict(xte)
        scores[name] = (mean_absolute_error(yte, p), r2_score(yte, p))
    best = min(scores, key=lambda k: scores[k][0])
    return models[best], best, scores

def predict(model, values):
    x = pd.DataFrame([values], columns=FEATURES)
    return model.predict(x)[0]

def category(s, d):
    if s > 180 or d > 120: return "مرتفع جداً: أعد القياس واطلب رعاية طبية", "#ff4d4d"
    if s >= 140 or d >= 90: return "ارتفاع - المرحلة الثانية", "#ff7b54"
    if s >= 130 or d >= 80: return "ارتفاع - المرحلة الأولى", "#ffa94d"
    if s < 90 or d < 60: return "ضغط منخفض", "#74c0fc"
    if s >= 120: return "مرتفع قليلاً", "#ffd43b"
    return "طبيعي", "#69db7c"

if __name__ == "__main__":
    _, best, scores = train()
    print(best, scores)
