"""Part D: churn model, leakage check and outreach threshold.
Task 1 (split and baseline), Task 2 (leakage)."""
import json
import os
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42   # every random choice in this file uses 42

# The nine numeric candidate features (the two text columns line and contract come separately)
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
           "tickets_90d", "avg_resolution_hours", "high_priority_tickets",
           "usage_change_pct", "usage_3m_avg_gb"]
CANDIDATES = NUMERIC + ["line", "contract"]


# ------------------------------------------------------------ shared set-up
def load_data():
    """Read the feature table in its file order (do not sort or shuffle it).
    An empty ticket count means 'no ticket', so we fill those with 0 first."""
    df = pd.read_csv("outputs/subscriber_features.csv")
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)
    return df


def make_lr():
    """The standard recipe: fill gaps with the median, scale, then logistic regression.
    Steps are fitted on the training rows only (that happens when we call .fit)."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000, random_state=SEED))


def get_split(df):
    """One-hot encode BEFORE splitting, then split 80/20 with the same churn share in both."""
    X = pd.get_dummies(df[CANDIDATES], columns=["line", "contract"], drop_first=True).astype(float)
    y = df["churned"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    return X, y, X_train, X_test, y_train, y_test


def update_json(path, new_values):
    """Add keys to a JSON file, keeping the keys that are already there. """
    data = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    data.update(new_values)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# ----------------------------------------------------------------- Task 1
def split_and_baseline(y_train, y_test):
    """Count the rows and score the 'lazy model' that predicts 'does not churn' for everyone."""
    lazy_prediction = np.zeros(len(y_test), dtype=int)
    result = {
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_prediction)), 4),
        "lazy_recall": float(recall_score(y_test, lazy_prediction, zero_division=0)),
    }
    update_json("outputs/split_and_baseline.json", result)
    return result


# ----------------------------------------------------------------- Task 2
def leakage_scan(df):
    """Score each column ALONE as a churn predictor. A column that is almost perfect
    on its own is suspicious. We use max(a, 1 - a), so direction does not matter."""
    y = df["churned"]
    columns = []
    for name in NUMERIC:
        columns.append((name, df[name].fillna(df[name].median())))   # fill the gaps first
    columns.append(("retention_offer_declined", df["retention_offer_declined"]))
    # cancellation_reason is text, so use "is it filled in?" as a 0/1 column
    columns.append(("cancellation_reason", df["cancellation_reason"].notna().astype(int)))

    rows = []
    for name, values in columns:
        a = roc_auc_score(y, values)
        auc = max(a, 1 - a)
        rows.append((name, round(float(auc), 4), bool(auc >= 0.90)))
    out = pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"])
    out.to_csv("outputs/leakage_scan.csv", index=False)
    return out


def leakage_model_comparison(df, X, X_train, X_test, y_train, y_test):
    """Train the logistic regression twice: on the clean features, and on the clean
    features plus the two leak columns. Compare the test AUC and the coefficients."""
    X_leaks = X.copy()
    X_leaks["retention_offer_declined"] = df["retention_offer_declined"]
    X_leaks["cancellation_reason"] = df["cancellation_reason"].notna().astype(int)

    rows = []
    for variant, features in [("clean", X), ("with_leaks", X_leaks)]:
        model = make_lr()
        model.fit(features.loc[X_train.index], y_train)
        probability = model.predict_proba(features.loc[X_test.index])[:, 1]
        test_auc = roc_auc_score(y_test, probability)

        weights = np.abs(model[-1].coef_[0])               # size of each coefficient
        largest = weights.max()
        others = np.delete(weights, weights.argmax())      # every coefficient except the largest
        rows.append((variant, round(float(test_auc), 4), round(float(largest), 4),
                     round(float(np.median(others)), 4)))
    out = pd.DataFrame(rows, columns=["variant", "test_auc", "largest_abs_coefficient",
                                      "median_abs_other_coefficients"])
    out.to_csv("outputs/leakage_model_comparison.csv", index=False)
    return out

# ----------------------------------------------------------------- Task 3
def cv_splitter():
    """5 folds, shuffled, same churn share in each fold, seed 42."""
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def sixteen_models():
    """The 16 models of the brief, each wrapped in the same imputer + scaler pipeline."""
    models = {"lr": LogisticRegression(max_iter=1000, random_state=SEED)}
    for k in (3, 5, 7, 9, 11):
        models["knn_k%d" % k] = KNeighborsClassifier(n_neighbors=k)            # Euclidean
    models["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)      # p=1: Manhattan
    models["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    models["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    models["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4,
                                                     random_state=SEED)
    for n in (10, 20, 50, 100):
        models["rf_%d" % n] = RandomForestClassifier(n_estimators=n, random_state=SEED)
    for lr in (0.1, 0.5):
        models["gb_lr%s" % lr] = GradientBoostingClassifier(
            learning_rate=lr, max_depth=3, n_estimators=100, random_state=SEED)
    return models


def model_comparison(X_train, y_train):
    """Score every model with 5-fold cross-validation on the TRAINING rows only."""
    rows = []
    for name, model in sixteen_models().items():
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
        cv = cross_validate(pipe, X_train, y_train, cv=cv_splitter(),
                            scoring={"f1": "f1", "auc": "roc_auc", "accuracy": "accuracy"},
                            return_train_score=True)
        auc_mean = cv["test_auc"].mean()
        auc_std = cv["test_auc"].std(ddof=1)               # sample std (n - 1)
        rows.append((name,
                     cv["test_f1"].mean(), cv["test_f1"].std(ddof=1),
                     auc_mean, auc_std, auc_mean - 2 * auc_std, auc_mean + 2 * auc_std,
                     cv["test_accuracy"].mean(), cv["train_accuracy"].mean(),
                     cv["fit_time"].mean()))
        print("done:", name)
    columns = ["model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std",
               "cv_auc_low", "cv_auc_high", "cv_accuracy_mean", "train_accuracy_mean",
               "fit_seconds_mean"]
    out = pd.DataFrame(rows, columns=columns).round(4)
    out.to_csv("outputs/model_comparison.csv", index=False)
    return out


# ----------------------------------------------------------------- Task 4
def imbalance_comparison(X_train, X_test, y_train, y_test):
    """Logistic regression three ways, scored on the 478 test rows at the 0.5 cut-off."""
    # Fit the imputer and the scaler on the training rows only, then apply them to both parts
    imputer = SimpleImputer(strategy="median").fit(X_train)
    scaler = StandardScaler().fit(imputer.transform(X_train))
    train_scaled = scaler.transform(imputer.transform(X_train))
    test_scaled = scaler.transform(imputer.transform(X_test))

    # SMOTE: invent extra churners, on the scaled TRAINING rows only
    smote_x, smote_y = SMOTE(random_state=SEED).fit_resample(train_scaled, y_train)
    update_json("outputs/split_and_baseline.json", {
        "smote_train_rows": int(len(smote_y)),
        "smote_train_churners": int(smote_y.sum())})

    strategies = [
        ("none", LogisticRegression(max_iter=1000, random_state=SEED), train_scaled, y_train),
        ("class_weight_balanced",
         LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced"),
         train_scaled, y_train),
        ("smote", LogisticRegression(max_iter=1000, random_state=SEED), smote_x, smote_y),
    ]
    rows = []
    for name, model, features, target in strategies:
        model.fit(features, target)
        predicted = model.predict(test_scaled)                      # default 0.5 cut-off
        probability = model.predict_proba(test_scaled)[:, 1]
        rows.append((name, accuracy_score(y_test, predicted),
                     precision_score(y_test, predicted, zero_division=0),
                     recall_score(y_test, predicted), f1_score(y_test, predicted),
                     roc_auc_score(y_test, probability)))
    out = pd.DataFrame(rows, columns=["strategy", "accuracy", "precision", "recall",
                                      "f1", "roc_auc"]).round(4)
    out.to_csv("outputs/imbalance_comparison.csv", index=False)
    return out


# ----------------------------------------------------------------- Task 5
CONTACT_COST = 500       # rupees to contact one subscriber
RETAIN_RATE = 0.35       # share of contacted churners we manage to keep
CUSTOMER_VALUE = 4800    # rupees a kept subscriber is worth


def money_table(y_test, probability, contact_cost):
    """For thresholds 0.10, 0.15 ... 0.70: count tp / fp / fn and compute the net value."""
    rows = []
    for i in range(13):
        threshold = round(0.10 + 0.05 * i, 2)
        contacted = probability >= threshold               # who we would call
        tp = int(((contacted) & (y_test == 1)).sum())      # churners we called
        fp = int(((contacted) & (y_test == 0)).sum())      # stayers we called for nothing
        fn = int(((~contacted) & (y_test == 1)).sum())     # churners  we missed
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        net = tp * RETAIN_RATE * CUSTOMER_VALUE - (tp + fp) * contact_cost
        rows.append((threshold, tp, fp, fn, precision, recall, f1, net))
    return pd.DataFrame(rows, columns=["threshold", "tp", "fp", "fn", "precision",
                                       "recall", "f1", "net_value_inr"])


def choose_threshold(X_train, X_test, y_train, y_test):
    model = make_lr().fit(X_train, y_train)                # the plain logistic regression
    probability = model.predict_proba(X_test)[:, 1]
    table = money_table(y_test, probability, CONTACT_COST)
    table.round(4).to_csv("outputs/threshold_table.csv", index=False)

    best_money = table.loc[table["net_value_inr"].idxmax()]   # first (lowest) threshold on a tie
    best_f1 = table.loc[table["f1"].idxmax()]                 # first (lowest) threshold on a tie
    chosen = {"threshold": float(best_money["threshold"]),
              "net_value_inr": round(float(best_money["net_value_inr"]), 2),
              "f1_optimal_threshold": float(best_f1["threshold"]),
              "net_value_at_f1_optimal_inr": round(float(best_f1["net_value_inr"]), 2)}
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2)

    # Extra file for answer D-4: the same 13 thresholds with the contact cost doubled
    doubled = money_table(y_test, probability, 2 * CONTACT_COST)[["threshold", "net_value_inr"]]
    doubled.round(2).to_csv("outputs/threshold_table_cost_doubled.csv", index=False)
    return table, chosen, doubled


# ----------------------------------------------------------------- Task 6
def coefficients_and_scores(df, X, y, X_train, y_train, threshold):
    # What the model learned: coefficients of the logistic regression fitted on training rows
    model = make_lr().fit(X_train, y_train)
    coefficients = pd.DataFrame({"feature": X.columns, "coefficient": model[-1].coef_[0]})
    coefficients.round(4).to_csv("outputs/lr_coefficients.csv", index=False)

    # Out-of-fold scores: each subscriber is scored by a model that never saw them
    probability = cross_val_predict(make_lr(), X, y, cv=cv_splitter(),
                                    method="predict_proba")[:, 1].round(4)
    band = np.where(probability >= threshold, "High",
                    np.where(probability >= threshold / 2, "Medium", "Low"))
    scores = pd.DataFrame({"subscriber_id": df["subscriber_id"],
                           "churn_probability": probability, "risk_band": band})
    scores.to_csv("outputs/churn_scores.csv", index=False)

    summary = {"oof_roc_auc": round(float(roc_auc_score(y, probability)), 4),
               "threshold": threshold,
               "rows_per_band": {b: int((band == b).sum()) for b in ("High", "Medium", "Low")},
               "churn_rate_per_band": {b: round(float(y[band == b].mean()), 4)
                                       for b in ("High", "Medium", "Low")}}
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return coefficients, summary


# ------------------------------------------------------------------- main
def main():
    os.makedirs("outputs", exist_ok=True)
    df = load_data()
    X, y, X_train, X_test, y_train, y_test = get_split(df)

    # Stage 1
    print(split_and_baseline(y_train, y_test))
    print(leakage_scan(df).to_string(index=False))
    print(leakage_model_comparison(df, X, X_train, X_test, y_train, y_test).to_string(index=False))

    # Stage 2
    print(model_comparison(X_train, y_train).to_string(index=False))
    print(imbalance_comparison(X_train, X_test, y_train, y_test).to_string(index=False))
    table, chosen, doubled = choose_threshold(X_train, X_test, y_train, y_test)
    print(table.round(3).to_string(index=False))
    print(chosen)
    print(doubled.to_string(index=False))
    coefficients, summary = coefficients_and_scores(df, X, y, X_train, y_train, chosen["threshold"])
    print(coefficients.round(3).to_string(index=False))
    print(summary)


if __name__ == "__main__":
    main()