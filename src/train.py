from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data import OUT, read_orders, report


def matrix(d):
    z = pd.get_dummies(d, columns=["distance_band", "segment"], dtype=int)
    return z.drop(
        columns=[
            "order_id",
            "customer_id",
            "refund_requested",
            "order_date",
            "city",
            "membership_level",
        ],
        errors="ignore",
    ).astype(float)


def split():
    d = read_orders(OUT / "orders_model.csv")
    return train_test_split(
        matrix(d),
        d.refund_requested,
        test_size=0.2,
        stratify=d.refund_requested,
        random_state=42,
    )


def metrics(y, p, t=0.5):
    pred = p >= t
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    pr, rec, f, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0
    )
    return dict(TN=tn, FP=fp, FN=fn, TP=tp, precision=pr, recall=rec, F1=f)


def logistic(l1=0):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            solver="liblinear", l1_ratio=l1, C=1, random_state=42, max_iter=2000
        ),
    )


def train():
    x, z, y, w = split()
    counts = pd.DataFrame({"train": y.value_counts(), "test": w.value_counts()})
    body = f"""
## Stratified split
{counts.to_markdown()}

Always declining to flag gives {(w == 0).mean():.3%} accuracy. The negative class dominates the sample. This rule misses every refund despite its high accuracy.
"""
    models = {"Logistic": logistic()}
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    models.update(
        Forest=RandomForestClassifier(
            n_estimators=100, random_state=42, oob_score=True
        ),
        XGB=XGBClassifier(n_estimators=100, random_state=42, n_jobs=1),
    )
    scores = {}
    for name, m in models.items():
        scores[name] = cross_val_score(m, x, y, cv=cv, scoring="roc_auc")
        m.fit(x, y)
    baseline = max(scores, key=lambda n: scores[n].mean())
    searches = {
        "GridRF": GridSearchCV(
            models["Forest"],
            dict(max_depth=[4, 8, 14], min_samples_leaf=[1, 5, 15]),
            cv=cv,
            scoring="roc_auc",
            n_jobs=2,
        ),
        "RandomXGB": RandomizedSearchCV(
            models["XGB"],
            dict(
                max_depth=[2, 3, 5],
                learning_rate=[0.03, 0.08, 0.15],
                subsample=[0.7, 1.0],
                n_estimators=[60, 120],
            ),
            n_iter=10,
            random_state=42,
            cv=cv,
            scoring="roc_auc",
            n_jobs=2,
        ),
    }
    body += "\n## Search\nROC AUC measures how often a positive outranks a negative without rewarding a constant majority prediction. Both searches use the same five stratified training folds.\n"
    for name, s in searches.items():
        s.fit(x, y)
        models[name] = s.best_estimator_
        scores[name] = np.array(
            [s.cv_results_[f"split{i}_test_score"][s.best_index_] for i in range(5)]
        )
        body += f"\n- {name} evaluated {len(s.cv_results_['params'])} combinations. Best parameters `{s.best_params_}`, CV AUC {s.best_score_:.6f}.\n"
    champ = max(scores, key=lambda n: scores[n].mean())
    rows = {}
    for name, m in models.items():
        p = m.predict_proba(z)[:, 1]
        tr = roc_auc_score(y, m.predict_proba(x)[:, 1])
        gap = tr - scores[name].mean()
        rows[name] = dict(
            **metrics(w, p),
            AUC=roc_auc_score(w, p),
            train_AUC=tr,
            CV=scores[name].mean(),
            SD=scores[name].std(),
            gap=gap,
            overfit="likely" if gap > 0.05 else "limited",
        )
    body += f"""
## Test metrics at 0.50 and training diagnostics
{pd.DataFrame(rows).T.to_markdown(floatfmt=".6f")}

Each row includes the full confusion matrix in actual-negative then actual-positive order (TN, FP / FN, TP). Gap is training minus mean CV AUC. Above 0.05 is a descriptive warning, not a statistical test. Best untuned model = {baseline}. Champion = {champ}, selected across all five candidates by mean CV AUC alone.

## Cost of decisions
"""
    p = models[champ].predict_proba(z)[:, 1]
    costs = {}
    for t in [0.2, 0.3, 0.4, 0.5]:
        a = metrics(w, p, t)
        costs[t] = dict(**a, INR=15 * a["FP"] + 120 * a["FN"])
    best = min(costs, key=lambda t: costs[t]["INR"])
    body += (
        pd.DataFrame(costs).T.to_markdown(floatfmt=".5f")
        + f"""

At INR 15 per false alarm and INR 120 per miss, choose {best}. Choosing on this holdout makes the minimum cost optimistic and requires independent validation.
"""
    )
    l1 = logistic(1).fit(x, y)[-1].coef_[0]
    l2 = models["Logistic"][-1].coef_[0]
    forest = models["Forest"]
    top = pd.Series(forest.feature_importances_, index=x.columns).nlargest(10)
    pi = permutation_importance(
        forest, z, w, n_repeats=10, random_state=42, scoring="roc_auc"
    )
    imp = pd.DataFrame(
        {
            "impurity": top,
            "AUC drop": pd.Series(pi.importances_mean, index=x.columns)[top.index],
            "SD": pd.Series(pi.importances_std, index=x.columns)[top.index],
        }
    )
    weak = imp.index[imp["AUC drop"] <= imp.SD].tolist()
    body += f"""
## Regularization and interpretation
With standardized inputs, liblinear and C=1, L1 has {sum(l1 == 0)} exact zeros versus {sum(l2 == 0)} for L2. L1 removes {", ".join(x.columns[l1 == 0])}.

Untuned forest OOB accuracy = {forest.oob_score_:.6f}. Test permutation scores measure ROC AUC loss over ten shuffles for reporting only.

{imp.to_markdown(floatfmt=".6f")}

Delay and its ratio measure broken delivery promises, so a strong contribution is plausible. Restaurant scores may reflect service quality, while raw delivery time can duplicate information in delay.

No clear independent signal (mean drop at most one shuffle SD) for {", ".join(weak) or "none"}. Shared predictors can mask real effects. In the generator, raw time, distance and basket prices have no direct effect conditional on the actual risk drivers.
"""
    groups = {}
    for group in ["Metro", "Tier-2"]:
        mask = z["city_tier_" + group].eq(1)
        a = metrics(w[mask], p[mask], best)
        groups[group] = dict(
            n=mask.sum(),
            positives=w[mask].sum(),
            flag_rate=(p[mask] >= best).mean(),
            recall=a["recall"],
            precision=a["precision"],
            FPR=a["FP"] / (a["TN"] + a["FP"]),
        )
    fair = pd.DataFrame(groups).T
    gap = (fair.iloc[0] - fair.iloc[1]).abs().iloc[2:]
    fair.loc["Absolute gap"] = gap
    body += (
        f"""
## City tier fairness at {best}
{fair.fillna("—").to_markdown(floatfmt=".5f")}

Indicative only given the small positive counts. Equalized odds involves recall and false positive rate. Precision is also shown. Using a provisional five percentage point tolerance, """
        + ", ".join(
            f"{k} is {'acceptable' if v <= 0.05 else 'concerning'}"
            for k, v in gap.items()
        )
        + ". Collect additional Tier-2 outcomes and try training-fold reweighting by tier and class, then reassess gaps on a fresh sample.\n"
    )
    path = Path("docs/modelling_report.md")
    report(
        path,
        path.read_text(encoding="utf8").split("## Stratified split")[0].rstrip()
        + "\n"
        + body,
    )
    registry = []
    for version, name in [("v1", baseline), ("v2", champ)]:
        file = f"model_{version}.pkl"
        joblib.dump(models[name], "models/" + file, compress=3)
        params = models[name].get_params()
        keys = [
            "n_estimators",
            "max_depth",
            "min_samples_leaf",
            "learning_rate",
            "subsample",
            "random_state",
            "oob_score",
        ]
        desc = (
            "StandardScaler, liblinear L2 C=1 seed 42"
            if name == "Logistic"
            else ", ".join(f"{k}={params[k]}" for k in keys if k in params)
        )
        registry.append(
            [
                file,
                "data/processed/orders_model.csv",
                name,
                desc,
                rows[name]["AUC"],
                rows[name]["F1"],
                date.today(),
            ]
        )
    report(
        "models/model_registry.md",
        "# Model registry\n\n"
        + pd.DataFrame(
            registry,
            columns=["File", "Data", "Model", "Parameters", "AUC", "F1 at 0.5", "Date"],
        ).to_markdown(index=False, floatfmt=".6f")
        + "\n\nVersions can coincide when tuning fails to beat the best baseline. Decision threshold is applied at serving time.",
    )


if __name__ == "__main__":
    train()
