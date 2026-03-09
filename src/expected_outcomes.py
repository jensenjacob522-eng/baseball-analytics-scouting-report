import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, mean_absolute_error
from sklearn.model_selection import train_test_split


def _prepare_batted_ball_data(df):
    needed_cols = [
        "launch_speed",
        "launch_angle",
        "hit_distance_sc",
        "events",
        "description"
    ]

    existing = [col for col in needed_cols if col in df.columns]
    bbe = df[existing].copy()

    bbe = bbe.dropna(subset=["launch_speed", "launch_angle"]).copy()

    if "hit_distance_sc" in bbe.columns:
        bbe["hit_distance_sc"] = bbe["hit_distance_sc"].fillna(
            bbe["hit_distance_sc"].median()
        )

    bbe["hard_hit"] = (bbe["launch_speed"] >= 95).astype(int)

    hit_events = ["single", "double", "triple", "home_run"]
    bbe["is_hit"] = bbe["events"].isin(hit_events).astype(int)

    tb_map = {
        "single": 1,
        "double": 2,
        "triple": 3,
        "home_run": 4
    }
    bbe["total_bases"] = bbe["events"].map(tb_map).fillna(0)

    woba_map = {
        "walk": 0.69,
        "hit_by_pitch": 0.72,
        "single": 0.88,
        "double": 1.247,
        "triple": 1.578,
        "home_run": 2.031
    }
    bbe["woba_value"] = bbe["events"].map(woba_map).fillna(0.0)

    return bbe


def run_expected_outcomes_model(df, output_prefix="expected_outcomes"):
    bbe = _prepare_batted_ball_data(df)

    if len(bbe) < 50:
        print("Not enough batted-ball rows for expected outcomes modeling.")
        return

    print(f"Batted-ball rows used for model: {len(bbe)}")

    features = ["launch_speed", "launch_angle", "hard_hit"]
    if "hit_distance_sc" in bbe.columns:
        features.append("hit_distance_sc")

    model_df = bbe[features + ["is_hit", "total_bases", "woba_value"]].copy()
    model_df = model_df.replace([np.inf, -np.inf], np.nan).dropna()

    print(f"Rows after final NaN cleanup: {len(model_df)}")

    X = model_df[features]
    y_hit = model_df["is_hit"]
    y_tb = model_df["total_bases"]
    y_woba = model_df["woba_value"]

    X_train, X_test, y_hit_train, y_hit_test, y_tb_train, y_tb_test, y_woba_train, y_woba_test = train_test_split(
        X, y_hit, y_tb, y_woba,
        test_size=0.25,
        random_state=42
    )

    hit_model = LogisticRegression(max_iter=2000)
    hit_model.fit(X_train, y_hit_train)
    xba_pred = hit_model.predict_proba(X_test)[:, 1]

    double_plus_train = (y_tb_train >= 2).astype(int)
    triple_plus_train = (y_tb_train >= 3).astype(int)
    hr_train = (y_tb_train >= 4).astype(int)

    x2b_model = LogisticRegression(max_iter=2000)
    x3b_model = LogisticRegression(max_iter=2000)
    xhr_model = LogisticRegression(max_iter=2000)

    x2b_model.fit(X_train, double_plus_train)
    x3b_model.fit(X_train, triple_plus_train)
    xhr_model.fit(X_train, hr_train)

    p1 = xba_pred
    p2 = x2b_model.predict_proba(X_test)[:, 1]
    p3 = x3b_model.predict_proba(X_test)[:, 1]
    p4 = xhr_model.predict_proba(X_test)[:, 1]

    p2 = np.minimum(p2, p1)
    p3 = np.minimum(p3, p2)
    p4 = np.minimum(p4, p3)

    xslg_pred = (p1 - p2) * 1 + (p2 - p3) * 2 + (p3 - p4) * 3 + p4 * 4

    xwoba_pred = (
        (p1 - p2) * 0.88
        + (p2 - p3) * 1.247
        + (p3 - p4) * 1.578
        + p4 * 2.031
    )

    results = X_test.copy()
    results["actual_hit"] = y_hit_test.values
    results["actual_total_bases"] = y_tb_test.values
    results["actual_woba_value"] = y_woba_test.values
    results["xBA"] = xba_pred
    results["xSLG"] = xslg_pred
    results["xwOBA_est"] = xwoba_pred

    results_file = f"outputs/{output_prefix}_predictions.csv"
    results.to_csv(results_file, index=False)
    print("Saved:", results_file)

    summary = pd.DataFrame({
        "metric": [
            "rows_used",
            "xBA_auc",
            "xSLG_mae",
            "xwOBA_mae",
            "avg_xBA",
            "avg_xSLG",
            "avg_xwOBA_est"
        ],
        "value": [
            len(model_df),
            roc_auc_score(y_hit_test, xba_pred),
            mean_absolute_error(y_tb_test, xslg_pred),
            mean_absolute_error(y_woba_test, xwoba_pred),
            float(np.mean(xba_pred)),
            float(np.mean(xslg_pred)),
            float(np.mean(xwoba_pred))
        ]
    })

    summary_file = f"outputs/{output_prefix}_summary.csv"
    summary.to_csv(summary_file, index=False)
    print("Saved:", summary_file)

    print("\nExpected outcomes summary:")
    print(summary)
