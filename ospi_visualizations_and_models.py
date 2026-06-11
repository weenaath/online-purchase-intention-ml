"""
Visual demonstrations and model code for:
A Machine Learning-Based Analysis of Behavioral and Web Interaction Factors Influencing Online Purchase Intention

How to use:
1. Install required packages:
   pip install pandas numpy matplotlib scikit-learn imbalanced-learn shap xgboost ucimlrepo
2. Put online_shoppers_intention.csv in the same folder OR allow ucimlrepo to fetch the dataset.
3. Run:
   python ospi_visualizations_and_models.py
4. Output figures will be saved in the 'figures' folder.
"""

from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.inspection import permutation_importance

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    IMBLEARN_AVAILABLE = True
except Exception:
    IMBLEARN_AVAILABLE = False

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False

FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)


def load_dataset() -> pd.DataFrame:
    """Load the OSPI dataset from a local CSV or from ucimlrepo."""
    local_candidates = [
        "online_shoppers_intention.csv",
        "online_shoppers_purchasing_intention.csv",
        "online_shoppers_intention.csv.csv",
    ]
    for path in local_candidates:
        if Path(path).exists():
            print(f"Loaded local dataset: {path}")
            return pd.read_csv(path)

    try:
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=468)
        X = dataset.data.features
        y = dataset.data.targets
        df = pd.concat([X, y], axis=1)
        print("Loaded dataset using ucimlrepo.")
        return df
    except Exception as e:
        raise FileNotFoundError(
            "Could not find local CSV and ucimlrepo loading failed. "
            "Download 'online_shoppers_intention.csv' from the UCI repository and place it beside this script."
        ) from e


def normalize_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure Revenue is binary 0/1."""
    df = df.copy()
    if df["Revenue"].dtype == bool:
        df["Revenue"] = df["Revenue"].astype(int)
    elif df["Revenue"].dtype == object:
        df["Revenue"] = df["Revenue"].map({"TRUE": 1, "True": 1, "true": 1, "FALSE": 0, "False": 0, "false": 0}).fillna(df["Revenue"])
        df["Revenue"] = df["Revenue"].astype(int)
    return df


def save_current_fig(name: str):
    path = FIG_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def fig_class_distribution(df: pd.DataFrame):
    counts = df["Revenue"].value_counts().sort_index()
    labels = ["No Purchase", "Purchase"]
    plt.figure(figsize=(7, 5))
    plt.bar(labels, counts.values)
    plt.title("Class Distribution of Purchase Outcome")
    plt.xlabel("Revenue Outcome")
    plt.ylabel("Number of Sessions")
    for i, value in enumerate(counts.values):
        pct = value / counts.sum() * 100
        plt.text(i, value, f"{value}\n({pct:.2f}%)", ha="center", va="bottom")
    save_current_fig("figure_01_class_distribution.png")


def fig_purchase_rate_by_month(df: pd.DataFrame):
    if "Month" not in df.columns:
        return
    month_order = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    rates = df.groupby("Month")["Revenue"].mean()
    rates = rates.reindex([m for m in month_order if m in rates.index])
    plt.figure(figsize=(9, 5))
    plt.bar(rates.index.astype(str), rates.values * 100)
    plt.title("Purchase Rate by Month")
    plt.xlabel("Month")
    plt.ylabel("Purchase Rate (%)")
    save_current_fig("figure_02_purchase_rate_by_month.png")


def fig_purchase_rate_by_visitor_type(df: pd.DataFrame):
    if "VisitorType" not in df.columns:
        return
    rates = df.groupby("VisitorType")["Revenue"].mean().sort_values(ascending=False)
    plt.figure(figsize=(8, 5))
    plt.bar(rates.index.astype(str), rates.values * 100)
    plt.title("Purchase Rate by Visitor Type")
    plt.xlabel("Visitor Type")
    plt.ylabel("Purchase Rate (%)")
    plt.xticks(rotation=20, ha="right")
    save_current_fig("figure_03_purchase_rate_by_visitor_type.png")


def fig_pagevalue_boxplot(df: pd.DataFrame):
    if "PageValues" not in df.columns:
        return
    no_purchase = df.loc[df["Revenue"] == 0, "PageValues"].dropna()
    purchase = df.loc[df["Revenue"] == 1, "PageValues"].dropna()
    plt.figure(figsize=(7, 5))
    plt.boxplot([no_purchase, purchase], labels=["No Purchase", "Purchase"], showfliers=False)
    plt.title("Page Value Distribution by Purchase Outcome")
    plt.xlabel("Revenue Outcome")
    plt.ylabel("PageValues")
    save_current_fig("figure_04_pagevalue_boxplot.png")


def fig_engagement_boxplots(df: pd.DataFrame):
    features = ["ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates"]
    available = [f for f in features if f in df.columns]
    for feature in available:
        no_purchase = df.loc[df["Revenue"] == 0, feature].dropna()
        purchase = df.loc[df["Revenue"] == 1, feature].dropna()
        plt.figure(figsize=(7, 5))
        plt.boxplot([no_purchase, purchase], labels=["No Purchase", "Purchase"], showfliers=False)
        plt.title(f"{feature} by Purchase Outcome")
        plt.xlabel("Revenue Outcome")
        plt.ylabel(feature)
        save_current_fig(f"figure_05_{feature.lower()}_boxplot.png")


def fig_correlation_heatmap(df: pd.DataFrame):
    numeric_df = df.select_dtypes(include=[np.number]).copy()
    corr = numeric_df.corr(numeric_only=True)
    if corr.empty:
        return
    plt.figure(figsize=(12, 10))
    im = plt.imshow(corr.values, aspect="auto")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
    plt.yticks(range(len(corr.columns)), corr.columns)
    plt.title("Correlation Heatmap of Numerical Variables")
    save_current_fig("figure_06_correlation_heatmap.png")


def prepare_data(df: pd.DataFrame):
    y = df["Revenue"].astype(int)
    X = df.drop(columns=["Revenue"])
    categorical = X.select_dtypes(include=["object", "bool", "category"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    return X, y, preprocessor, numeric, categorical


def build_models(preprocessor):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
        )

    pipelines = {}
    for name, model in models.items():
        if IMBLEARN_AVAILABLE:
            pipelines[name] = ImbPipeline([
                ("preprocess", preprocessor),
                ("smote", SMOTE(random_state=42)),
                ("model", model),
            ])
        else:
            pipelines[name] = Pipeline([
                ("preprocess", preprocessor),
                ("model", model),
            ])
    return pipelines


def evaluate_models(df: pd.DataFrame):
    X, y, preprocessor, numeric, categorical = prepare_data(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    pipelines = build_models(preprocessor)
    results = []
    fitted = {}

    for name, pipe in pipelines.items():
        print(f"Training {name}...")
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        if hasattr(pipe, "predict_proba"):
            y_prob = pipe.predict_proba(X_test)[:, 1]
        else:
            y_prob = y_pred

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1": f1_score(y_test, y_pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y_test, y_prob),
            "PR_AUC": average_precision_score(y_test, y_prob),
        })
        fitted[name] = (pipe, y_pred, y_prob)

    results_df = pd.DataFrame(results).sort_values("PR_AUC", ascending=False)
    results_df.to_csv(FIG_DIR / "model_performance_results.csv", index=False)
    print(results_df)

    return X_train, X_test, y_train, y_test, results_df, fitted


def fig_model_performance(results_df: pd.DataFrame):
    metrics = ["F1", "ROC_AUC", "PR_AUC"]
    x = np.arange(len(results_df["Model"]))
    width = 0.25
    plt.figure(figsize=(11, 6))
    for idx, metric in enumerate(metrics):
        plt.bar(x + idx * width, results_df[metric], width, label=metric)
    plt.xticks(x + width, results_df["Model"], rotation=25, ha="right")
    plt.ylim(0, 1)
    plt.title("Model Performance Comparison")
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.legend()
    save_current_fig("figure_07_model_performance.png")


def fig_best_model_curves(X_test, y_test, results_df, fitted):
    best_name = results_df.iloc[0]["Model"]
    best_pipe, y_pred, y_prob = fitted[best_name]

    plt.figure(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title(f"Confusion Matrix - {best_name}")
    save_current_fig("figure_08_confusion_matrix_best_model.png")

    plt.figure(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, y_prob)
    plt.title(f"ROC Curve - {best_name}")
    save_current_fig("figure_09_roc_curve_best_model.png")

    plt.figure(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_test, y_prob)
    plt.title(f"Precision-Recall Curve - {best_name}")
    save_current_fig("figure_10_precision_recall_curve_best_model.png")

    return best_name, best_pipe


def fig_permutation_importance(best_pipe, X_test, y_test):
    print("Calculating permutation importance...")
    result = permutation_importance(
        best_pipe, X_test, y_test, n_repeats=10, random_state=42, scoring="average_precision"
    )
    importances = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance": result.importances_mean,
        "Std": result.importances_std,
    }).sort_values("Importance", ascending=False).head(15)
    importances.to_csv(FIG_DIR / "permutation_importance_top15.csv", index=False)

    plt.figure(figsize=(9, 6))
    plt.barh(importances["Feature"][::-1], importances["Importance"][::-1])
    plt.title("Top 15 Features by Permutation Importance")
    plt.xlabel("Mean Importance (Average Precision Scoring)")
    plt.ylabel("Feature")
    save_current_fig("figure_11_permutation_importance.png")


def try_shap(best_pipe, X_test):
    if not SHAP_AVAILABLE:
        print("SHAP is not installed. Skipping SHAP plot.")
        return
    try:
        # Transform features with preprocessing stage.
        preprocess = best_pipe.named_steps["preprocess"]
        model = best_pipe.named_steps["model"]
        X_trans = preprocess.transform(X_test)
        feature_names = preprocess.get_feature_names_out()
        # Use a sample for speed.
        sample_size = min(500, X_trans.shape[0])
        X_sample = X_trans[:sample_size]
        explainer = shap.Explainer(model, X_sample)
        shap_values = explainer(X_sample)
        plt.figure()
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False, max_display=15)
        save_current_fig("figure_12_shap_summary.png")
    except Exception as e:
        print(f"SHAP plot skipped due to: {e}")


def main():
    df = load_dataset()
    df = normalize_revenue(df)

    # Basic dataset QA report
    print("Shape:", df.shape)
    print("Missing values:", int(df.isna().sum().sum()))
    print("Duplicate rows:", int(df.duplicated().sum()))
    print(df["Revenue"].value_counts())

    # Descriptive and visual analysis
    fig_class_distribution(df)
    fig_purchase_rate_by_month(df)
    fig_purchase_rate_by_visitor_type(df)
    fig_pagevalue_boxplot(df)
    fig_engagement_boxplots(df)
    fig_correlation_heatmap(df)

    # Model training and model visualizations
    X_train, X_test, y_train, y_test, results_df, fitted = evaluate_models(df)
    fig_model_performance(results_df)
    best_name, best_pipe = fig_best_model_curves(X_test, y_test, results_df, fitted)
    fig_permutation_importance(best_pipe, X_test, y_test)
    try_shap(best_pipe, X_test)

    print("\nDone. All outputs are saved in the figures folder.")


if __name__ == "__main__":
    main()
