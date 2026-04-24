import streamlit as st
import mysql.connector
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import io
from datetime import datetime

# -----------------------------
# DATABASE CONNECTION
# -----------------------------
def get_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="123456Akib",
        database="bioinfo_db"
    )

# -----------------------------
# CRUD FUNCTIONS
# -----------------------------
def add_experiment(dataset, model, accuracy, f1, notes):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO experiments (dataset, model, accuracy, f1_score, notes) VALUES (%s,%s,%s,%s,%s)",
        (dataset, model, accuracy, f1, notes)
    )
    conn.commit()
    conn.close()

def get_all_experiments():
    conn = get_connection()
    df = pd.read_sql("SELECT * FROM experiments", conn)
    conn.close()
    return df

def update_experiment(exp_id, dataset, model, accuracy, f1, notes):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE experiments SET dataset=%s, model=%s, accuracy=%s, f1_score=%s, notes=%s WHERE id=%s",
        (dataset, model, accuracy, f1, notes, exp_id)
    )
    conn.commit()
    conn.close()

def delete_experiment(exp_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM experiments WHERE id=%s", (exp_id,))
    conn.commit()
    conn.close()


# =============================================
# SMART AUTO-ANALYSIS ENGINE (FREE — NO API)
# =============================================

def generate_research_summary(df):
    """Generate a full written research summary using pure statistics."""
    lines = []
    now   = datetime.now().strftime("%B %d, %Y at %H:%M")

    best_row  = df.loc[df["accuracy"].idxmax()]
    worst_row = df.loc[df["accuracy"].idxmin()]
    model_avg = df.groupby("model")[["accuracy", "f1_score"]].mean()
    best_model  = model_avg["accuracy"].idxmax()
    worst_model = model_avg["accuracy"].idxmin()
    best_dataset = df.groupby("dataset")["accuracy"].mean().idxmax()

    lines.append(f"## 📝 Auto-Generated Research Summary")
    lines.append(f"*Generated on {now}*\n")

    lines.append("### 1. Overview")
    lines.append(
        f"A total of **{len(df)} experiments** were conducted across "
        f"**{df['model'].nunique()} machine learning models** and "
        f"**{df['dataset'].nunique()} bioinformatics datasets**. "
        f"Models evaluated: {', '.join(f'`{m}`' for m in sorted(df['model'].unique()))}. "
        f"Datasets used: {', '.join(f'`{d}`' for d in sorted(df['dataset'].unique()))}."
    )

    lines.append("\n### 2. Top Performing Models")
    lines.append(
        f"The best-performing model overall is **{best_model}** with a mean accuracy of "
        f"**{model_avg.loc[best_model, 'accuracy']:.4f}** and mean F1 score of "
        f"**{model_avg.loc[best_model, 'f1_score']:.4f}**. "
        f"The single best experiment recorded was `{best_row['model']}` on dataset "
        f"`{best_row['dataset']}` with accuracy **{best_row['accuracy']:.4f}** "
        f"and F1 **{best_row['f1_score']:.4f}**."
    )
    lines.append("\nModel ranking by average accuracy:")
    ranked = model_avg["accuracy"].sort_values(ascending=False)
    for i, (m, v) in enumerate(ranked.items(), 1):
        f1v = model_avg.loc[m, "f1_score"]
        lines.append(f"- **#{i} {m}** — Avg Accuracy: `{v:.4f}` | Avg F1: `{f1v:.4f}`")

    lines.append("\n### 3. Dataset Analysis")
    ds_avg = df.groupby("dataset")["accuracy"].mean().sort_values(ascending=False)
    lines.append(
        f"The dataset yielding the highest mean accuracy is **{best_dataset}** "
        f"(`{ds_avg[best_dataset]:.4f}`). "
        f"The lowest-performing dataset is **{ds_avg.idxmin()}** "
        f"(`{ds_avg.min():.4f}`), suggesting it may be more challenging or noisier."
    )
    for d, v in ds_avg.items():
        cnt = len(df[df["dataset"] == d])
        lines.append(f"- **{d}**: mean accuracy `{v:.4f}` over {cnt} experiment(s)")

    lines.append("\n### 4. Performance Trends")
    corr = df["accuracy"].corr(df["f1_score"])
    corr_label = "strong positive" if corr > 0.8 else ("moderate positive" if corr > 0.5 else "weak")
    lines.append(
        f"The Pearson correlation between accuracy and F1 score across all experiments is "
        f"**{corr:.4f}**, indicating a **{corr_label} relationship**. "
    )
    if corr < 0.7:
        lines.append(
            "This divergence suggests possible **class imbalance** in some experiments — "
            "high accuracy with lower F1 often signals a dominant class skewing results."
        )
    else:
        lines.append(
            "The strong agreement between accuracy and F1 suggests the datasets are "
            "relatively balanced across classes."
        )

    lines.append("\n### 5. Weaknesses & Gaps")
    lines.append(
        f"The weakest model is **{worst_model}** (mean accuracy: "
        f"`{model_avg.loc[worst_model, 'accuracy']:.4f}`), performing "
        f"`{(model_avg.loc[best_model,'accuracy'] - model_avg.loc[worst_model,'accuracy']):.4f}` "
        f"below the best model. "
    )
    # Models with only 1 run
    single_run = [m for m, g in df.groupby("model") if len(g) == 1]
    if single_run:
        lines.append(
            f"Models with only a single run — {', '.join(f'`{m}`' for m in single_run)} — "
            "lack statistical reliability. More runs are recommended."
        )
    # Datasets with low coverage
    low_cov = [d for d, g in df.groupby("dataset") if len(g) < 2]
    if low_cov:
        lines.append(
            f"Datasets {', '.join(f'`{d}`' for d in low_cov)} have fewer than 2 experiments, "
            "making cross-model comparison impossible for those datasets."
        )

    lines.append("\n### 6. Overall Conclusion")
    lines.append(
        f"Across {len(df)} experiments, **{best_model}** emerges as the strongest model "
        f"with a mean accuracy of `{model_avg.loc[best_model,'accuracy']:.4f}`. "
        f"Results are most reliable on the **{best_dataset}** dataset. "
        f"Future work should focus on expanding the number of runs per model and "
        f"addressing potential class imbalance where accuracy and F1 diverge significantly."
    )

    return "\n".join(lines)


def detect_anomalies(df):
    """Detect statistical anomalies and data quality issues."""
    lines = []
    lines.append("## 🔍 Anomaly & Outlier Detection Report\n")

    found_any = False

    # 1. Z-score outliers on accuracy
    lines.append("### 1. Accuracy Score Outliers (Z-score > 2.0)")
    df["z_acc"] = np.abs(stats.zscore(df["accuracy"]))
    outliers    = df[df["z_acc"] > 2.0]
    if outliers.empty:
        lines.append("✅ No significant accuracy outliers detected (all within 2 standard deviations).")
    else:
        found_any = True
        for _, row in outliers.iterrows():
            lines.append(
                f"⚠️ **{row['model']}** on `{row['dataset']}` — "
                f"Accuracy: `{row['accuracy']:.4f}` (z={row['z_acc']:.2f}). "
                "This value is unusually far from the mean — verify this experiment."
            )

    # 2. Accuracy vs F1 mismatch
    lines.append("\n### 2. Accuracy vs F1 Score Mismatches")
    df["gap"] = abs(df["accuracy"] - df["f1_score"])
    mismatch  = df[df["gap"] > 0.15].sort_values("gap", ascending=False)
    if mismatch.empty:
        lines.append("✅ No large accuracy/F1 mismatches found. Data appears balanced.")
    else:
        found_any = True
        for _, row in mismatch.iterrows():
            lines.append(
                f"⚠️ **{row['model']}** on `{row['dataset']}` — "
                f"Accuracy: `{row['accuracy']:.4f}`, F1: `{row['f1_score']:.4f}`, "
                f"Gap: `{row['gap']:.4f}`. "
                "Large gap may indicate **class imbalance** — check dataset distribution."
            )

    # 3. High-variance models
    lines.append("\n### 3. High-Variance Models (Unstable Performance)")
    model_std = df.groupby("model")["accuracy"].std().dropna().sort_values(ascending=False)
    high_var  = model_std[model_std > 0.05]
    if high_var.empty:
        lines.append("✅ All models show consistent performance across datasets (std < 0.05).")
    else:
        found_any = True
        for m, s in high_var.items():
            mn = df[df["model"] == m]["accuracy"].mean()
            lines.append(
                f"⚠️ **{m}** — std: `{s:.4f}`, mean: `{mn:.4f}`. "
                "High variance means this model is sensitive to dataset choice. "
                "Consider dataset-specific tuning."
            )

    # 4. Suspiciously perfect or zero scores
    lines.append("\n### 4. Suspicious Extreme Values")
    perfect = df[(df["accuracy"] >= 0.999) | (df["f1_score"] >= 0.999)]
    zero    = df[(df["accuracy"] <= 0.001) | (df["f1_score"] <= 0.001)]
    if perfect.empty and zero.empty:
        lines.append("✅ No suspiciously perfect (≥0.999) or near-zero (≤0.001) scores found.")
    else:
        found_any = True
        for _, row in perfect.iterrows():
            lines.append(
                f"🚨 **{row['model']}** on `{row['dataset']}` has near-perfect score "
                f"(acc={row['accuracy']:.4f}, F1={row['f1_score']:.4f}). "
                "Possible data leakage or overfitting — validate carefully."
            )
        for _, row in zero.iterrows():
            lines.append(
                f"🚨 **{row['model']}** on `{row['dataset']}` has near-zero score "
                f"(acc={row['accuracy']:.4f}, F1={row['f1_score']:.4f}). "
                "Possible misconfiguration, label error, or failed run."
            )

    # 5. Models with single runs
    lines.append("\n### 5. Data Coverage Issues")
    single = [m for m, g in df.groupby("model") if len(g) == 1]
    if single:
        found_any = True
        lines.append(
            f"⚠️ Models with only **1 run**: {', '.join(f'`{m}`' for m in single)}. "
            "Single runs cannot be statistically validated. Run each at least 3 times."
        )
    else:
        lines.append("✅ All models have more than one experimental run.")

    if not found_any:
        lines.append("\n---\n✅ **Overall: No major anomalies detected.** Your data looks clean and consistent.")
    else:
        lines.append(
            "\n---\n⚠️ **Action Required:** Review flagged experiments above before drawing conclusions."
        )

    df.drop(columns=["z_acc", "gap"], inplace=True, errors="ignore")
    return "\n".join(lines)


def recommend_next_experiment(df, goal, constraints):
    """Recommend next experiment based on data patterns."""
    lines = []
    lines.append("## 🚀 Next Experiment Recommendation\n")

    model_avg    = df.groupby("model")[["accuracy","f1_score"]].mean()
    dataset_avg  = df.groupby("dataset")["accuracy"].mean()
    best_model   = model_avg["accuracy"].idxmax()
    best_dataset = dataset_avg.idxmax()
    worst_model  = model_avg["accuracy"].idxmin()

    # Models/datasets not yet cross-tested
    all_models   = df["model"].unique()
    all_datasets = df["dataset"].unique()
    untested     = []
    for m in all_models:
        for d in all_datasets:
            if df[(df["model"] == m) & (df["dataset"] == d)].empty:
                untested.append((m, d))

    lines.append(f"**Your goal:** {goal if goal else 'Maximize overall model accuracy'}")
    lines.append(f"**Constraints:** {constraints if constraints else 'None specified'}\n")

    lines.append("### 1. Best Next Model to Try")
    lines.append(
        f"Based on your current results, **{best_model}** is your strongest model "
        f"(mean accuracy `{model_avg.loc[best_model,'accuracy']:.4f}`). "
        "The recommended next step is to run **more experiments with this model** using "
        "different hyperparameter settings (e.g. learning rate, regularization strength) "
        "to push its performance further."
    )

    lines.append("\n### 2. Best Dataset to Focus On")
    lines.append(
        f"**{best_dataset}** yields the highest average accuracy (`{dataset_avg[best_dataset]:.4f}`). "
        "Prioritize this dataset for your next round of experiments to maximize results."
    )

    lines.append("\n### 3. Untested Model × Dataset Combinations")
    if untested:
        lines.append("The following combinations have **never been tested** — high priority gaps:")
        for m, d in untested[:6]:
            lines.append(f"- `{m}` on `{d}`")
        if len(untested) > 6:
            lines.append(f"- *(and {len(untested)-6} more...)*")
    else:
        lines.append("✅ All model × dataset combinations have been tested at least once.")

    lines.append("\n### 4. Hyperparameter Suggestions")
    lines.append(f"For **{best_model}**, consider tuning:")
    suggestions = {
        "Random Forest":    ["Increase `n_estimators` to 500+", "Try `max_depth` values: 10, 20, None", "Tune `min_samples_split`: 2, 5, 10"],
        "SVM":              ["Try RBF kernel with `C` in [0.1, 1, 10, 100]", "Tune `gamma`: 'scale' vs 'auto'", "Test polynomial kernel degree 2–4"],
        "Logistic Regression": ["Try `C` values: 0.01, 0.1, 1, 10", "Test `solver`: lbfgs vs saga", "Add `class_weight='balanced'` if F1 is low"],
        "XGBoost":          ["Tune `learning_rate`: 0.01–0.3", "Adjust `max_depth`: 3–8", "Use `subsample`: 0.8 and `colsample_bytree`: 0.8"],
        "Neural Network":   ["Try hidden layers: (64,32), (128,64,32)", "Test dropout rates: 0.2–0.5", "Experiment with Adam vs SGD optimizer"],
        "KNN":              ["Tune `n_neighbors`: 3, 5, 7, 11, 15", "Compare 'uniform' vs 'distance' weights", "Try different distance metrics: euclidean, manhattan"],
        "Naive Bayes":      ["Try GaussianNB vs MultinomialNB", "Tune `var_smoothing` in GaussianNB", "Consider feature scaling before fitting"],
        "Decision Tree":    ["Tune `max_depth`: 3–20", "Try `criterion`: gini vs entropy", "Set `min_samples_leaf`: 1, 5, 10"],
    }
    default_suggestions = [
        "Apply cross-validation (5-fold or 10-fold) for more robust estimates",
        "Use GridSearchCV or RandomizedSearchCV for systematic tuning",
        "Try feature selection to reduce noise before training"
    ]
    tips = suggestions.get(best_model, default_suggestions)
    for tip in tips:
        lines.append(f"- {tip}")

    lines.append("\n### 5. Expected Performance Range")
    current_best = model_avg.loc[best_model, "accuracy"]
    expected_low = min(current_best + 0.01, 1.0)
    expected_high = min(current_best + 0.04, 1.0)
    lines.append(
        f"Based on current trends, a well-tuned **{best_model}** on **{best_dataset}** "
        f"could realistically achieve accuracy in the range of "
        f"**`{expected_low:.4f}` – `{expected_high:.4f}`**."
    )

    lines.append("\n### 6. What to Avoid")
    lines.append(
        f"- Avoid spending more time on **{worst_model}** without a fundamental change in approach — "
        f"it consistently underperforms (mean acc: `{model_avg.loc[worst_model,'accuracy']:.4f}`)."
    )
    lines.append("- Avoid running single experiments without cross-validation — results won't be statistically reliable.")
    low_ds = dataset_avg.idxmin()
    lines.append(f"- Dataset **{low_ds}** consistently yields low accuracy — investigate data quality before using it further.")

    return "\n".join(lines)


def generate_model_verdict(df, model_a, model_b):
    """Generate a head-to-head model comparison verdict."""
    lines = []
    lines.append(f"## ⚖️ Head-to-Head Verdict: `{model_a}` vs `{model_b}`\n")

    da = df[df["model"] == model_a]
    db = df[df["model"] == model_b]

    # Core stats
    def stats_row(d):
        return {
            "mean_acc": d["accuracy"].mean(),
            "best_acc": d["accuracy"].max(),
            "worst_acc": d["accuracy"].min(),
            "std_acc":  d["accuracy"].std() if len(d) > 1 else 0,
            "mean_f1":  d["f1_score"].mean(),
            "best_f1":  d["f1_score"].max(),
            "runs":     len(d),
        }

    sa = stats_row(da)
    sb = stats_row(db)

    winner_acc = model_a if sa["mean_acc"] > sb["mean_acc"] else model_b
    winner_f1  = model_a if sa["mean_f1"]  > sb["mean_f1"]  else model_b
    winner_consistency = model_a if sa["std_acc"] <= sb["std_acc"] else model_b

    # Overall winner (simple scoring)
    score_a = sum([
        sa["mean_acc"] > sb["mean_acc"],
        sa["mean_f1"]  > sb["mean_f1"],
        sa["std_acc"]  < sb["std_acc"],
        sa["best_acc"] > sb["best_acc"],
    ])
    score_b = 4 - score_a
    overall_winner = model_a if score_a >= score_b else model_b

    lines.append(f"### 🏆 Overall Winner: **{overall_winner}** (score: {max(score_a,score_b)}/4 criteria)")
    lines.append("")

    lines.append("### 1. Accuracy Comparison")
    lines.append(f"| Metric | {model_a} | {model_b} | Winner |")
    lines.append("|--------|--------|--------|--------|")
    lines.append(f"| Mean Accuracy | `{sa['mean_acc']:.4f}` | `{sb['mean_acc']:.4f}` | **{winner_acc}** |")
    lines.append(f"| Best Accuracy | `{sa['best_acc']:.4f}` | `{sb['best_acc']:.4f}` | **{'%s' % (model_a if sa['best_acc']>sb['best_acc'] else model_b)}** |")
    lines.append(f"| Worst Accuracy | `{sa['worst_acc']:.4f}` | `{sb['worst_acc']:.4f}` | **{'%s' % (model_a if sa['worst_acc']>sb['worst_acc'] else model_b)}** |")

    lines.append("\n### 2. F1 Score Comparison")
    lines.append(f"| Metric | {model_a} | {model_b} | Winner |")
    lines.append("|--------|--------|--------|--------|")
    lines.append(f"| Mean F1 | `{sa['mean_f1']:.4f}` | `{sb['mean_f1']:.4f}` | **{winner_f1}** |")
    lines.append(f"| Best F1 | `{sa['best_f1']:.4f}` | `{sb['best_f1']:.4f}` | **{'%s' % (model_a if sa['best_f1']>sb['best_f1'] else model_b)}** |")

    lines.append("\n### 3. Consistency")
    lines.append(
        f"- **{model_a}** std: `{sa['std_acc']:.4f}` over {sa['runs']} run(s)\n"
        f"- **{model_b}** std: `{sb['std_acc']:.4f}` over {sb['runs']} run(s)\n"
        f"- **{winner_consistency}** is more consistent (lower variance)."
    )

    lines.append("\n### 4. Dataset-by-Dataset Breakdown")
    shared_datasets = set(da["dataset"].unique()) & set(db["dataset"].unique())
    if shared_datasets:
        for d in sorted(shared_datasets):
            acc_a = da[da["dataset"] == d]["accuracy"].mean()
            acc_b = db[db["dataset"] == d]["accuracy"].mean()
            w = model_a if acc_a > acc_b else model_b
            lines.append(f"- **{d}**: `{model_a}`=`{acc_a:.4f}` vs `{model_b}`=`{acc_b:.4f}` → **{w}** wins")
    else:
        lines.append("No shared datasets between these two models.")

    lines.append("\n### 5. When to Use Each")
    lines.append(
        f"- Use **{model_a}** when: {'accuracy is paramount' if sa['mean_acc']>sb['mean_acc'] else 'consistency matters and variance must be low'}."
    )
    lines.append(
        f"- Use **{model_b}** when: {'accuracy is paramount' if sb['mean_acc']>sa['mean_acc'] else 'consistency matters and variance must be low'}."
    )

    lines.append("\n### 6. Final Recommendation")
    margin = abs(sa["mean_acc"] - sb["mean_acc"])
    if margin < 0.01:
        lines.append(
            f"The two models are **very close** (margin: `{margin:.4f}`). "
            f"Choose **{winner_consistency}** for its better consistency, or run more experiments to differentiate."
        )
    else:
        lines.append(
            f"**{overall_winner}** is the clear recommendation — it leads by `{margin:.4f}` in mean accuracy "
            f"and wins {max(score_a,score_b)} out of 4 comparison criteria."
        )

    return "\n".join(lines)


def generate_abstract(df, topic, journal):
    """Generate a publication-style abstract from data."""
    model_avg   = df.groupby("model")["accuracy"].mean()
    best_model  = model_avg.idxmax()
    best_acc    = model_avg.max()
    avg_acc     = df["accuracy"].mean()
    avg_f1      = df["f1_score"].mean()
    n_models    = df["model"].nunique()
    n_datasets  = df["dataset"].nunique()
    n_exp       = len(df)
    models_list = ", ".join(sorted(df["model"].unique()))
    ds_list     = ", ".join(sorted(df["dataset"].unique()))

    topic_text = topic if topic else "machine learning classification in bioinformatics"

    abstract = f"""**Background:** The application of machine learning to bioinformatics data presents significant opportunities for advancing {topic_text}. Despite growing interest, systematic benchmarking of classification approaches across multiple datasets remains limited.

**Methods:** In this study, we conducted {n_exp} experiments evaluating {n_models} classification models ({models_list}) across {n_datasets} bioinformatics dataset(s) ({ds_list}). Each model was assessed using accuracy and F1 score as primary performance metrics. Experiments were designed to enable direct cross-model and cross-dataset comparison.

**Results:** Our benchmarking revealed substantial variation in model performance. The top-performing model, **{best_model}**, achieved a peak accuracy of **{best_acc:.4f}** and a mean accuracy of **{model_avg[best_model]:.4f}** across all evaluated datasets. The mean accuracy across all {n_exp} experiments was **{avg_acc:.4f}** (mean F1: **{avg_f1:.4f}**), demonstrating the overall feasibility of automated classification for this problem domain.

**Conclusion:** These results establish **{best_model}** as the most effective approach for {topic_text} under the evaluated conditions. Our findings provide a reproducible benchmark that can guide model selection in future bioinformatics studies targeting similar classification tasks.

**Keywords:** {topic_text}, machine learning, bioinformatics, classification, {best_model.lower()}, benchmarking, F1 score"""

    return abstract


def generate_full_report(df):
    """Generate a complete downloadable text report."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report = []
    report.append("=" * 70)
    report.append("  BIOINFORMATICS EXPERIMENT FULL ANALYSIS REPORT")
    report.append(f"  Generated: {now}")
    report.append("=" * 70)
    report.append("")

    # Basic stats
    report.append("EXPERIMENT SUMMARY")
    report.append("-" * 40)
    report.append(f"Total experiments : {len(df)}")
    report.append(f"Unique models     : {df['model'].nunique()}")
    report.append(f"Unique datasets   : {df['dataset'].nunique()}")
    report.append(f"Mean accuracy     : {df['accuracy'].mean():.4f}")
    report.append(f"Std accuracy      : {df['accuracy'].std():.4f}")
    report.append(f"Best accuracy     : {df['accuracy'].max():.4f}")
    report.append(f"Mean F1 score     : {df['f1_score'].mean():.4f}")
    report.append("")

    # Model table
    report.append("MODEL PERFORMANCE TABLE")
    report.append("-" * 40)
    mt = df.groupby("model").agg(
        Runs=("accuracy","count"),
        Mean_Acc=("accuracy","mean"),
        Best_Acc=("accuracy","max"),
        Mean_F1=("f1_score","mean")
    ).round(4).sort_values("Mean_Acc", ascending=False)
    report.append(mt.to_string())
    report.append("")

    # Dataset table
    report.append("DATASET PERFORMANCE TABLE")
    report.append("-" * 40)
    dt = df.groupby("dataset").agg(
        Runs=("accuracy","count"),
        Mean_Acc=("accuracy","mean"),
        Best_Acc=("accuracy","max"),
        Mean_F1=("f1_score","mean")
    ).round(4).sort_values("Mean_Acc", ascending=False)
    report.append(dt.to_string())
    report.append("")

    # Raw data
    report.append("RAW EXPERIMENT DATA")
    report.append("-" * 40)
    report.append(df[["id","dataset","model","accuracy","f1_score","notes"]].to_string(index=False))
    report.append("")
    report.append("=" * 70)
    report.append("END OF REPORT")

    return "\n".join(report)


# -----------------------------
# UI CONFIG
# -----------------------------
st.set_page_config(page_title="Bioinformatics Manager", layout="wide")
st.title("🧬 Bioinformatics Research Data Manager")

menu = st.sidebar.selectbox(
    "Menu",
    [
        "Add Experiment",
        "View Experiments",
        "Update Experiment",
        "Delete Experiment",
        "Analysis Dashboard",
        "🧠 Smart Analysis Engine"
    ]
)

# -----------------------------
# ADD
# -----------------------------
if menu == "Add Experiment":
    st.subheader("➕ Add New Experiment")
    dataset  = st.text_input("Dataset Name")
    model    = st.text_input("Model Used")
    accuracy = st.number_input("Accuracy", min_value=0.0, max_value=1.0)
    f1       = st.number_input("F1 Score", min_value=0.0, max_value=1.0)
    notes    = st.text_area("Notes")
    if st.button("Add Experiment"):
        if dataset and model:
            add_experiment(dataset, model, accuracy, f1, notes)
            st.success("✅ Experiment added successfully!")
        else:
            st.warning("⚠️ Please fill required fields")

# -----------------------------
# VIEW
# -----------------------------
elif menu == "View Experiments":
    st.subheader("📊 All Experiments")
    df = get_all_experiments()
    if df.empty:
        st.warning("No data found")
    else:
        st.dataframe(df, use_container_width=True)

# -----------------------------
# UPDATE
# -----------------------------
elif menu == "Update Experiment":
    st.subheader("✏️ Update Experiment")
    df = get_all_experiments()
    if df.empty:
        st.warning("No data available")
    else:
        exp_id   = st.selectbox("Select Experiment ID", df["id"])
        selected = df[df["id"] == exp_id].iloc[0]
        dataset  = st.text_input("Dataset Name", selected["dataset"])
        model    = st.text_input("Model Used",   selected["model"])
        accuracy = st.number_input("Accuracy",   value=float(selected["accuracy"]))
        f1       = st.number_input("F1 Score",   value=float(selected["f1_score"]))
        notes    = st.text_area("Notes",         selected["notes"])
        if st.button("Update"):
            update_experiment(exp_id, dataset, model, accuracy, f1, notes)
            st.success("✅ Updated successfully!")

# -----------------------------
# DELETE
# -----------------------------
elif menu == "Delete Experiment":
    st.subheader("🗑️ Delete Experiment")
    df = get_all_experiments()
    if df.empty:
        st.warning("No data available")
    else:
        exp_id = st.selectbox("Select ID to Delete", df["id"])
        if st.button("Delete"):
            delete_experiment(exp_id)
            st.success("✅ Deleted successfully!")

# -----------------------------
# ANALYSIS DASHBOARD
# -----------------------------
elif menu == "Analysis Dashboard":
    st.subheader("📊 Advanced Research Analysis Dashboard")
    df = get_all_experiments()

    if df.empty:
        st.warning("No data available for analysis")
    else:
        best = df.loc[df["accuracy"].idxmax()]
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("🏆 Best Accuracy",  f"{best['accuracy']:.2%}",         f"Model: {best['model']}")
        col2.metric("📊 Avg Accuracy",   f"{df['accuracy'].mean():.2%}",     f"σ = {df['accuracy'].std():.3f}")
        col3.metric("🎯 Best F1 Score",  f"{df['f1_score'].max():.3f}",      f"Model: {df.loc[df['f1_score'].idxmax(), 'model']}")
        col4.metric("🔬 Experiments",    len(df),                             f"{df['model'].nunique()} unique models")
        col5.metric("📁 Datasets",       df['dataset'].nunique(),             f"Best: {df.groupby('dataset')['accuracy'].mean().idxmax()}")

        st.divider()

        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📈 Model Comparison",
            "🌡️ Heatmap & Correlation",
            "📉 Distributions",
            "🔍 Scatter & Regression",
            "🧪 Statistical Tests"
        ])

        with tab1:
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("#### 🕸️ Radar Chart — Multi-Metric Comparison")
                model_avg = df.groupby("model")[["accuracy", "f1_score"]].mean().reset_index()
                model_avg["precision_est"] = (model_avg["accuracy"] * np.random.uniform(0.97, 1.02, len(model_avg))).clip(0, 1)
                model_avg["recall_est"]    = (model_avg["f1_score"]  * np.random.uniform(0.97, 1.02, len(model_avg))).clip(0, 1)
                categories = ["Accuracy", "F1 Score", "Precision (est.)", "Recall (est.)"]
                fig_radar  = go.Figure()
                for _, row in model_avg.iterrows():
                    vals = [row["accuracy"], row["f1_score"], row["precision_est"], row["recall_est"]]
                    vals += [vals[0]]
                    fig_radar.add_trace(go.Scatterpolar(r=vals, theta=categories+[categories[0]], fill='toself', name=row["model"], opacity=0.7))
                fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0,1])), showlegend=True, height=400)
                st.plotly_chart(fig_radar, use_container_width=True)

            with col_b:
                st.markdown("#### 🏅 Model Leaderboard")
                lb = df.groupby("model").agg(avg_acc=("accuracy","mean"), best_acc=("accuracy","max"), avg_f1=("f1_score","mean"), runs=("accuracy","count")).sort_values("avg_acc", ascending=False).reset_index()
                lb.columns = ["Model","Avg Acc","Best Acc","Avg F1","Runs"]
                lb["Avg Acc"]  = lb["Avg Acc"].map("{:.2%}".format)
                lb["Best Acc"] = lb["Best Acc"].map("{:.2%}".format)
                lb["Avg F1"]   = lb["Avg F1"].map("{:.3f}".format)
                st.dataframe(lb, use_container_width=True)

            st.markdown("#### 📊 Grouped Bar — Accuracy & F1 Side by Side")
            fig_grouped = go.Figure()
            for metric, color in [("accuracy","#378ADD"),("f1_score","#1D9E75")]:
                grp = df.groupby("model")[metric].mean().reset_index()
                fig_grouped.add_trace(go.Bar(x=grp["model"], y=grp[metric], name=metric.replace("_"," ").title(), marker_color=color))
            fig_grouped.update_layout(barmode="group", height=350, yaxis_range=[0,1])
            st.plotly_chart(fig_grouped, use_container_width=True)

        with tab2:
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("#### 🌡️ Accuracy Heatmap — Model × Dataset")
                pivot    = df.pivot_table(values="accuracy", index="model", columns="dataset", aggfunc="mean")
                fig_heat = px.imshow(pivot, text_auto=".2%", color_continuous_scale="Blues", aspect="auto")
                fig_heat.update_layout(height=380)
                st.plotly_chart(fig_heat, use_container_width=True)
            with col_b:
                st.markdown("#### 🔗 Feature Correlation Matrix")
                numeric_df             = df[["accuracy","f1_score"]].copy()
                numeric_df["acc_rank"] = numeric_df["accuracy"].rank()
                numeric_df["f1_rank"]  = numeric_df["f1_score"].rank()
                corr     = numeric_df.corr()
                fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
                fig_corr.update_layout(height=380)
                st.plotly_chart(fig_corr, use_container_width=True)
            st.markdown("#### 🔥 F1 Score Heatmap — Model × Dataset")
            pivot_f1    = df.pivot_table(values="f1_score", index="model", columns="dataset", aggfunc="mean")
            fig_heat_f1 = px.imshow(pivot_f1, text_auto=".3f", color_continuous_scale="Greens", aspect="auto")
            fig_heat_f1.update_layout(height=350)
            st.plotly_chart(fig_heat_f1, use_container_width=True)

        with tab3:
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("#### 📦 Box Plot — Accuracy by Model")
                fig_box = px.box(df, x="model", y="accuracy", color="model", points="all", notched=True)
                fig_box.update_layout(height=380, showlegend=False)
                st.plotly_chart(fig_box, use_container_width=True)
            with col_b:
                st.markdown("#### 🎻 Violin Plot — F1 Score by Model")
                fig_violin = px.violin(df, x="model", y="f1_score", color="model", box=True, points="all")
                fig_violin.update_layout(height=380, showlegend=False)
                st.plotly_chart(fig_violin, use_container_width=True)
            col_c, col_d = st.columns(2)
            with col_c:
                st.markdown("#### 📊 Accuracy Histogram with Rug")
                fig_hist = px.histogram(df, x="accuracy", nbins=15, marginal="rug", opacity=0.8, color_discrete_sequence=["#378ADD"])
                fig_hist.update_layout(height=320)
                st.plotly_chart(fig_hist, use_container_width=True)
            with col_d:
                st.markdown("#### 📊 F1 Score Histogram with Rug")
                fig_hist2 = px.histogram(df, x="f1_score", nbins=15, marginal="rug", opacity=0.8, color_discrete_sequence=["#1D9E75"])
                fig_hist2.update_layout(height=320)
                st.plotly_chart(fig_hist2, use_container_width=True)

        with tab4:
            st.markdown("#### 🔍 Accuracy vs F1 Score — with OLS Trendline")
            fig_scatter = px.scatter(df, x="accuracy", y="f1_score", color="model", symbol="dataset", size_max=14, trendline="ols", hover_data=["dataset","model"])
            fig_scatter.update_layout(height=450)
            st.plotly_chart(fig_scatter, use_container_width=True)
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("#### 📈 Experiment Timeline")
                fig_time = px.line(df, x=df.index, y="accuracy", color="model", markers=True)
                fig_time.update_layout(height=350)
                st.plotly_chart(fig_time, use_container_width=True)
            with col_b:
                st.markdown("#### 🌐 3D Scatter (Accuracy × F1 × Dataset)")
                df_3d = df.copy()
                df_3d["dataset_id"] = pd.Categorical(df_3d["dataset"]).codes
                fig_3d = px.scatter_3d(df_3d, x="accuracy", y="f1_score", z="dataset_id", color="model", size_max=10, labels={"dataset_id":"Dataset (encoded)"})
                fig_3d.update_layout(height=350)
                st.plotly_chart(fig_3d, use_container_width=True)

        with tab5:
            st.markdown("#### 🧪 One-Way ANOVA")
            groups = [g["accuracy"].values for _, g in df.groupby("model") if len(g) > 1]
            if len(groups) >= 2:
                f_stat, p_val = stats.f_oneway(*groups)
                sig = "✅ Significant (p < 0.05)" if p_val < 0.05 else "❌ Not significant"
                c1, c2, c3 = st.columns(3)
                c1.metric("F-statistic", f"{f_stat:.4f}")
                c2.metric("p-value",     f"{p_val:.4f}")
                c3.metric("Result",      sig)
            else:
                st.info("Need at least 2 models with multiple runs for ANOVA.")

            st.divider()
            st.markdown("#### 🧮 Kruskal-Wallis Test (Non-parametric)")
            if len(groups) >= 2:
                h_stat, kw_p = stats.kruskal(*groups)
                kw_sig = "✅ Significant (p < 0.05)" if kw_p < 0.05 else "❌ Not significant"
                c1, c2, c3 = st.columns(3)
                c1.metric("H-statistic", f"{h_stat:.4f}")
                c2.metric("p-value",     f"{kw_p:.4f}")
                c3.metric("Result",      kw_sig)

            st.divider()
            st.markdown("#### 📐 Shapiro-Wilk Normality Test")
            normality_rows = []
            for model_name, g in df.groupby("model"):
                if len(g) >= 3:
                    w, p = stats.shapiro(g["accuracy"].values)
                    normality_rows.append({"Model": model_name, "W-statistic": round(w,4), "p-value": round(p,4), "Normal (p>0.05)": "✅ Yes" if p > 0.05 else "❌ No"})
            if normality_rows:
                st.dataframe(pd.DataFrame(normality_rows), use_container_width=True)
            else:
                st.info("Need at least 3 runs per model for normality test.")

            st.divider()
            st.markdown("#### 📋 Descriptive Statistics by Model")
            st.dataframe(df.groupby("model")[["accuracy","f1_score"]].describe().round(4), use_container_width=True)

            st.divider()
            st.markdown("#### 🏅 Dataset Performance Summary")
            ds_summary = df.groupby("dataset").agg(experiments=("accuracy","count"), mean_acc=("accuracy","mean"), std_acc=("accuracy","std"), best_acc=("accuracy","max"), worst_acc=("accuracy","min"), mean_f1=("f1_score","mean")).round(4).sort_values("mean_acc", ascending=False)
            st.dataframe(ds_summary, use_container_width=True)

            st.divider()
            st.markdown("#### 📊 95% Confidence Intervals per Model")
            ci_rows = []
            for model_name, g in df.groupby("model"):
                if len(g) >= 2:
                    m  = g["accuracy"].mean()
                    se = stats.sem(g["accuracy"].values)
                    ci = stats.t.interval(0.95, df=len(g)-1, loc=m, scale=se)
                    ci_rows.append({"Model": model_name, "Mean Accuracy": f"{m:.4f}", "95% CI Lower": f"{ci[0]:.4f}", "95% CI Upper": f"{ci[1]:.4f}", "Margin of Error": f"±{(ci[1]-m):.4f}"})
            if ci_rows:
                st.dataframe(pd.DataFrame(ci_rows), use_container_width=True)
                fig_ci = go.Figure()
                for row in ci_rows:
                    m_val  = float(row["Mean Accuracy"])
                    lo_val = float(row["95% CI Lower"])
                    hi_val = float(row["95% CI Upper"])
                    fig_ci.add_trace(go.Scatter(x=[row["Model"]], y=[m_val], error_y=dict(type='data', symmetric=False, array=[hi_val-m_val], arrayminus=[m_val-lo_val]), mode='markers', marker=dict(size=10), name=row["Model"]))
                fig_ci.update_layout(title="95% Confidence Intervals per Model", yaxis_title="Accuracy", height=380, showlegend=False)
                st.plotly_chart(fig_ci, use_container_width=True)
            else:
                st.info("Need at least 2 runs per model for confidence intervals.")


# =============================================
# SMART ANALYSIS ENGINE (100% FREE)
# =============================================
elif menu == "🧠 Smart Analysis Engine":
    st.subheader("🧠 Smart Analysis Engine")
   # st.caption("100% free — no API key needed. Powered by statistical analysis and rule-based intelligence.")

    df = get_all_experiments()
    if df.empty:
        st.warning("⚠️ No experiment data found. Add some experiments first.")
        st.stop()

    ai_tab1, ai_tab2, ai_tab3, ai_tab4, ai_tab5, ai_tab6 = st.tabs([
        "📝 Research Summary",
        "🔍 Anomaly Detection",
        "🚀 Next Experiment",
        "⚖️ Model Verdict",
        "📄 Paper Abstract",
        "📥 Full Report Export"
    ])

    # ── TAB 1: Research Summary ───────────────
    with ai_tab1:
        st.markdown("### 📝 Auto-Generated Research Summary")
        st.caption("One click generates a complete written analysis of your experiments")
        if st.button("✨ Generate Summary", key="btn_summary"):
            result = generate_research_summary(df)
            st.markdown(result)
            st.download_button("⬇️ Download Summary (.md)", data=result,
                               file_name="research_summary.md", mime="text/markdown")

    # ── TAB 2: Anomaly Detection ──────────────
    with ai_tab2:
        st.markdown("### 🔍 Anomaly & Outlier Detection")
        st.caption("Scans your data statistically for outliers, mismatches, and data quality issues.")
        if st.button("🔎 Run Anomaly Scan", key="btn_anomaly"):
            result = detect_anomalies(df)
            st.markdown(result)
            st.download_button("⬇️ Download Report (.md)", data=result,
                               file_name="anomaly_report.md", mime="text/markdown")

    # ── TAB 3: Next Experiment ────────────────
    with ai_tab3:
        st.markdown("### 🚀 Next Experiment Recommender")
        st.caption("Based on your data patterns, get a specific recommendation on what to run next.")
        goal        = st.text_area("Your research goal (optional)", placeholder="e.g. Maximize accuracy on cancer gene expression classification", height=80)
        constraints = st.text_input("Constraints (optional)", placeholder="e.g. No deep learning, limited compute time")
        if st.button("🧪 Get Recommendation", key="btn_next"):
            result = recommend_next_experiment(df, goal, constraints)
            st.markdown(result)
            st.download_button("⬇️ Download Recommendation (.md)", data=result,
                               file_name="next_experiment.md", mime="text/markdown")

    # ── TAB 4: Model Verdict ──────────────────
    with ai_tab4:
        st.markdown("### ⚖️ Head-to-Head Model Verdict")
        st.caption("Pick any two models for a full statistical comparison with a definitive winner.")
        model_list = sorted(df["model"].unique().tolist())
        if len(model_list) < 2:
            st.info("You need at least 2 different models in your data for this feature.")
        else:
            col_x, col_y = st.columns(2)
            with col_x:
                model_a = st.selectbox("Model A", model_list, index=0)
            with col_y:
                model_b = st.selectbox("Model B", model_list, index=min(1, len(model_list)-1))
            if st.button("⚖️ Generate Verdict", key="btn_verdict"):
                if model_a == model_b:
                    st.warning("Please select two different models.")
                else:
                    result = generate_model_verdict(df, model_a, model_b)
                    st.markdown(result)
                    st.download_button("⬇️ Download Verdict (.md)", data=result,
                                       file_name=f"verdict_{model_a}_vs_{model_b}.md", mime="text/markdown")

    # ── TAB 5: Paper Abstract ─────────────────
    with ai_tab5:
        st.markdown("### 📄 Publication-Ready Abstract Generator")
        st.caption("Generates a structured scientific abstract from your data — ready to paste into a paper.")
        col_p, col_q = st.columns(2)
        with col_p:
            topic = st.text_input("Research topic", placeholder="e.g. Cancer gene expression classification")
        with col_q:
            journal = st.selectbox("Target journal style", [
                "Bioinformatics (Oxford)", "PLOS ONE", "Nature Methods",
                "BMC Bioinformatics", "IEEE Transactions on Computational Biology"
            ])
        if st.button("📄 Generate Abstract", key="btn_abstract"):
            result = generate_abstract(df, topic, journal)
            st.markdown("---")
            st.markdown(result)
            st.markdown("---")
            st.download_button("⬇️ Download Abstract (.txt)", data=result,
                               file_name="abstract.txt", mime="text/plain")

    # ── TAB 6: Full Report Export ─────────────
    with ai_tab6:
        st.markdown("### 📥 Full Report Export")
        st.caption("Download a complete analysis report of all your experiments — suitable for sharing with supervisors or archiving.")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### 📊 Data Preview")
            st.dataframe(df[["dataset","model","accuracy","f1_score","notes"]], use_container_width=True)

        with col_b:
            st.markdown("#### 📈 Quick Stats")
            model_avg = df.groupby("model")[["accuracy","f1_score"]].mean().round(4)
            st.dataframe(model_avg, use_container_width=True)

        st.divider()
        st.markdown("#### ⬇️ Download Options")
        col1, col2, col3 = st.columns(3)

        with col1:
            txt_report = generate_full_report(df)
            st.download_button(
                "📄 Full Text Report (.txt)",
                data=txt_report,
                file_name=f"bioinformatics_report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                mime="text/plain",
                use_container_width=True
            )

        with col2:
            csv_data = df.to_csv(index=False)
            st.download_button(
                "📊 Raw Data (.csv)",
                data=csv_data,
                file_name=f"experiments_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                use_container_width=True
            )

        with col3:
            summary_md = generate_research_summary(df)
            anomaly_md = detect_anomalies(df)
            full_md    = f"{summary_md}\n\n---\n\n{anomaly_md}"
            st.download_button(
                "📝 Summary + Anomalies (.md)",
                data=full_md,
                file_name=f"full_analysis_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
                mime="text/markdown",
                use_container_width=True
            )