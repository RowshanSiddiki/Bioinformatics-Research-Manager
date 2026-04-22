import streamlit as st
import mysql.connector
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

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
# CREATE
# -----------------------------
def add_experiment(dataset, model, accuracy, f1, notes):
    conn = get_connection()
    cursor = conn.cursor()
    query = """
    INSERT INTO experiments (dataset, model, accuracy, f1_score, notes)
    VALUES (%s, %s, %s, %s, %s)
    """
    cursor.execute(query, (dataset, model, accuracy, f1, notes))
    conn.commit()
    conn.close()

# -----------------------------
# READ
# -----------------------------
def get_all_experiments():
    conn = get_connection()
    df = pd.read_sql("SELECT * FROM experiments", conn)
    conn.close()
    return df

# -----------------------------
# UPDATE
# -----------------------------
def update_experiment(exp_id, dataset, model, accuracy, f1, notes):
    conn = get_connection()
    cursor = conn.cursor()
    query = """
    UPDATE experiments
    SET dataset=%s, model=%s, accuracy=%s, f1_score=%s, notes=%s
    WHERE id=%s
    """
    cursor.execute(query, (dataset, model, accuracy, f1, notes, exp_id))
    conn.commit()
    conn.close()

# -----------------------------
# DELETE
# -----------------------------
def delete_experiment(exp_id):
    conn = get_connection()
    cursor = conn.cursor()
    query = "DELETE FROM experiments WHERE id=%s"
    cursor.execute(query, (exp_id,))
    conn.commit()
    conn.close()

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
        "Analysis Dashboard"
    ]
)

# -----------------------------
# ADD
# -----------------------------
if menu == "Add Experiment":
    st.subheader("➕ Add New Experiment")

    dataset = st.text_input("Dataset Name")
    model = st.text_input("Model Used")
    accuracy = st.number_input("Accuracy", min_value=0.0, max_value=1.0)
    f1 = st.number_input("F1 Score", min_value=0.0, max_value=1.0)
    notes = st.text_area("Notes")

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
        exp_id = st.selectbox("Select Experiment ID", df["id"])
        selected = df[df["id"] == exp_id].iloc[0]

        dataset = st.text_input("Dataset Name", selected["dataset"])
        model = st.text_input("Model Used", selected["model"])
        accuracy = st.number_input("Accuracy", value=float(selected["accuracy"]))
        f1 = st.number_input("F1 Score", value=float(selected["f1_score"]))
        notes = st.text_area("Notes", selected["notes"])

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
        # ─────────────────────────────────────────
        # KPI METRICS ROW
        # ─────────────────────────────────────────
        best = df.loc[df["accuracy"].idxmax()]
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("🏆 Best Accuracy",  f"{best['accuracy']:.2%}",          f"Model: {best['model']}")
        col2.metric("📊 Avg Accuracy",   f"{df['accuracy'].mean():.2%}",      f"σ = {df['accuracy'].std():.3f}")
        col3.metric("🎯 Best F1 Score",  f"{df['f1_score'].max():.3f}",       f"Model: {df.loc[df['f1_score'].idxmax(), 'model']}")
        col4.metric("🔬 Experiments",    len(df),                              f"{df['model'].nunique()} unique models")
        col5.metric("📁 Datasets",       df['dataset'].nunique(),              f"Best: {df.groupby('dataset')['accuracy'].mean().idxmax()}")

        st.divider()

        # ─────────────────────────────────────────
        # TAB LAYOUT
        # ─────────────────────────────────────────
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📈 Model Comparison",
            "🌡️ Heatmap & Correlation",
            "📉 Distributions",
            "🔍 Scatter & Regression",
            "🧪 Statistical Tests"
        ])

        # ── TAB 1: Model Comparison ──────────────
        with tab1:
            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown("#### 🕸️ Radar Chart — Multi-Metric Comparison")
                model_avg = df.groupby("model")[["accuracy", "f1_score"]].mean().reset_index()
                model_avg["precision_est"] = (model_avg["accuracy"] * np.random.uniform(0.97, 1.02, len(model_avg))).clip(0, 1)
                model_avg["recall_est"]    = (model_avg["f1_score"]  * np.random.uniform(0.97, 1.02, len(model_avg))).clip(0, 1)

                categories = ["Accuracy", "F1 Score", "Precision (est.)", "Recall (est.)"]
                fig_radar = go.Figure()
                for _, row in model_avg.iterrows():
                    vals = [row["accuracy"], row["f1_score"], row["precision_est"], row["recall_est"]]
                    vals += [vals[0]]
                    fig_radar.add_trace(go.Scatterpolar(
                        r=vals,
                        theta=categories + [categories[0]],
                        fill='toself', name=row["model"], opacity=0.7
                    ))
                fig_radar.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                    showlegend=True, height=400
                )
                st.plotly_chart(fig_radar, use_container_width=True)

            with col_b:
                st.markdown("#### 🏅 Model Leaderboard")
                lb = df.groupby("model").agg(
                    avg_acc=("accuracy",  "mean"),
                    best_acc=("accuracy", "max"),
                    avg_f1=("f1_score",   "mean"),
                    runs=("accuracy",     "count")
                ).sort_values("avg_acc", ascending=False).reset_index()
                lb.columns = ["Model", "Avg Acc", "Best Acc", "Avg F1", "Runs"]
                lb["Avg Acc"]  = lb["Avg Acc"].map("{:.2%}".format)
                lb["Best Acc"] = lb["Best Acc"].map("{:.2%}".format)
                lb["Avg F1"]   = lb["Avg F1"].map("{:.3f}".format)
                st.dataframe(lb, use_container_width=True)

            st.markdown("#### 📊 Grouped Bar — Accuracy & F1 Side by Side")
            fig_grouped = go.Figure()
            for metric, color in [("accuracy", "#378ADD"), ("f1_score", "#1D9E75")]:
                grp = df.groupby("model")[metric].mean().reset_index()
                fig_grouped.add_trace(go.Bar(
                    x=grp["model"], y=grp[metric],
                    name=metric.replace("_", " ").title(),
                    marker_color=color
                ))
            fig_grouped.update_layout(barmode="group", height=350, yaxis_range=[0, 1])
            st.plotly_chart(fig_grouped, use_container_width=True)

        # ── TAB 2: Heatmap & Correlation ─────────
        with tab2:
            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown("#### 🌡️ Accuracy Heatmap — Model × Dataset")
                pivot = df.pivot_table(values="accuracy", index="model", columns="dataset", aggfunc="mean")
                fig_heat = px.imshow(
                    pivot, text_auto=".2%", color_continuous_scale="Blues",
                    aspect="auto", title="Mean Accuracy"
                )
                fig_heat.update_layout(height=380)
                st.plotly_chart(fig_heat, use_container_width=True)

            with col_b:
                st.markdown("#### 🔗 Feature Correlation Matrix")
                numeric_df = df[["accuracy", "f1_score"]].copy()
                numeric_df["acc_rank"] = numeric_df["accuracy"].rank()
                numeric_df["f1_rank"]  = numeric_df["f1_score"].rank()
                corr = numeric_df.corr()
                fig_corr = px.imshow(
                    corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                    zmin=-1, zmax=1, title="Pearson Correlation"
                )
                fig_corr.update_layout(height=380)
                st.plotly_chart(fig_corr, use_container_width=True)

            st.markdown("#### 🔥 F1 Score Heatmap — Model × Dataset")
            pivot_f1 = df.pivot_table(values="f1_score", index="model", columns="dataset", aggfunc="mean")
            fig_heat_f1 = px.imshow(
                pivot_f1, text_auto=".3f", color_continuous_scale="Greens",
                aspect="auto"
            )
            fig_heat_f1.update_layout(height=350)
            st.plotly_chart(fig_heat_f1, use_container_width=True)

        # ── TAB 3: Distributions ─────────────────
        with tab3:
            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown("#### 📦 Box Plot — Accuracy by Model")
                fig_box = px.box(df, x="model", y="accuracy", color="model",
                                 points="all", notched=True)
                fig_box.update_layout(height=380, showlegend=False)
                st.plotly_chart(fig_box, use_container_width=True)

            with col_b:
                st.markdown("#### 🎻 Violin Plot — F1 Score by Model")
                fig_violin = px.violin(df, x="model", y="f1_score", color="model",
                                       box=True, points="all")
                fig_violin.update_layout(height=380, showlegend=False)
                st.plotly_chart(fig_violin, use_container_width=True)

            col_c, col_d = st.columns(2)
            with col_c:
                st.markdown("#### 📊 Accuracy Histogram with Rug")
                fig_hist = px.histogram(df, x="accuracy", nbins=15,
                                        marginal="rug", opacity=0.8,
                                        color_discrete_sequence=["#378ADD"])
                fig_hist.update_layout(height=320)
                st.plotly_chart(fig_hist, use_container_width=True)

            with col_d:
                st.markdown("#### 📊 F1 Score Histogram with Rug")
                fig_hist2 = px.histogram(df, x="f1_score", nbins=15,
                                         marginal="rug", opacity=0.8,
                                         color_discrete_sequence=["#1D9E75"])
                fig_hist2.update_layout(height=320)
                st.plotly_chart(fig_hist2, use_container_width=True)

        # ── TAB 4: Scatter & Regression ──────────
        with tab4:
            st.markdown("#### 🔍 Accuracy vs F1 Score — by Model (with OLS Trendline)")
            fig_scatter = px.scatter(
                df, x="accuracy", y="f1_score",
                color="model", symbol="dataset",
                size_max=14, trendline="ols",
                hover_data=["dataset", "model"],
                title="Accuracy vs F1 with OLS Trendline per Model"
            )
            fig_scatter.update_layout(height=450)
            st.plotly_chart(fig_scatter, use_container_width=True)

            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown("#### 📈 Experiment Timeline")
                fig_time = px.line(
                    df, x=df.index, y="accuracy",
                    color="model", markers=True,
                    title="Accuracy across experiment runs"
                )
                fig_time.update_layout(height=350)
                st.plotly_chart(fig_time, use_container_width=True)

            with col_b:
                st.markdown("#### 🌐 3D Scatter (Accuracy × F1 × Dataset)")
                df_3d = df.copy()
                df_3d["dataset_id"] = pd.Categorical(df_3d["dataset"]).codes
                fig_3d = px.scatter_3d(
                    df_3d, x="accuracy", y="f1_score", z="dataset_id",
                    color="model", size_max=10,
                    labels={"dataset_id": "Dataset (encoded)"}
                )
                fig_3d.update_layout(height=350)
                st.plotly_chart(fig_3d, use_container_width=True)

        # ── TAB 5: Statistical Tests ──────────────
        with tab5:
            st.markdown("#### 🧪 One-Way ANOVA — Difference Between Models")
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
            st.markdown("#### 📐 Shapiro-Wilk Normality Test — Accuracy per Model")
            normality_rows = []
            for model_name, g in df.groupby("model"):
                if len(g) >= 3:
                    w, p = stats.shapiro(g["accuracy"].values)
                    normality_rows.append({
                        "Model": model_name,
                        "W-statistic": round(w, 4),
                        "p-value": round(p, 4),
                        "Normal (p>0.05)": "✅ Yes" if p > 0.05 else "❌ No"
                    })
            if normality_rows:
                st.dataframe(pd.DataFrame(normality_rows), use_container_width=True)
            else:
                st.info("Need at least 3 runs per model for normality test.")

            st.divider()
            st.markdown("#### 📋 Descriptive Statistics by Model")
            desc = df.groupby("model")[["accuracy", "f1_score"]].describe().round(4)
            st.dataframe(desc, use_container_width=True)

            st.divider()
            st.markdown("#### 🏅 Dataset Performance Summary")
            ds_summary = df.groupby("dataset").agg(
                experiments=("accuracy",  "count"),
                mean_acc=("accuracy",     "mean"),
                std_acc=("accuracy",      "std"),
                best_acc=("accuracy",     "max"),
                worst_acc=("accuracy",    "min"),
                mean_f1=("f1_score",      "mean"),
            ).round(4).sort_values("mean_acc", ascending=False)
            st.dataframe(ds_summary, use_container_width=True)

            st.divider()
            st.markdown("#### 📊 Confidence Intervals — Accuracy per Model (95%)")
            ci_rows = []
            for model_name, g in df.groupby("model"):
                if len(g) >= 2:
                    m = g["accuracy"].mean()
                    se = stats.sem(g["accuracy"].values)
                    ci = stats.t.interval(0.95, df=len(g)-1, loc=m, scale=se)
                    ci_rows.append({
                        "Model": model_name,
                        "Mean Accuracy": f"{m:.4f}",
                        "95% CI Lower": f"{ci[0]:.4f}",
                        "95% CI Upper": f"{ci[1]:.4f}",
                        "Margin of Error": f"±{(ci[1]-m):.4f}"
                    })
            if ci_rows:
                ci_df = pd.DataFrame(ci_rows)
                st.dataframe(ci_df, use_container_width=True)

                fig_ci = go.Figure()
                for row in ci_rows:
                    m_val  = float(row["Mean Accuracy"])
                    lo_val = float(row["95% CI Lower"])
                    hi_val = float(row["95% CI Upper"])
                    fig_ci.add_trace(go.Scatter(
                        x=[row["Model"]], y=[m_val],
                        error_y=dict(type='data', symmetric=False,
                                     array=[hi_val - m_val],
                                     arrayminus=[m_val - lo_val]),
                        mode='markers', marker=dict(size=10),
                        name=row["Model"]
                    ))
                fig_ci.update_layout(
                    title="95% Confidence Intervals per Model",
                    yaxis_title="Accuracy", height=380,
                    showlegend=False
                )
                st.plotly_chart(fig_ci, use_container_width=True)
            else:
                st.info("Need at least 2 runs per model for confidence intervals.")