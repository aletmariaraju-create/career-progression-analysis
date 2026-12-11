"""
Streamlit dashboard - Career Progression & Promotion Gap Analysis
Run locally:   streamlit run app.py
"""
import pandas as pd
import plotly.express as px
import streamlit as st

from src.pipeline import run_pipeline

st.set_page_config(page_title="Career Progression Intelligence | Palo Alto Networks",
                   page_icon="📈", layout="wide")


@st.cache_data(show_spinner="Running analysis pipeline...")
def load():
    df, info = run_pipeline("data/Palo_Alto_Networks.csv")
    return df, info["descriptions"], info["attrition_cv_auc"]


df, DESCRIPTIONS, AUC = load()
CLUSTER_ORDER = ["Early-Career Explorers", "New Joiners (Ramp-Up)", "Steady Mid-Career Progressors",
                 "Stable Long-Term Contributors", "Promotion-Stalled", "High-Risk Stagnation"]
LEVEL_COLORS = {"Low": "#2e9e5b", "Medium": "#f0a30a", "High": "#d64545"}

# ----------------------------- Sidebar filters -----------------------------
st.sidebar.title("Filters")
depts = st.sidebar.multiselect("Department", sorted(df.Department.unique()), default=sorted(df.Department.unique()))
roles_avail = sorted(df[df.Department.isin(depts)].JobRole.unique())
roles = st.sidebar.multiselect("Job role", roles_avail, default=roles_avail)
stages = st.sidebar.multiselect("Career stage (total experience)", list(df.CareerStage.cat.categories),
                                default=list(df.CareerStage.cat.categories))
threshold = st.sidebar.slider("Promotion gap threshold (score)", 0, 100, 70,
                              help="Employees at or above this Promotion Gap Score are treated as 'high gap'.")
status = st.sidebar.radio("Employee status", ["All", "Current employees only", "Left company only"])

f = df[df.Department.isin(depts) & df.JobRole.isin(roles) & df.CareerStage.isin(stages)]
if status == "Current employees only":
    f = f[f.Attrition == 0]
elif status == "Left company only":
    f = f[f.Attrition == 1]
f = f.copy()
f["AboveThreshold"] = f.PromotionGapScore >= threshold

st.title("📈 Career Progression & Promotion Gap Intelligence")
st.caption("Palo Alto Networks | Explains *why* employees may disengage by uncovering promotion gaps and career stagnation.")

if f.empty:
    st.warning("No employees match the selected filters.")
    st.stop()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Employees in view", f"{len(f):,}")
k2.metric("Above gap threshold", f"{f.AboveThreshold.sum():,}", f"{f.AboveThreshold.mean():.0%} of view", delta_color="off")
k3.metric("Avg yrs since promotion", f"{f.YearsSinceLastPromotion.mean():.1f}")
k4.metric("Retention opportunities", f"{int(f.RetentionOpportunity.sum()):,}")
k5.metric("Observed attrition", f"{f.Attrition.mean():.1%}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["🧭 Career Path Clustering", "⏱ Promotion Gap Monitor",
                                         "🎯 Retention Opportunity Panel", "👔 Managerial Insights", "ℹ️ Method & KPIs"])

# ----------------------------- Tab 1 -----------------------------
with tab1:
    c1, c2 = st.columns([1, 1])
    cnt = f.ClusterLabel.value_counts().reindex(CLUSTER_ORDER).dropna().reset_index()
    cnt.columns = ["Cluster", "Employees"]
    c1.plotly_chart(px.bar(cnt, x="Employees", y="Cluster", orientation="h", title="Cluster distribution",
                           color="Cluster"), width="stretch")
    summ = f.groupby("ClusterLabel").agg(
        Employees=("EmployeeID", "size"), AvgYearsAtCompany=("YearsAtCompany", "mean"),
        AvgYearsSincePromotion=("YearsSinceLastPromotion", "mean"), AvgTrainingLastYear=("TrainingTimesLastYear", "mean"),
        ManagerStability=("ManagerStabilityIndicator", "mean"), AvgGapScore=("PromotionGapScore", "mean"),
        AttritionRate=("Attrition", "mean")).reindex(CLUSTER_ORDER).dropna().round(2)
    c2.plotly_chart(px.scatter(f, x="YearsAtCompany", y="YearsSinceLastPromotion", color="ClusterLabel",
                               category_orders={"ClusterLabel": CLUSTER_ORDER}, opacity=0.6,
                               title="Tenure vs. years since promotion"), width="stretch")
    st.subheader("Career pattern summaries")
    st.dataframe(summ, width="stretch")

    st.subheader("Cluster explorer")
    pick = st.selectbox("Choose a cluster", [c for c in CLUSTER_ORDER if c in set(f.ClusterLabel)])
    st.info(DESCRIPTIONS[pick])
    sub = f[f.ClusterLabel == pick]
    st.write(f"**{len(sub)} employees** | top roles: " + ", ".join(f"{k} ({v})" for k, v in sub.JobRole.value_counts().head(3).items()))
    st.dataframe(sub[["EmployeeID", "Department", "JobRole", "JobLevel", "YearsAtCompany", "YearsInCurrentRole",
                      "YearsSinceLastPromotion", "TrainingTimesLastYear", "PromotionGapScore", "PromotionGapLevel"]]
                 .round(2), width="stretch", hide_index=True)

# ----------------------------- Tab 2 -----------------------------
with tab2:
    c1, c2 = st.columns(2)
    lv = f.PromotionGapLevel.value_counts().reindex(["Low", "Medium", "High"]).reset_index()
    lv.columns = ["Level", "Employees"]
    c1.plotly_chart(px.bar(lv, x="Level", y="Employees", color="Level", color_discrete_map=LEVEL_COLORS,
                           title="Promotion Gap Score levels"), width="stretch")
    role = f.groupby("JobRole").agg(AvgGapScore=("PromotionGapScore", "mean"),
                                    AvgYearsSincePromotion=("YearsSinceLastPromotion", "mean"),
                                    ShareAboveThreshold=("AboveThreshold", "mean")).sort_values("AvgGapScore")
    c2.plotly_chart(px.bar(role.reset_index(), x="AvgGapScore", y="JobRole", orientation="h",
                           title="Role-level stagnation (avg gap score)"), width="stretch")
    st.subheader(f"High-gap employees (score ≥ {threshold})")
    hi = f[f.AboveThreshold].sort_values("PromotionGapScore", ascending=False)
    st.dataframe(hi[["EmployeeID", "Department", "JobRole", "JobLevel", "ClusterLabel", "YearsAtCompany",
                     "YearsSinceLastPromotion", "PromotionGapRatio", "RoleStagnationIndex", "PromotionGapScore",
                     "PromotionGapLevel"]].round(2), width="stretch", hide_index=True)
    st.download_button("Download high-gap list (CSV)", hi.to_csv(index=False).encode(), "high_gap_employees.csv")

# ----------------------------- Tab 3 -----------------------------
with tab3:
    st.markdown("**Retention opportunity** = current employee, *not disengaged*, *not high attrition risk* "
                "(traditional model), but with a **High Promotion Gap Score**.")
    ro = f[f.RetentionOpportunity].sort_values("RetentionOpportunityIndex", ascending=False)
    if ro.empty:
        st.info("No retention opportunities for the current filters (try 'All' or 'Current employees only').")
    else:
        c1, c2 = st.columns(2)
        pr = ro.Priority.value_counts().reindex(["High priority", "Medium priority", "Monitor"]).dropna().reset_index()
        pr.columns = ["Priority", "Employees"]
        c1.plotly_chart(px.bar(pr, x="Priority", y="Employees", color="Priority", title="Intervention priority"),
                        width="stretch")
        acts = ro.SuggestedActions.str.split("; ").explode().value_counts().reset_index()
        acts.columns = ["Action", "Employees"]
        c2.plotly_chart(px.bar(acts, x="Employees", y="Action", orientation="h", title="Suggested actions"),
                        width="stretch")
        pf = st.multiselect("Priority filter", ["High priority", "Medium priority", "Monitor"],
                            default=["High priority", "Medium priority", "Monitor"])
        show = ro[ro.Priority.isin(pf)]
        st.dataframe(show[["EmployeeID", "Department", "JobRole", "ClusterLabel", "YearsSinceLastPromotion",
                           "PromotionGapScore", "AttritionRiskProb", "TrainingNeed", "RetentionOpportunityIndex",
                           "Priority", "SuggestedActions"]].round(2), width="stretch", hide_index=True)
        st.download_button("Download retention list (CSV)", show.to_csv(index=False).encode(), "retention_opportunities.csv")
    st.subheader("Training Need Indicator")
    tn = f.TrainingNeed.value_counts().reindex(["High", "Medium", "Low"]).reset_index()
    tn.columns = ["Need", "Employees"]
    st.plotly_chart(px.bar(tn, x="Need", y="Employees", color="Need", color_discrete_map=LEVEL_COLORS), width="stretch")

# ----------------------------- Tab 4 -----------------------------
with tab4:
    c1, c2 = st.columns(2)
    mt = f.groupby("YearsWithCurrManager").agg(AvgYearsSincePromotion=("YearsSinceLastPromotion", "mean"),
                                               AvgJobLevel=("JobLevel", "mean"), Employees=("EmployeeID", "size")).reset_index()
    c1.plotly_chart(px.line(mt, x="YearsWithCurrManager", y="AvgYearsSincePromotion", markers=True,
                            title="Manager tenure vs. years since promotion"), width="stretch")
    mb = f.groupby("ManagerStabilityBand", observed=True).agg(Employees=("EmployeeID", "size"),
                                                              AvgGapScore=("PromotionGapScore", "mean"),
                                                              AttritionRate=("Attrition", "mean")).reset_index()
    c2.plotly_chart(px.bar(mb, x="ManagerStabilityBand", y="AttritionRate", title="Attrition by manager stability",
                           text_auto=".1%"), width="stretch")
    st.subheader("Team-level stagnation signals (Department × Job Role)")
    team = f.groupby(["Department", "JobRole"]).agg(
        Employees=("EmployeeID", "size"), AvgYearsSincePromotion=("YearsSinceLastPromotion", "mean"),
        AvgManagerYears=("YearsWithCurrManager", "mean"), ShareHighGap=("PromotionGapLevel", lambda s: (s == "High").mean()),
        AvgGapScore=("PromotionGapScore", "mean")).round(2).sort_values("ShareHighGap", ascending=False).reset_index()
    st.dataframe(team, width="stretch", hide_index=True)
    st.caption("The dataset has no manager ID, so 'team' is approximated by department and job role.")

# ----------------------------- Tab 5 -----------------------------
with tab5:
    st.markdown(f"""
**Pipeline:** feature engineering → outlier flagging → scaling/encoding → K-Means (k=6, primary) + Ward hierarchical (validation)
→ cluster labelling → Promotion Gap Score → Retention Opportunity.

**Derived metrics:** Promotion Gap Ratio = YearsSinceLastPromotion / YearsAtCompany · Role Stagnation Index = YearsInCurrentRole / YearsAtCompany ·
Training Intensity = TrainingTimesLastYear / YearsAtCompany · Manager Stability = YearsWithCurrManager / YearsAtCompany.

**Promotion Gap Score (0-100):** 35% gap ratio + 25% years since promotion + 20% role stagnation + 20% cluster stagnation weight (percentile based).
Low < 40 · Medium 40-69 · High ≥ 70.

**Attrition risk:** logistic regression with no career-tenure features (5-fold CV ROC-AUC = {AUC:.2f}); *High* = top 25% predicted risk.
**Disengaged:** average of job, environment, relationship satisfaction and job involvement ≤ 2.
""")
    st.subheader("Cluster definitions")
    for name in CLUSTER_ORDER:
        st.markdown(f"**{name}**: {DESCRIPTIONS[name]}")
    st.subheader("KPI summary (current filter)")
    st.dataframe(pd.DataFrame({
        "KPI": ["Career Cluster", "Promotion Gap Score", "Retention Opportunity Index", "Training Need Indicator", "Manager Stability Impact"],
        "Value in view": [str(f.ClusterLabel.nunique()), f"{f.PromotionGapScore.mean():.1f} avg",
                          f"{f.RetentionOpportunityIndex.mean():.1f} avg" if f.RetentionOpportunity.any() else "n/a",
                          f"{(f.TrainingNeed == 'High').sum()} high-need employees",
                          f"Unstable-manager attrition {f[f.ManagerStabilityBand == 'Unstable (<40%)'].Attrition.mean():.1%}"]}),
        hide_index=True, width="stretch")
