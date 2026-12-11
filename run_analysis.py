"""
run_analysis.py - run the whole project from the command line:

    python run_analysis.py

Creates:  outputs/employee_scores.csv, outputs/retention_opportunities.csv,
          outputs/cluster_profiles.csv, outputs/k_selection.csv,
          outputs/summary.json and all charts in outputs/figures/
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.clustering import K_FINAL, evaluate_k_range, fit_hierarchical
from src.pipeline import run_pipeline
from src.preprocessing import CLUSTER_FEATURES

OUT, FIG = "outputs", "outputs/figures"
os.makedirs(FIG, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")


def save(name):
    plt.tight_layout()
    plt.savefig(f"{FIG}/{name}.png", dpi=150)
    plt.close()


def main():
    df, info = run_pipeline()
    X = info["X_train"]
    order = ["Early-Career Explorers", "New Joiners (Ramp-Up)", "Steady Mid-Career Progressors",
             "Stable Long-Term Contributors", "Promotion-Stalled", "High-Risk Stagnation"]

    # ---------------- EDA ----------------
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    sns.histplot(df["YearsSinceLastPromotion"], bins=16, ax=ax[0], color="#2a6fdb")
    ax[0].set_title("Years since last promotion")
    sns.histplot(df["YearsAtCompany"], bins=20, ax=ax[1], color="#2a6fdb")
    ax[1].set_title("Years at company")
    sns.histplot(df["PromotionGapRatio"], bins=20, ax=ax[2], color="#2a6fdb")
    ax[2].set_title("Promotion Gap Ratio")
    save("01_eda_distributions")

    plt.figure(figsize=(7, 4))
    att = df.groupby("JobLevel")["YearsSinceLastPromotion"].mean()
    sns.barplot(x=att.index, y=att.values, color="#2a6fdb")
    plt.title("Average years since last promotion by job level")
    plt.xlabel("Job level"); plt.ylabel("Years")
    save("02_gap_by_joblevel")

    corr_cols = ["PromotionGapRatio", "RoleStagnationIndex", "TrainingIntensityScore",
                 "ManagerStabilityIndicator", "YearsSinceLastPromotion", "YearsAtCompany",
                 "JobLevel", "MonthlyIncome", "JobSatisfaction", "Attrition"]
    plt.figure(figsize=(9, 7))
    sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0)
    plt.title("Correlation of career metrics")
    save("03_correlation_heatmap")

    # ---------------- k selection + hierarchical validation ----------------
    ks = evaluate_k_range(X)
    ks.to_csv(f"{OUT}/k_selection.csv", index=False)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(ks.k, ks.inertia, "o-"); ax[0].set_title("Elbow (inertia)"); ax[0].set_xlabel("k")
    ax[1].plot(ks.k, ks.silhouette_kmeans, "o-", label="K-Means")
    ax[1].plot(ks.k, ks.silhouette_hier, "s--", label="Hierarchical")
    ax[1].set_title("Silhouette score"); ax[1].set_xlabel("k"); ax[1].legend()
    ax[2].plot(ks.k, ks.ARI_kmeans_vs_hier, "o-", color="green")
    ax[2].set_title("Agreement K-Means vs Hierarchical (ARI)"); ax[2].set_xlabel("k")
    for a in ax: a.axvline(K_FINAL, color="red", ls=":")
    save("04_k_selection")

    hc_labels, Z = fit_hierarchical(X, K_FINAL)
    km_labels = info["kmeans"].labels_
    ari = adjusted_rand_score(km_labels, hc_labels)
    sil = silhouette_score(X, km_labels)
    plt.figure(figsize=(11, 5))
    dendrogram(Z, truncate_mode="lastp", p=24, no_labels=True, color_threshold=0)
    plt.title("Hierarchical clustering (Ward) - truncated dendrogram")
    plt.ylabel("Distance")
    save("05_dendrogram")

    # ---------------- cluster results ----------------
    pca = PCA(2, random_state=42).fit(X)
    P = pca.transform(X)
    tmp = df.loc[info["train_index"]].copy()
    tmp["PC1"], tmp["PC2"] = P[:, 0], P[:, 1]
    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=tmp, x="PC1", y="PC2", hue="ClusterLabel", hue_order=order, palette="tab10", s=22)
    plt.title(f"Career clusters in PCA space ({pca.explained_variance_ratio_.sum():.0%} variance explained)")
    plt.legend(fontsize=8, loc="best")
    save("06_cluster_pca")

    cnt = df["ClusterLabel"].value_counts().reindex(order)
    plt.figure(figsize=(9, 4))
    sns.barplot(y=cnt.index, x=cnt.values, color="#2a6fdb")
    plt.title("Employees per career cluster"); plt.xlabel("Employees")
    save("07_cluster_sizes")

    prof = df.groupby("ClusterLabel")[CLUSTER_FEATURES + ["TotalWorkingYears", "TrainingTimesLastYear",
                                                         "Attrition", "PromotionGapScore", "MonthlyIncome"]].mean().reindex(order)
    prof.insert(0, "Employees", cnt)
    prof.round(3).to_csv(f"{OUT}/cluster_profiles.csv")
    z = (prof[CLUSTER_FEATURES] - prof[CLUSTER_FEATURES].mean()) / prof[CLUSTER_FEATURES].std()
    plt.figure(figsize=(11, 4.5))
    sns.heatmap(z, annot=prof[CLUSTER_FEATURES].round(2), fmt="", cmap="RdBu_r", center=0, cbar_kws={"label": "z-score"})
    plt.title("Cluster profile heatmap (cell = real average, colour = relative level)")
    save("08_cluster_heatmap")

    # ---------------- promotion gap ----------------
    plt.figure(figsize=(8, 4))
    lv = df["PromotionGapLevel"].value_counts().reindex(["Low", "Medium", "High"])
    sns.barplot(x=lv.index, y=lv.values, palette=["#2e9e5b", "#f0a30a", "#d64545"], hue=lv.index, legend=False)
    plt.title("Promotion Gap Score distribution"); plt.ylabel("Employees")
    save("09_gap_levels")

    role = df.groupby("JobRole").agg(avg_gap=("PromotionGapScore", "mean")).sort_values("avg_gap")
    plt.figure(figsize=(8, 5))
    sns.barplot(y=role.index, x=role.avg_gap, color="#d64545")
    plt.title("Average Promotion Gap Score by job role"); plt.xlabel("Score (0-100)")
    save("10_gap_by_role")

    # validity check: attrition by gap level among employees with >=3 years tenure
    ten = df[df["YearsAtCompany"] >= 3]
    val = ten.groupby("PromotionGapLevel", observed=True)["Attrition"].agg(["mean", "size"]).reindex(["Low", "Medium", "High"])
    plt.figure(figsize=(7, 4))
    sns.barplot(x=val.index, y=val["mean"] * 100, palette=["#2e9e5b", "#f0a30a", "#d64545"], hue=val.index, legend=False)
    plt.title("Attrition rate by gap level (employees with 3+ years tenure)"); plt.ylabel("Attrition %")
    save("11_validation_attrition_by_gap")

    att_cl = df.groupby("ClusterLabel")["Attrition"].mean().reindex(order) * 100
    plt.figure(figsize=(9, 4))
    sns.barplot(y=att_cl.index, x=att_cl.values, color="#6b5bd6")
    plt.title("Observed attrition rate by career cluster"); plt.xlabel("Attrition %")
    save("12_attrition_by_cluster")

    # ---------------- retention + manager ----------------
    ro = df[df["RetentionOpportunity"]].sort_values("RetentionOpportunityIndex", ascending=False)
    plt.figure(figsize=(9, 4))
    c = ro["ClusterLabel"].value_counts()
    sns.barplot(y=c.index, x=c.values, color="#2a6fdb")
    plt.title(f"Retention opportunities by cluster (n={len(ro)})"); plt.xlabel("Employees")
    save("13_retention_by_cluster")

    mg = df.groupby("ManagerStabilityBand", observed=True).agg(
        employees=("Attrition", "size"), avg_gap=("PromotionGapScore", "mean"),
        avg_yslp=("YearsSinceLastPromotion", "mean"), attrition=("Attrition", "mean"))
    plt.figure(figsize=(7, 4))
    sns.barplot(x=mg.index, y=mg.attrition * 100, color="#6b5bd6")
    plt.title("Attrition rate by manager stability"); plt.ylabel("Attrition %"); plt.xlabel("")
    save("14_manager_stability")

    # ---------------- save tables + summary ----------------
    df.drop(columns=[], errors="ignore").to_csv(f"{OUT}/employee_scores.csv", index=False)
    keep = ["EmployeeID", "Department", "JobRole", "JobLevel", "ClusterLabel", "YearsAtCompany",
            "YearsSinceLastPromotion", "PromotionGapScore", "PromotionGapLevel", "AttritionRiskProb",
            "TrainingNeed", "RetentionOpportunityIndex", "Priority", "SuggestedActions"]
    ro[keep].round(2).to_csv(f"{OUT}/retention_opportunities.csv", index=False)

    summary = {
        "employees": int(len(df)), "current_employees": int((df.Attrition == 0).sum()),
        "attrition_rate": round(float(df.Attrition.mean()), 4),
        "extreme_outliers_flagged": int(df.ExtremeOutlier.sum()),
        "k": K_FINAL, "silhouette_kmeans": round(float(sil), 3), "ARI_kmeans_vs_hier": round(float(ari), 3),
        "attrition_model_cv_auc": round(float(info["attrition_cv_auc"]), 3),
        "gap_levels": df.PromotionGapLevel.value_counts().to_dict(),
        "disengaged": int(df.Disengaged.sum()),
        "retention_opportunities": int(len(ro)),
        "priority_counts": ro["Priority"].value_counts().to_dict(),
        "validation_attrition_3plus_years": {k: round(float(v), 4) for k, v in val["mean"].items()},
        "attrition_by_manager_stability": {str(k): round(float(v), 4) for k, v in mg["attrition"].items()},
        "training_need": df.TrainingNeed.value_counts().to_dict(),
    }
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
