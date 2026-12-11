"""Builds notebooks/01_EDA_and_Modeling.ipynb (run once; then executed with nbconvert)."""
import nbformat as nbf
nb = nbf.v4.new_notebook()
M = lambda t: nbf.v4.new_markdown_cell(t)
C = lambda t: nbf.v4.new_code_cell(t)
nb.cells = [
M("# Career Progression & Promotion Gap Analysis - Palo Alto Networks\nEDA, feature engineering, career clustering, promotion-gap scoring and retention opportunities."),
C("import os, warnings\nwarnings.filterwarnings('ignore')\nos.chdir('..') if os.path.basename(os.getcwd())=='notebooks' else None\nimport pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns\nsns.set_theme(style='whitegrid')\nfrom src.features import load_data, add_career_features\nfrom src.preprocessing import flag_outliers, build_cluster_matrix, CLUSTER_FEATURES\nfrom src.clustering import evaluate_k_range, fit_kmeans, fit_hierarchical, K_FINAL\nfrom src.pipeline import run_pipeline\nfrom sklearn.metrics import adjusted_rand_score, silhouette_score"),
M("## 1. Load data and basic quality checks"),
C("raw = load_data()\nprint(raw.shape)\nprint('Missing values:', raw.isna().sum().sum(), '| Duplicates:', raw.duplicated().sum())\nprint('Attrition rate:', round(raw.Attrition.mean(),3))\nraw.describe().T.round(2)"),
M("## 2. Exploratory analysis"),
C("fig, ax = plt.subplots(1,3, figsize=(15,4))\nfor a,c in zip(ax,['YearsSinceLastPromotion','YearsAtCompany','YearsInCurrentRole']):\n    sns.histplot(raw[c], bins=16, ax=a); a.set_title(c)\nplt.tight_layout()"),
C("print('Zero-tenure employees (new joiners):', (raw.YearsAtCompany==0).sum())\nprint(raw.groupby('JobLevel').YearsSinceLastPromotion.mean().round(2))\nraw.groupby('Department').agg(n=('Age','size'), attrition=('Attrition','mean'), yslp=('YearsSinceLastPromotion','mean')).round(3)"),
M("## 3. Feature engineering\nPromotion Gap Ratio, Role Stagnation Index, Training Intensity Score, Manager Stability Indicator (+ LevelsPerWorkingYear). Zero-tenure rows are handled explicitly in `src/features.py`."),
C("df = add_career_features(raw)\ndf[['PromotionGapRatio','RoleStagnationIndex','TrainingIntensityScore','ManagerStabilityIndicator','LevelsPerWorkingYear']].describe().round(3)"),
M("## 4. Preprocessing: outliers, scaling, encoding\nExtreme late-career cases (Tukey 3xIQR on tenure variables) are excluded from model fitting but still scored."),
C("df['ExtremeOutlier'] = flag_outliers(df)\nprint('Extreme outliers:', df.ExtremeOutlier.sum())\nX, scaler = build_cluster_matrix(df[~df.ExtremeOutlier])\nprint('Scaled matrix:', X.shape)"),
M("## 5. Choosing k and validating with hierarchical clustering"),
C("ks = evaluate_k_range(X)\nks.round(3)"),
C("fig, ax = plt.subplots(1,3, figsize=(15,4))\nax[0].plot(ks.k, ks.inertia,'o-'); ax[0].set_title('Elbow')\nax[1].plot(ks.k, ks.silhouette_kmeans,'o-',label='K-Means'); ax[1].plot(ks.k, ks.silhouette_hier,'s--',label='Hierarchical'); ax[1].legend(); ax[1].set_title('Silhouette')\nax[2].plot(ks.k, ks.ARI_kmeans_vs_hier,'o-',c='green'); ax[2].set_title('ARI K-Means vs Hierarchical')\nfor a in ax: a.axvline(K_FINAL,c='red',ls=':')\nplt.tight_layout()"),
M("**Why k = 6?** Silhouette is similar for k = 3-7 (0.26-0.29), so it cannot decide alone. k = 6 gives the strongest K-Means/Hierarchical agreement (ARI 0.78) and the most business-interpretable segments (it keeps the long-tenure stable group separate from the stagnation group, which k = 5 merges)."),
C("km = fit_kmeans(X, K_FINAL)\nhc_labels, Z = fit_hierarchical(X, K_FINAL)\nprint('Silhouette (K-Means):', round(silhouette_score(X, km.labels_),3))\nprint('ARI K-Means vs Hierarchical:', round(adjusted_rand_score(km.labels_, hc_labels),3))"),
M("## 6. Full pipeline: cluster labels, Promotion Gap Score, retention opportunities"),
C("df, info = run_pipeline()\nprint(info['cluster_names'])\nprint('Attrition model CV ROC-AUC:', round(info['attrition_cv_auc'],3))\norder=['Early-Career Explorers','New Joiners (Ramp-Up)','Steady Mid-Career Progressors','Stable Long-Term Contributors','Promotion-Stalled','High-Risk Stagnation']\nprof = df.groupby('ClusterLabel')[CLUSTER_FEATURES+['TotalWorkingYears','Attrition','PromotionGapScore']].mean().reindex(order)\nprof.insert(0,'Employees', df.ClusterLabel.value_counts().reindex(order))\nprof.round(2)"),
C("plt.figure(figsize=(11,4.5))\nz=(prof[CLUSTER_FEATURES]-prof[CLUSTER_FEATURES].mean())/prof[CLUSTER_FEATURES].std()\nsns.heatmap(z, annot=prof[CLUSTER_FEATURES].round(2), fmt='', cmap='RdBu_r', center=0)\nplt.title('Cluster profiles')"),
M("## 7. Promotion Gap Score and validation against observed attrition"),
C("print(df.PromotionGapLevel.value_counts())\nten = df[df.YearsAtCompany>=3]\nprint('\\nAttrition by gap level (3+ yrs tenure):')\nprint(ten.groupby('PromotionGapLevel', observed=True).Attrition.agg(['mean','size']).round(3))"),
M("**Reading the result:** among employees with 3+ years of tenure, the High-gap group leaves at ~16% versus ~11% for Low/Medium, so the score carries real signal. Over the *whole* population the relationship is weak because early-career and new-joiner clusters have high attrition but low gaps, and long-tenure stagnators (High-Risk Stagnation cluster) mostly have not left yet. They are a *latent* risk, which is exactly the retention-opportunity idea."),
C("df.groupby('ClusterLabel').Attrition.mean().reindex(order).round(3)"),
M("## 8. Retention opportunities\nCurrent employees, not disengaged, not in the top-quartile attrition risk of a traditional model, with a High Promotion Gap Score."),
C("ro = df[df.RetentionOpportunity].sort_values('RetentionOpportunityIndex', ascending=False)\nprint(len(ro), 'retention opportunities;', ro.Priority.value_counts().to_dict())\nro[['EmployeeID','Department','JobRole','ClusterLabel','YearsSinceLastPromotion','PromotionGapScore','RetentionOpportunityIndex','Priority','SuggestedActions']].head(15).round(2)"),
M("## 9. Manager stability and training need"),
C("print(df.groupby('ManagerStabilityBand', observed=True).agg(n=('Attrition','size'), gap=('PromotionGapScore','mean'), attrition=('Attrition','mean')).round(3))\nprint(df.TrainingNeed.value_counts())"),
M("## 10. Limitations\n* Snapshot data (no history): the link between stagnation and *future* attrition cannot be proven, only associated.\n* No manager ID, so team = department x role.\n* Silhouette ~0.26 shows career data is a continuum rather than sharply separated groups; clusters are practical segments, not natural species.\n* The dataset is highly consistent with a public HR benchmark; results should be re-validated on real company data."),
]
nbf.write(nb, "notebooks/01_EDA_and_Modeling.ipynb")
