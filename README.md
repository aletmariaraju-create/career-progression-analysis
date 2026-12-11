# Career Progression & Promotion Gap Analysis for Retention Optimization
### Palo Alto Networks | Unified Mentor Data Science Project

Attrition models tell you *who* may leave. This project explains *why*, by finding employees stuck in their careers
(long promotion gaps, same role for years, little training, unstable managers) **before** they disengage.

**Live dashboard:** _paste your Streamlit link here_

## Key results (1,470 employees)
| Item | Result |
|---|---|
| Career clusters | 6 (K-Means, silhouette 0.26; hierarchical agreement ARI 0.78) |
| High Promotion Gap | 358 employees (24%) |
| Attrition, High gap vs others (3+ yrs tenure) | 16.1% vs ~11% |
| Retention opportunities | 237 current employees (80 High priority) |
| Traditional attrition model (no career features) | CV ROC-AUC 0.81 |

## Project structure
```
app.py                       Streamlit dashboard (4 modules + method tab)
run_analysis.py              Runs everything, saves tables + charts to outputs/
build_notebook.py            Rebuilds the notebook
requirements.txt
data/Palo_Alto_Networks.csv  Dataset
src/features.py              Promotion Gap Ratio, Role Stagnation, Training Intensity, Manager Stability
src/preprocessing.py         Outliers, scaling, encoding
src/clustering.py            K-Means + hierarchical validation + cluster labels
src/scoring.py               Promotion Gap Score, attrition risk, retention opportunity, actions
src/pipeline.py              End-to-end pipeline
notebooks/01_EDA_and_Modeling.ipynb   EDA and results walkthrough
reports/Research_Paper.(docx|pdf)     Research paper
reports/Executive_Summary.(docx|pdf)  Executive summary
outputs/                     employee_scores.csv, retention_opportunities.csv, cluster_profiles.csv, figures/
```

## Run it (VS Code users: see VSCODE_GUIDE.md)
```bash
pip install -r requirements.txt
python run_analysis.py        # regenerates outputs/
streamlit run app.py          # opens the dashboard
```

## Method (short)
1. **Features:** four required ratios (+ levels per working year). Zero-tenure employees handled explicitly.
2. **Preprocessing:** 19 extreme late-career outliers excluded from fitting (still scored); z-score scaling; one-hot encoding.
3. **Clustering:** K-Means (primary), Ward hierarchical (validation); k = 6.
4. **Promotion Gap Score (0-100):** 35% gap ratio + 25% years since promotion + 20% role stagnation + 20% cluster weight. Low <40, Medium 40-69, High >=70.
5. **Retention opportunity:** current, not disengaged, not top-quartile attrition risk, High gap score. Rule-based suggested actions.

## Limitations
Snapshot data (association, not causation); silhouette 0.26 means clusters are practical segments; no manager ID (team = department x role);
no promotion history so a "fast-track" cluster does not emerge; score weights are expert-set.
