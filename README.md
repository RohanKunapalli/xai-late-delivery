# Explainable AI for Predicting Late Delivery in E-Commerce Shipping

Code and data for the paper by Rohan Kunapalli, IEEE BigData 2026 High School Symposium (paper SP19216).

## Run it
Open `XAI_Late_Delivery_Full_Study.ipynb` in Google Colab or Jupyter and click Run All.
It runs every analysis in the paper, in order, and draws every table and figure (about 1-2 minutes).

To run it locally:

```bash
pip install -r requirements.txt
```

On macOS, XGBoost and LightGBM also need OpenMP (`brew install libomp`).

## Environment
The notebook was first run on Python 3.12.3. Its saved outputs are the numbers reported in the paper,
so read those outputs if you want the paper's exact values.

`requirements.txt` pins a version set (Python 3.12) that runs the whole notebook end to end.
Every model uses `random_state=42`, but the exact XGBoost-based numbers still shift slightly
with the XGBoost version and the platform. On an Apple Silicon Mac, for example:

| Result | Paper | Rerun range observed |
|---|---|---|
| XGBoost ROC-AUC | 0.740 | 0.739–0.745 (0.743 with the pinned versions) |
| Gender `|SHAP|` t-statistic | −5.23 | −5.58 to −7.83 |
| EBM ROC-AUC | 0.740 | 0.739 |
| LIME stability (mean Jaccard) | 0.37 | 0.37–0.38 |

LightGBM, Logistic Regression, the Decision Tree, the raw-data checks and the EBM shape functions
match the paper exactly.

Every conclusion holds across all of these runs:
- the three main models tie within about 0.006 ROC-AUC;
- discount and weight are the two most important features for SHAP, LIME and the EBM;
- SHAP stays perfectly stable (Jaccard 1.00) while LIME scores about 0.37;
- the gender attribution gap is statistically significant but very small.

## Data
`Train.csv` is the public Kaggle dataset "E-Commerce Shipping Data" by Prachi Gopalani:
https://www.kaggle.com/datasets/prachi13/customer-analytics
