# NBA Draft Scouting Models

**Can college statistics predict which NCAA basketball players get drafted into the NBA?**

A classification project on 53,486 NCAA player-seasons (2013–2023), built for the course *Big Data Management* at Copenhagen Business School (December 2023). The code is published as it was submitted.

## The problem

Fewer than 1% of NCAA players are drafted. That makes accuracy a misleading metric: a model that predicts "not drafted" for everyone scores 99%. The project therefore focuses on precision and recall for the drafted class, and on the trade-off a scouting department faces between missing talent (low recall) and wasting scouting time on false leads (low precision).

![Class distribution](images/class_distribution.png)

## Approach

- **Data:** player statistics, physical attributes and draft results collected from RealGM and merged into one dataset ([`data/`](data)). All statistics are pace-adjusted.
- **Preprocessing:** height converted to inches, median imputation, one-hot encoding of position and class, and removal of one feature from every pair correlated above 0.8 (keeping the one most correlated with the target). This left 30 features.
- **Imbalance:** SMOTE oversampling on the training data only.
- **Models:** a points-only logistic regression baseline, K-Nearest Neighbors, Logistic Regression, Decision Tree and Random Forest, with hyperparameters tuned using `GridSearchCV` and 5-fold cross-validation.

## Results

Test set: 13,372 player-seasons, of which 125 were drafted.

| Model | Precision (drafted) | Recall (drafted) | F1 (drafted) |
|---|---|---|---|
| Baseline (points only) | 0.14 | 0.01 | 0.02 |
| K-Nearest Neighbors | 0.09 | 0.56 | 0.15 |
| Logistic Regression | 0.07 | **0.86** | 0.13 |
| Decision Tree | 0.27 | 0.45 | 0.34 |
| Random Forest | **0.59** | 0.37 | **0.45** |

All models clearly beat the baseline. Logistic Regression catches 86% of drafted players but flags many false positives, which suits a team that cannot afford to miss talent. Random Forest gives the most precise shortlist. Win shares, blocks and steals were among the strongest signals.

![Random Forest feature importance](images/feature_importance_rf.png)

## What I would do differently today

Looking back at this project with more experience, these are the changes I would make:

- **Split by player, not by row.** The data has one row per player per season, so the same player can appear in both training and test data.
- **Evaluate with PR-AUC and tune the decision threshold** instead of relying on the default 0.5 cut-off. That would let a team pick its own point on the precision-recall curve.
- **Try gradient-boosted trees** (XGBoost or LightGBM) with class weights as an alternative to SMOTE.
- **Fix a preprocessing bug:** missing weights are imputed with the median *height* rather than the median weight.

## Running the code

```bash
pip install -r requirements.txt
jupyter notebook nba_draft_scouting_models.ipynb
```

Some grid searches take more than an hour and are commented out. Their best parameters are hard-coded in the notebook.

## Authors

**August Hein** and **Magnus Bjerrum**, Copenhagen Business School, 2023.
