# League of Legends Win Probability Models

Predicts the blue team's chance of winning a ranked game from the state of the game at 14 minutes, using XGBoost, LightGBM and CatBoost.

## Background

These three models expand on our CSE02 (Machine Learning) final project, [Predicting Victory from Early-Game Performance](https://github.com/eienbshiro/rf-analysis-lol-t1-24-25), a Random Forest analysis of 345 T1 professional matches from 2024-2025. That project also looked at the game at 14 minutes. This one moves to ranked games, with a much larger dataset and gradient boosting models.

## Data

- 58,284 ranked Solo/Duo games from the SEA server, December 2023 to December 2025, collected with a Python pipeline on the Riot Games API, which rebuilds each player's 14-minute stats from the match timelines
- For each of the 10 players: kills, deaths, assists, creep score, gold, XP, level and champion
- No player names or IDs are included

## Method

- 170 features, including per-role differences, team and bot-duo totals, kill participation, lane matchups and bot-lane duos
- Split by date: 70% training, 15% validation, 15% testing
- Tuned with Optuna (100 trials, time-series cross-validation)
- Probabilities calibrated with isotonic regression on the validation set

## Results

Test set: the newest 8,743 games. Calibrated models:

| Model | ROC AUC | Accuracy | Log loss | Brier score |
|---|---|---|---|---|
| Always the training win rate | 0.500 | 49.55% | 0.696 | 0.251 |
| XGBoost | 0.822 | 74.02% | 0.516 | 0.173 |
| LightGBM | 0.822 | 74.22% | 0.516 | 0.173 |
| CatBoost | 0.820 | 74.17% | 0.518 | 0.1735 |

All three models perform about the same: ROC AUC is within 0.002 and accuracy within 0.2 points, so the choice between them matters little. CatBoost (depth 4, 784 trees, best of 100 Optuna trials) is slightly behind on ROC AUC and log loss.

## Run it

**Google Colab:** open `lol_xgb_wp_ref.ipynb`, `lol_lgbm_wp_ref.ipynb` or `lol_cb_wp_ref.ipynb`, run all cells, and upload `final_merged_sorted_dataset.csv.gz` when asked. A full tuning run takes hours; lower `N_TRIALS` for a quick try.

**Locally:** `pip install -r requirements.txt`, then open either notebook with Jupyter.

## Files

| File | Contents |
|---|---|
| `lol_xgb_wp_ref.ipynb`, `lol_lgbm_wp_ref.ipynb`, `lol_cb_wp_ref.ipynb` | Training, evaluation and sample predictions |
| `xgb_winprob.json`, `lightgbm_winprob.txt`, `catboost_winprob.cbm` | Trained models |
| `*_preprocessing.joblib` | Categories, threshold and calibrator for each model |
| `final_merged_sorted_dataset.csv.gz` | Dataset |
| `data_collection/` | Notebooks that built the dataset (needs your own Riot API key) |

## Limitations

- Games that ended before 14 minutes are not included
- Players were found by starting from a few accounts, so this is not a random sample of the server
- Many champion matchups are too rare to learn and are grouped together
- Patch and player rank are not used as features

This project isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. League of Legends and Riot Games are trademarks or registered trademarks of Riot Games, Inc.
