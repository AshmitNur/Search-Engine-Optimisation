# Model Training

This module handles the training of the Learning-to-Rank model using XGBoost.

## Model
We use `XGBRanker` with the `rank:ndcg` objective function.

## Usage
Run the training script:
```bash
python src/model/train_model.py
```
This will:
1. Load processed data.
2. Group data by query/session for ranking.
3. Train the model.
4. Output evaluation metrics (NDCG).
5. Save the trained model to `models/xgb_ranker.model`.

## Metrics
The primary metric for evaluation is **NDCG@10** (Normalized Discounted Cumulative Gain).
