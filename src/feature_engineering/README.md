# Feature Engineering

This module is responsible for transforming raw data (logs, queries, documents) into feature vectors suitable for training Learning-to-Rank models.

## Features Implemented

### Query Features
- `query_length`: Number of words in the query.
- `query_freq`: How often the query appears in the logs.

### Document Features
- `doc_length`: Word count of the document.
- `domain_authority`: Simulated authority score.
- `doc_age_days`: Days since publication.
- `historical_ctr`: Click-through rate of the document across all sessions.

### Interaction Features (Query-Document pairs)
- `title_match`: Number of query terms appearing in the title.
- `tfidf_score`: TF-IDF similarity score between query and document title.

## Usage
Run the `build_features.py` script to generate the training dataset.
```bash
python src/feature_engineering/build_features.py
```
This will output `data/train_data.csv` and `data/test_data.csv`.
