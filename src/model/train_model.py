import pandas as pd
import numpy as np
import xgboost as xgb
import os
import pickle
from sklearn.metrics import ndcg_score

# Configuration
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'data')
PROCESSED_DIR = os.path.join(DATA_DIR, 'processed')
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'models')

def ensure_models_dir():
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)

def load_data():
    print("Loading processed data...")
    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, 'train.csv'))
    val_df = pd.read_csv(os.path.join(PROCESSED_DIR, 'val.csv'))
    test_df = pd.read_csv(os.path.join(PROCESSED_DIR, 'test.csv'))
    return train_df, val_df, test_df

def prepare_data_for_ranking(df):
    # Sort by session_id to ensure groups are contiguous
    df = df.sort_values(by='session_id')
    
    # Define feature columns (exclude IDs, targets, and non-numeric metadata)
    exclude_cols = ['session_id', 'user_id', 'query_id', 'document_id', 'query_text', 'title', 'url', 'topic', 'freshness', 'clicked', 'rank_position', 'dwell_time']
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    X = df[feature_cols]
    y = df['clicked']
    
    # Create groups (number of docs per session)
    groups = df.groupby('session_id').size().to_list()
    
    return X, y, groups, feature_cols

def train_model():
    ensure_models_dir()
    train_df, val_df, test_df = load_data()
    
    print("Preparing data for ranking...")
    X_train, y_train, groups_train, features = prepare_data_for_ranking(train_df)
    X_val, y_val, groups_val, _ = prepare_data_for_ranking(val_df)
    X_test, y_test, groups_test, _ = prepare_data_for_ranking(test_df)
    
    print(f"Training features: {features}")
    
    # Initialize XGBRanker
    # objective='rank:ndcg' or 'rank:pairwise'
    ranker = xgb.XGBRanker(
        objective='rank:ndcg',
        metric='ndcg@10',
        eval_metric='ndcg@10',
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42
    )
    
    print("Training XGBRanker...")
    ranker.fit(
        X_train, y_train,
        group=groups_train,
        eval_set=[(X_val, y_val)],
        eval_group=[groups_val],
        verbose=10
    )
    
    # Save model
    model_path = os.path.join(MODELS_DIR, 'xgb_ranker.json')
    ranker.save_model(model_path)
    print(f"Model saved to {model_path}")
    
    # Save feature names for later use
    with open(os.path.join(MODELS_DIR, 'feature_names.pkl'), 'wb') as f:
        pickle.dump(features, f)
        
    return ranker, X_test, y_test, groups_test

def evaluate_model(model, X_test, y_test, groups_test):
    print("Evaluating on Test Set...")
    
    # Predict scores
    scores = model.predict(X_test)
    
    # We need to calculate NDCG per query/session manually or using sklearn
    # Sklearn ndcg_score requires (n_samples, n_items) format, but our data is flattened.
    # We'll iterate through groups.
    
    ndcg_list = []
    current_idx = 0
    
    for group_size in groups_test:
        # Get true labels and predicted scores for this group
        y_true_group = y_test.iloc[current_idx : current_idx + group_size].values
        y_score_group = scores[current_idx : current_idx + group_size]
        
        # NDCG requires at least one positive label? 
        # Actually sklearn handles all zeros, but let's check.
        # Reshape to (1, n_items)
        if len(y_true_group) > 1: # Can't rank single item
             # If all labels are 0, NDCG is 0 or 1 depending on implementation.
             # If all scores are same, it's random.
             try:
                 score = ndcg_score([y_true_group], [y_score_group], k=10)
                 ndcg_list.append(score)
             except ValueError:
                 pass
        
        current_idx += group_size
        
    avg_ndcg = np.mean(ndcg_list)
    print(f"Test NDCG@10: {avg_ndcg:.4f}")

if __name__ == "__main__":
    model, X_test, y_test, groups_test = train_model()
    evaluate_model(model, X_test, y_test, groups_test)
