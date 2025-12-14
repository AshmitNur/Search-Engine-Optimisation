import lightgbm as lgb
import numpy as np
import os
import argparse
import sys

# Add src root to sys path to allow relative imports if running as script
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(current_dir)
root_dir = os.path.dirname(src_dir)
sys.path.append(src_dir)

# Now we can import from src
try:
    from src.data_loader import load_mslr_data, get_group_sizes
except ImportError:
    # If running from root as module
    from data_loader import load_mslr_data, get_group_sizes

MODELS_DIR = os.path.join(root_dir, 'models')

def ensure_models_dir():
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)

def train(fold_dir, output_model_name='lgb_ranker.txt', limit=None):
    ensure_models_dir()
    
    print(f"Loading data from {fold_dir}...")
    
    # Load Validation first to check if paths exist
    val_path = os.path.join(fold_dir, 'vali.txt')
    if not os.path.exists(val_path):
        print(f"Validation file not found at {val_path}")
        return

    print("Loading Validation...")
    X_val, y_val, qids_val = load_mslr_data(val_path, limit=limit)
    group_val = get_group_sizes(qids_val)
    
    # Load Train
    train_path = os.path.join(fold_dir, 'train.txt')
    if not os.path.exists(train_path):
        print(f"Train file not found at {train_path}")
        return

    print("Loading Train...")
    X_train, y_train, qids_train = load_mslr_data(train_path, limit=limit)
    group_train = get_group_sizes(qids_train)
    
    # Load Test
    test_path = os.path.join(fold_dir, 'test.txt')
    test_data = None
    if os.path.exists(test_path):
        print("Loading Test...")
        X_test, y_test, qids_test = load_mslr_data(test_path, limit=limit)
        group_test = get_group_sizes(qids_test)
        test_data = lgb.Dataset(X_test, label=y_test, group=group_test, reference=None) 
    else:
        print("Test file not found, skipping test evaluation.")

    train_data = lgb.Dataset(X_train, label=y_train, group=group_train)
    valid_data = lgb.Dataset(X_val, label=y_val, group=group_val, reference=train_data)
    
    valid_sets = [valid_data]
    valid_names = ['valid']
    if test_data:
        valid_sets.append(test_data)
        valid_names.append('test')

    params = {
        'objective': 'lambdarank',
        'metric': 'ndcg',
        'ndcg_eval_at': [1, 3, 5, 10],
        'boosting_type': 'gbdt',
        'learning_rate': 0.1,
        'num_leaves': 31,
        'min_data_in_leaf': 20,
        'verbose': 0, # Less noise
        'force_col_wise': True,
        'random_state': 42
    }
    
    print("Starting training...")
    # Use callbacks for early stopping and logging
    callbacks = [
        lgb.early_stopping(stopping_rounds=10),
        lgb.log_evaluation(period=10)
    ]

    gbm = lgb.train(
        params,
        train_data,
        num_boost_round=100,
        valid_sets=valid_sets,
        valid_names=valid_names,
        callbacks=callbacks
    )
    
    output_path = os.path.join(MODELS_DIR, output_model_name)
    print(f"Saving model to {output_path}")
    gbm.save_model(output_path)
    
    # Feature importance
    importance = gbm.feature_importance(importance_type='gain')
    print("\nTop 10 features by gain:")
    top_n = np.argsort(importance)[::-1][:10]
    for idx in top_n:
        print(f"Feature {idx+1}: {importance[idx]:.4f}") # MSLR features are 1-based conceptually

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    # Determine default path
    default_fold = os.path.join(root_dir, 'MSLR-WEB10K', 'Fold1')
    
    parser.add_argument('--fold_dir', type=str, default=default_fold, help='Path to Fold directory')
    parser.add_argument('--model_name', type=str, default='lgb_ranker.txt', help='Output model filename')
    parser.add_argument('--limit', type=int, default=None, help='Limit number of lines to load for testing')
    args = parser.parse_args()
    
    if not os.path.exists(args.fold_dir):
        print(f"Error: Directory {args.fold_dir} does not exist. Please check the path or dataset.")
        sys.exit(1)
        
    train(args.fold_dir, args.model_name, limit=args.limit)
