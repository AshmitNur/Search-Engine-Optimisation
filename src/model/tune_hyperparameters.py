"""
Hyperparameter tuning for LightGBM LambdaRank model using Optuna.
This script searches for optimal hyperparameters to maximize NDCG@10.
"""

import lightgbm as lgb
import numpy as np
import os
import sys
import optuna
from optuna.samplers import TPESampler

# Add src root to sys path
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(current_dir)
root_dir = os.path.dirname(src_dir)
sys.path.append(src_dir)

try:
    from src.data_loader import load_mslr_data, get_group_sizes
except ImportError:
    from data_loader import load_mslr_data, get_group_sizes

MODELS_DIR = os.path.join(root_dir, 'models')
FOLD_DIR = os.path.join(root_dir, 'MSLR-WEB10K', 'Fold1')

# Global data holders (loaded once)
train_data = None
valid_data = None
test_data = None

def load_data_once():
    """Load data once and cache it globally."""
    global train_data, valid_data, test_data
    
    if train_data is not None:
        return  # Already loaded
    
    print("Loading data (this happens only once)...")
    
    # Validation
    val_path = os.path.join(FOLD_DIR, 'vali.txt')
    X_val, y_val, qids_val = load_mslr_data(val_path)
    group_val = get_group_sizes(qids_val)
    
    # Train
    train_path = os.path.join(FOLD_DIR, 'train.txt')
    X_train, y_train, qids_train = load_mslr_data(train_path)
    group_train = get_group_sizes(qids_train)
    
    # Test
    test_path = os.path.join(FOLD_DIR, 'test.txt')
    X_test, y_test, qids_test = load_mslr_data(test_path)
    group_test = get_group_sizes(qids_test)
    
    train_data = lgb.Dataset(X_train, label=y_train, group=group_train)
    valid_data = lgb.Dataset(X_val, label=y_val, group=group_val, reference=train_data)
    test_data = (X_test, y_test, group_test)
    
    print("Data loaded successfully!")

def objective(trial):
    """Optuna objective function to maximize NDCG@10."""
    
    load_data_once()
    
    # Hyperparameter search space
    params = {
        'objective': 'lambdarank',
        'metric': 'ndcg',
        'ndcg_eval_at': [10],
        'boosting_type': 'gbdt',
        'verbosity': -1,
        'force_col_wise': True,
        'random_state': 42,
        
        # Tunable parameters
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 15, 127),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 10, 100),
        'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
        'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 1.0),
        'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
        'lambda_l1': trial.suggest_float('lambda_l1', 1e-8, 10.0, log=True),
        'lambda_l2': trial.suggest_float('lambda_l2', 1e-8, 10.0, log=True),
        'min_gain_to_split': trial.suggest_float('min_gain_to_split', 0.0, 1.0),
    }
    
    # Train with early stopping
    callbacks = [
        lgb.early_stopping(stopping_rounds=20, verbose=False),
    ]
    
    try:
        gbm = lgb.train(
            params,
            train_data,
            num_boost_round=300,
            valid_sets=[valid_data],
            valid_names=['valid'],
            callbacks=callbacks
        )
        
        # Get best NDCG@10 from validation
        best_score = gbm.best_score['valid']['ndcg@10']
        
        # Store best iteration for reference
        trial.set_user_attr('best_iteration', gbm.best_iteration)
        
        return best_score
        
    except Exception as e:
        print(f"Trial failed: {e}")
        return 0.0

def run_tuning(n_trials=50):
    """Run hyperparameter tuning with Optuna."""
    
    print(f"\n{'='*60}")
    print("HYPERPARAMETER TUNING WITH OPTUNA")
    print(f"{'='*60}")
    print(f"Number of trials: {n_trials}")
    print(f"Objective: Maximize NDCG@10")
    print(f"{'='*60}\n")
    
    # Create study with TPE sampler
    sampler = TPESampler(seed=42)
    study = optuna.create_study(
        direction='maximize',
        sampler=sampler,
        study_name='lgb_lambdarank_tuning'
    )
    
    # Run optimization
    study.optimize(
        objective,
        n_trials=n_trials,
        show_progress_bar=True,
        gc_after_trial=True
    )
    
    # Results
    print(f"\n{'='*60}")
    print("TUNING RESULTS")
    print(f"{'='*60}")
    print(f"Best NDCG@10: {study.best_value:.6f}")
    print(f"Best trial: #{study.best_trial.number}")
    print(f"Best iteration: {study.best_trial.user_attrs.get('best_iteration', 'N/A')}")
    print(f"\nBest hyperparameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    
    return study

def train_best_model(study):
    """Train final model with best hyperparameters and save it."""
    
    print(f"\n{'='*60}")
    print("TRAINING FINAL MODEL WITH BEST PARAMETERS")
    print(f"{'='*60}\n")
    
    load_data_once()
    
    best_params = study.best_params.copy()
    best_params.update({
        'objective': 'lambdarank',
        'metric': 'ndcg',
        'ndcg_eval_at': [1, 3, 5, 10],
        'boosting_type': 'gbdt',
        'verbosity': -1,
        'force_col_wise': True,
        'random_state': 42,
    })
    
    # Get best iteration and add some buffer
    best_iter = study.best_trial.user_attrs.get('best_iteration', 100)
    num_rounds = int(best_iter * 1.2)  # 20% buffer
    
    callbacks = [
        lgb.early_stopping(stopping_rounds=30),
        lgb.log_evaluation(period=10)
    ]
    
    # Create test dataset for final evaluation
    X_test, y_test, group_test = test_data
    test_lgb = lgb.Dataset(X_test, label=y_test, group=group_test, reference=train_data)
    
    gbm = lgb.train(
        best_params,
        train_data,
        num_boost_round=num_rounds,
        valid_sets=[valid_data, test_lgb],
        valid_names=['valid', 'test'],
        callbacks=callbacks
    )
    
    # Save model
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)
    
    model_path = os.path.join(MODELS_DIR, 'lgb_ranker_tuned.txt')
    gbm.save_model(model_path)
    print(f"\nTuned model saved to: {model_path}")
    
    # Save best params
    params_path = os.path.join(MODELS_DIR, 'best_params.txt')
    with open(params_path, 'w') as f:
        f.write("Best Hyperparameters from Optuna Tuning\n")
        f.write("="*40 + "\n\n")
        for key, value in best_params.items():
            f.write(f"{key}: {value}\n")
        f.write(f"\nBest NDCG@10 (validation): {study.best_value:.6f}\n")
        f.write(f"Final best iteration: {gbm.best_iteration}\n")
    
    print(f"Parameters saved to: {params_path}")
    
    # Feature importance
    print("\nTop 10 features by gain:")
    importance = gbm.feature_importance(importance_type='gain')
    top_n = np.argsort(importance)[::-1][:10]
    for idx in top_n:
        print(f"  Feature {idx+1}: {importance[idx]:.4f}")
    
    return gbm

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Hyperparameter tuning for LightGBM LambdaRank')
    parser.add_argument('--n_trials', type=int, default=50, help='Number of Optuna trials')
    args = parser.parse_args()
    
    # Run tuning
    study = run_tuning(n_trials=args.n_trials)
    
    # Train final model with best params
    train_best_model(study)
    
    print(f"\n{'='*60}")
    print("TUNING COMPLETE!")
    print(f"{'='*60}")
