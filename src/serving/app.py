import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import xgboost as xgb
import pandas as pd
import numpy as np
import pickle
import os

# Configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')

app = FastAPI(title="Search Ranking API")

# Global variables to hold model and artifacts
model = None
feature_names = None
feature_store = None

class RankRequest(BaseModel):
    query_text: str
    document_ids: List[str]

class RankResponse(BaseModel):
    ranked_documents: List[str]
    scores: List[float]

@app.on_event("startup")
def load_artifacts():
    global model, feature_names, feature_store
    
    print("Loading model...")
    model = xgb.Booster()
    model.load_model(os.path.join(MODELS_DIR, 'xgb_ranker.json'))
    
    print("Loading feature names...")
    with open(os.path.join(MODELS_DIR, 'feature_names.pkl'), 'rb') as f:
        feature_names = pickle.load(f)
        
    print("Loading feature store...")
    with open(os.path.join(PROCESSED_DIR, 'feature_store.pkl'), 'rb') as f:
        feature_store = pickle.load(f)
    
    print("Service ready.")

def compute_features(query_text, doc_ids):
    features_list = []
    
    q_tokens = set(str(query_text).lower().split())
    query_length = len(q_tokens) # Approximation
    
    for doc_id in doc_ids:
        doc_info = feature_store.get(doc_id)
        
        # Default values if doc not found
        if not doc_info:
            doc_info = {
                'title': '',
                'word_count': 0,
                'domain_authority': 0,
                'doc_age_days': 0,
                'historical_ctr': 0.0
            }
            
        # Compute interaction features
        t_tokens = set(str(doc_info['title']).lower().split())
        title_match_count = len(q_tokens.intersection(t_tokens))
        
        # Build feature dict
        # Note: query_freq is hard to get here without a live counter. Defaulting to 1.
        row = {
            'word_count': doc_info['word_count'],
            'domain_authority': doc_info['domain_authority'],
            'query_length': query_length,
            'query_freq': 1, # Placeholder
            'doc_age_days': doc_info['doc_age_days'],
            'historical_ctr': doc_info['historical_ctr'],
            'title_match_count': title_match_count
        }
        features_list.append(row)
        
    df = pd.DataFrame(features_list)
    
    # Ensure columns are in the correct order as trained
    # Fill missing columns with 0 if any
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0
            
    return df[feature_names]

@app.post("/rank", response_model=RankResponse)
def rank(request: RankRequest):
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if not request.document_ids:
        return RankResponse(ranked_documents=[], scores=[])
        
    # Compute features
    try:
        X = compute_features(request.query_text, request.document_ids)
        
        # Predict
        # XGBoost Booster.predict expects DMatrix
        dtest = xgb.DMatrix(X)
        scores = model.predict(dtest)
        
        # Sort documents by score
        results = list(zip(request.document_ids, scores))
        results.sort(key=lambda x: x[1], reverse=True)
        
        ranked_docs = [r[0] for r in results]
        ranked_scores = [float(r[1]) for r in results]
        
        return RankResponse(ranked_documents=ranked_docs, scores=ranked_scores)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
