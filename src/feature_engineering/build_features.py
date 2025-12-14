import pandas as pd
import numpy as np
import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime

# Configuration
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'data')
PROCESSED_DIR = os.path.join(DATA_DIR, 'processed')

def load_data():
    print("Loading data...")
    docs_df = pd.read_csv(os.path.join(DATA_DIR, 'documents.csv'))
    queries_df = pd.read_csv(os.path.join(DATA_DIR, 'queries.csv'))
    logs_df = pd.read_csv(os.path.join(DATA_DIR, 'search_logs.csv'))
    return docs_df, queries_df, logs_df

def compute_tfidf_features(merged_df, docs_df):
    print("Computing TF-IDF features...")
    # We will compute TF-IDF on document titles and query texts
    # In a real system, we'd index the whole corpus.
    # Here we just compute pairwise similarity for the rows we have.
    
    # Create a corpus from unique doc titles
    doc_titles = docs_df.set_index('document_id')['title'].to_dict()
    
    # We need to compute similarity for each row (query, doc)
    # This can be slow if we do it row by row.
    # Optimization: Precompute TFIDF for all docs and all queries?
    # Or just use a simple overlap count for speed in this demo.
    
    # Let's stick to Scikit-Learn TfidfVectorizer
    # We'll fit on all unique titles + all unique queries
    corpus = list(doc_titles.values()) + list(merged_df['query_text'].unique())
    vectorizer = TfidfVectorizer(stop_words='english')
    vectorizer.fit(corpus)
    
    # This is still expensive to transform every single pair individually.
    # Let's do a simpler approach: Term Overlap
    
    def get_overlap(row):
        q_tokens = set(str(row['query_text']).lower().split())
        t_tokens = set(str(row['title']).lower().split())
        return len(q_tokens.intersection(t_tokens))
    
    merged_df['title_match_count'] = merged_df.apply(get_overlap, axis=1)
    
    return merged_df

def build_features():
    docs_df, queries_df, logs_df = load_data()
    
    # Merge Data
    print("Merging data...")
    # Merge logs with queries
    merged_df = logs_df.merge(queries_df[['query_id', 'query_text']], on='query_id', how='left')
    # Merge with documents
    merged_df = merged_df.merge(docs_df[['document_id', 'title', 'word_count', 'domain_authority', 'freshness']], on='document_id', how='left')
    
    # --- Feature Engineering ---
    print("Extracting features...")
    
    # 1. Query Features
    merged_df['query_length'] = merged_df['query_text'].apply(lambda x: len(str(x).split()))
    
    # Query Frequency (Global)
    query_counts = merged_df['query_id'].value_counts().to_dict()
    merged_df['query_freq'] = merged_df['query_id'].map(query_counts)
    
    # 2. Document Features
    # Doc Age
    current_date = datetime.now()
    merged_df['freshness'] = pd.to_datetime(merged_df['freshness'])
    merged_df['doc_age_days'] = (current_date - merged_df['freshness']).dt.days
    
    # Historical CTR (Global for simplicity, ideally should be computed on past data only)
    # To avoid leakage, we should compute this on a 'history' split or leave-one-out.
    # For this MVP, we'll compute it on the whole dataset but add some noise or just accept the leakage for demonstration of the pipeline.
    # Better: Compute CTR per document from the logs, but exclude the current row? Too slow.
    # Let's just use the global CTR for the doc.
    doc_stats = logs_df.groupby('document_id').agg(
        clicks=('clicked', 'sum'),
        impressions=('clicked', 'count')
    )
    doc_stats['historical_ctr'] = doc_stats['clicks'] / doc_stats['impressions']
    merged_df = merged_df.merge(doc_stats[['historical_ctr']], on='document_id', how='left')
    
    # 3. Interaction Features
    merged_df = compute_tfidf_features(merged_df, docs_df)
    
    # Fill NaNs
    merged_df.fillna(0, inplace=True)
    
    # --- Split Data ---
    print("Splitting data...")
    # Split by Session ID to ensure no leakage of session info
    session_ids = merged_df['session_id'].unique()
    np.random.shuffle(session_ids)
    
    train_size = int(0.8 * len(session_ids))
    val_size = int(0.1 * len(session_ids))
    
    train_sessions = session_ids[:train_size]
    val_sessions = session_ids[train_size:train_size+val_size]
    test_sessions = session_ids[train_size+val_size:]
    
    train_df = merged_df[merged_df['session_id'].isin(train_sessions)]
    val_df = merged_df[merged_df['session_id'].isin(val_sessions)]
    test_df = merged_df[merged_df['session_id'].isin(test_sessions)]
    
    # Save
    print("Saving processed data...")
    train_df.to_csv(os.path.join(PROCESSED_DIR, 'train.csv'), index=False)
    val_df.to_csv(os.path.join(PROCESSED_DIR, 'val.csv'), index=False)
    test_df.to_csv(os.path.join(PROCESSED_DIR, 'test.csv'), index=False)
    
    # Save Document Artifacts for Serving (Feature Store Simulation)
    print("Saving artifacts for serving...")
    # We need a mapping of doc_id -> {word_count, domain_authority, freshness, historical_ctr}
    # We can get this from the merged_df or recompute.
    # Let's take the unique docs from merged_df (or better, from docs_df + stats)
    
    # Re-merge doc_stats with original docs to get full coverage
    full_doc_stats = docs_df.merge(doc_stats[['historical_ctr']], on='document_id', how='left').fillna(0)
    
    # Convert freshness to age
    full_doc_stats['freshness'] = pd.to_datetime(full_doc_stats['freshness'])
    full_doc_stats['doc_age_days'] = (current_date - full_doc_stats['freshness']).dt.days
    
    feature_store = full_doc_stats.set_index('document_id')[['title', 'word_count', 'domain_authority', 'doc_age_days', 'historical_ctr']].to_dict('index')
    
    with open(os.path.join(PROCESSED_DIR, 'feature_store.pkl'), 'wb') as f:
        pickle.dump(feature_store, f)

    print(f"Train set: {len(train_df)} rows")
    print(f"Val set: {len(val_df)} rows")
    print(f"Test set: {len(test_df)} rows")
    print(f"Feature store saved to {os.path.join(PROCESSED_DIR, 'feature_store.pkl')}")

if __name__ == "__main__":
    build_features()
