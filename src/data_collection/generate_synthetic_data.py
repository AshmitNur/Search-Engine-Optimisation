import pandas as pd
import numpy as np
import random
import uuid
from datetime import datetime, timedelta
import os

# Configuration
NUM_DOCUMENTS = 1000
NUM_QUERIES = 500
NUM_SESSIONS = 5000
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'data')

def ensure_data_dir():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

def generate_documents():
    print("Generating documents...")
    topics = ['machine learning', 'python programming', 'web development', 'data science', 'artificial intelligence', 'cloud computing', 'cyber security', 'blockchain', 'iot', 'robotics']
    docs = []
    for i in range(NUM_DOCUMENTS):
        topic = random.choice(topics)
        doc_id = f"doc_{i}"
        title = f"Guide to {topic} - Part {random.randint(1, 10)}"
        url = f"https://example.com/{topic.replace(' ', '-')}/{doc_id}"
        word_count = random.randint(300, 3000)
        domain_authority = round(random.uniform(10, 90), 2)
        freshness = (datetime.now() - timedelta(days=random.randint(0, 365))).strftime('%Y-%m-%d')
        
        docs.append({
            'document_id': doc_id,
            'title': title,
            'url': url,
            'topic': topic,
            'word_count': word_count,
            'domain_authority': domain_authority,
            'freshness': freshness
        })
    
    df = pd.DataFrame(docs)
    df.to_csv(os.path.join(DATA_DIR, 'documents.csv'), index=False)
    print(f"Saved {len(df)} documents to data/documents.csv")
    return df

def generate_queries():
    print("Generating queries...")
    base_queries = [
        "how to learn python", "best machine learning course", "web development tutorial",
        "what is ai", "cloud computing benefits", "cyber security trends",
        "blockchain explained", "iot devices", "robotics for beginners", "python vs java"
    ]
    
    queries = []
    for i in range(NUM_QUERIES):
        query_text = random.choice(base_queries)
        if random.random() > 0.7:
            query_text += f" {random.randint(2023, 2025)}"
        
        queries.append({
            'query_id': f"q_{i}",
            'query_text': query_text,
            'intent': random.choice(['informational', 'navigational', 'transactional'])
        })
    
    df = pd.DataFrame(queries)
    df.to_csv(os.path.join(DATA_DIR, 'queries.csv'), index=False)
    print(f"Saved {len(df)} queries to data/queries.csv")
    return df

def generate_logs(docs_df, queries_df):
    print("Generating interaction logs...")
    logs = []
    
    doc_ids = docs_df['document_id'].tolist()
    
    for i in range(NUM_SESSIONS):
        session_id = str(uuid.uuid4())
        user_id = f"user_{random.randint(1, 1000)}"
        query_row = queries_df.sample(1).iloc[0]
        query_id = query_row['query_id']
        query_text = query_row['query_text']
        
        # Simulate retrieval (random 10 docs)
        # In a real scenario, this would come from the search engine
        retrieved_docs = random.sample(doc_ids, 10)
        
        for rank, doc_id in enumerate(retrieved_docs, 1):
            # Simulate click behavior
            # Position bias: higher rank (lower number) = higher probability of click
            # Relevance bias: if doc topic matches query topic (simplified check)
            
            doc_info = docs_df[docs_df['document_id'] == doc_id].iloc[0]
            
            # Simple relevance proxy
            is_relevant = doc_info['topic'] in query_text
            
            base_prob = 1.0 / (rank + 1) # Position bias
            relevance_boost = 0.4 if is_relevant else 0.0
            
            click_prob = min(base_prob + relevance_boost, 0.9)
            clicked = 1 if random.random() < click_prob else 0
            
            dwell_time = 0
            if clicked:
                # Dwell time depends on relevance
                if is_relevant:
                    dwell_time = random.normalvariate(120, 30) # Good match
                else:
                    dwell_time = random.normalvariate(30, 10) # Clickbait/poor match
                dwell_time = max(0, dwell_time)
            
            logs.append({
                'session_id': session_id,
                'user_id': user_id,
                'query_id': query_id,
                'document_id': doc_id,
                'rank_position': rank,
                'clicked': clicked,
                'dwell_time': round(dwell_time, 2)
            })
            
    df = pd.DataFrame(logs)
    df.to_csv(os.path.join(DATA_DIR, 'search_logs.csv'), index=False)
    print(f"Saved {len(df)} interaction logs to data/search_logs.csv")
    return df

if __name__ == "__main__":
    ensure_data_dir()
    docs_df = generate_documents()
    queries_df = generate_queries()
    generate_logs(docs_df, queries_df)
    print("Data generation complete.")
