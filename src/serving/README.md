# Serving Layer

This module provides a REST API to serve the trained ranking model.

## API Endpoint
`POST /rank`

**Request Body:**
```json
{
  "query_text": "machine learning tutorial",
  "document_ids": ["doc_1", "doc_5", "doc_10"]
}
```

**Response:**
```json
{
  "ranked_documents": ["doc_5", "doc_1", "doc_10"],
  "scores": [1.2, 0.8, -0.1]
}
```

## Usage
Start the server:
```bash
python src/serving/app.py
```
The server runs on `http://localhost:8000`.
