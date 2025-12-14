import requests
import json

url = "http://localhost:8000/rank"
payload = {
    "query_text": "python machine learning",
    "document_ids": ["doc_1", "doc_2", "doc_3", "doc_100", "doc_500"]
}

try:
    response = requests.post(url, json=payload)
    print("Status Code:", response.status_code)
    print("Response:", json.dumps(response.json(), indent=2))
except Exception as e:
    print("Error:", e)
