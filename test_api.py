import requests
import json

BASE_URL = "http://127.0.0.1:8000"

def test_upload():
    print("\n--- Testing Upload ---")
    payload = {
        "doc_id": "doc_001",
        "text": "RAG (Retrieval-Augmented Generation) là một kỹ thuật kết hợp giữa việc truy xuất thông tin từ một cơ sở dữ liệu bên ngoài và việc sử dụng mô hình ngôn ngữ lớn (LLM) để sinh câu trả lời. Nó giúp cải thiện độ chính xác và tính thời sự của câu trả lời bằng cách cung cấp ngữ cảnh liên quan cho mô hình."
    }
    response = requests.post(f"{BASE_URL}/upload", json=payload)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")

def test_ask():
    print("\n--- Testing Ask ---")
    payload = {
        "question": "RAG là gì?"
    }
    response = requests.post(f"{BASE_URL}/ask", json=payload)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")

if __name__ == "__main__":
    try:
        test_upload()
        test_ask()
    except Exception as e:
        print(f"Error: {e}")
