import os
import faiss
import numpy as np
from typing import Optional, List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(title="RAG API Practice")

# Initialize Embedding Model
# using all-MiniLM-L6-v2 (384 dimensions)
embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
dimension = 384

# Initialize FAISS Index
index = faiss.IndexFlatL2(dimension)

# In-memory storage for documents and their IDs
# In a real app, this would be a database
documents = []
doc_lookup = []

# Initialize OpenAI Client
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
)

# =========================
# Schemas (as per requirement)
# =========================

class UploadRequest(BaseModel):
    doc_id: Optional[str] = None
    text: str

class UploadResponse(BaseModel):
    status: str
    doc_id: Optional[str] = None
    chunks: int

class AskRequest(BaseModel):
    question: str

class AskResponse(BaseModel):
    answer: str
    sources: List[str] = []

# =========================
# Helper Functions
# =========================

def chunk_text(text: str, chunk_size: int = 100) -> List[str]:
    """Simple word-based chunking."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

# =========================
# API Endpoints
# =========================

@app.post("/upload", response_model=UploadResponse)
async def upload_document(request: UploadRequest):
    try:
        doc_id = request.doc_id or f"doc_{len(documents)}"
        
        # 1. Automatic chunking
        chunks = chunk_text(request.text)
        
        if not chunks:
            raise HTTPException(status_code=400, detail="Text is empty")

        # 2. Generate embeddings
        embeddings = embedding_model.encode(chunks)
        embeddings = np.array(embeddings).astype("float32")
        
        # 3. Add to FAISS Vector DB
        index.add(embeddings)
        
        # Store chunks and lookup IDs
        start_idx = len(documents)
        for i, chunk in enumerate(chunks):
            documents.append(chunk)
            doc_lookup.append(f"{doc_id}_chunk_{i}")
            
        return UploadResponse(
            status="indexed",
            doc_id=doc_id,
            chunks=len(chunks)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    try:
        if index.ntotal == 0:
            return AskResponse(answer="Chưa có dữ liệu nào được tải lên.", sources=[])

        # 1. Generate embedding for the question
        question_embedding = embedding_model.encode([request.question])
        question_embedding = np.array(question_embedding).astype("float32")
        
        # 2. Search on Vector DB
        k = 3  # Retrieve top 3 relevant chunks
        distances, indices = index.search(question_embedding, k)
        
        retrieved_chunks = []
        sources = []
        
        for idx in indices[0]:
            if idx != -1 and idx < len(documents):
                retrieved_chunks.append(documents[idx])
                sources.append(doc_lookup[idx])
        
        if not retrieved_chunks:
            return AskResponse(answer="Không tìm thấy thông tin liên quan.", sources=[])

        # 3. Call LLM with Context
        context = "\n\n".join(retrieved_chunks)
        prompt = f"""Bạn là một trợ lý hữu ích. Hãy trả lời câu hỏi dựa trên ngữ cảnh được cung cấp dưới đây. 
Nếu không có thông tin trong ngữ cảnh, hãy nói rằng bạn không biết.

Ngữ cảnh:
{context}

Câu hỏi: {request.question}

Câu trả lời:"""

        response = client.chat.completions.create(
            model=os.getenv("MODEL_NAME", "gpt-4o-mini"),
            messages=[
                {"role": "system", "content": "Bạn là một chuyên gia RAG."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7
        )
        
        answer = response.choices[0].message.content
        
        return AskResponse(
            answer=answer,
            sources=sources
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def read_root():
    return {"message": "RAG API is running. Use /upload and /ask endpoints."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
