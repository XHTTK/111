import sys
import time
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import os

app = FastAPI(title="Debug RAG API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

document_chunks = []

class QueryRequest(BaseModel):
    question: str

@app.post("/upload_documents")
async def upload_documents(files: List[UploadFile] = File(...)):
    global document_chunks
    print(f"[DEBUG] Received {len(files)} files", flush=True)
    
    for file in files:
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in [".pdf", ".txt", ".md"]:
            raise HTTPException(status_code=400, detail=f"不支持的文件类型: {ext}")
        
        content = await file.read()
        text = content.decode("utf-8", errors="replace")
        document_chunks.append(text)
        print(f"[DEBUG] Added chunk: {len(text)} characters", flush=True)
    
    return {"status": "success", "message": f"已处理 {len(document_chunks)} 个文档片段"}

@app.post("/query")
def query(request: QueryRequest):
    global document_chunks
    print(f"[DEBUG] Query: {request.question}", flush=True)
    
    if not document_chunks:
        return {"answer": "请先上传文档", "sources": []}
    
    context = "\n\n".join(document_chunks)
    answer = f"基于文档内容回答：\n{context}"
    
    return {"answer": answer, "sources": document_chunks[:3]}

@app.get("/health")
def health_check():
    print("[DEBUG] Health check", flush=True)
    return {"status": "healthy", "chunks_count": len(document_chunks)}

if __name__ == "__main__":
    print(f"[DEBUG] Starting server on port 8003", flush=True)
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8003, log_level="info")