from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import tempfile
import os
import json

app = FastAPI(title="Simple RAG API", version="1.0")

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
    
    for file in files:
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in [".pdf", ".txt", ".md"]:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")
        
        content = await file.read()
        text = content.decode("utf-8", errors="replace")
        
        chunks = []
        lines = text.split('\n')
        current_chunk = ""
        for line in lines:
            if len(current_chunk) + len(line) > 500:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                current_chunk = line
            else:
                current_chunk += "\n" + line
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        document_chunks.extend(chunks)
    
    return {"status": "success", "message": f"Processed {len(document_chunks)} document chunks"}

@app.post("/query")
def query(request: QueryRequest):
    global document_chunks
    
    if not document_chunks:
        return {"answer": "请先上传文档，然后再提问。", "sources": []}
    
    relevant_chunks = []
    question = request.question.lower()
    
    for chunk in document_chunks[:10]:
        if any(keyword.lower() in chunk.lower() for keyword in question.split()):
            relevant_chunks.append(chunk)
    
    if relevant_chunks:
        context = "\n\n".join(relevant_chunks)
        answer = f"根据文档内容，我来回答您的问题：\n\n{context}\n\n---\n以上内容来自您上传的文档。"
    else:
        answer = "抱歉，文档中没有找到与您问题相关的内容。"
    
    return {"answer": answer, "sources": relevant_chunks[:3]}

@app.post("/clear_memory")
def clear_memory():
    global document_chunks
    document_chunks = []
    return {"status": "success", "message": "Memory cleared"}

@app.get("/health")
def health_check():
    return {"status": "healthy", "chunks_count": len(document_chunks)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)