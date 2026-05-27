from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import tempfile
import os
import json
import requests

app = FastAPI(title="RAG Knowledge Base API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

document_chunks = []
chat_history = []
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

class QueryRequest(BaseModel):
    question: str

def query_deepseek(prompt):
    if not DEEPSEEK_API_KEY:
        return "请先设置 DeepSeek API 密钥"
    
    try:
        url = "https://api.deepseek.com/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {DEEPSEEK_API_KEY}"
        }
        data = {
            "model": "deepseek-chat",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 2048,
            "temperature": 0.3
        }
        response = requests.post(url, headers=headers, json=data, timeout=60)
        if response.status_code == 200:
            result = response.json()
            return result["choices"][0]["message"]["content"]
        else:
            return f"API Error: {response.status_code} - {response.text}"
    except Exception as e:
        return f"Error calling DeepSeek API: {str(e)}"

@app.post("/upload_documents")
async def upload_documents(files: List[UploadFile] = File(...)):
    global document_chunks
    
    for file in files:
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in [".pdf", ".txt", ".md"]:
            raise HTTPException(status_code=400, detail=f"不支持的文件类型: {ext}")
        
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
    
    return {"status": "success", "message": f"已处理 {len(document_chunks)} 个文档片段"}

@app.post("/query")
def query(request: QueryRequest):
    global document_chunks, chat_history
    
    if not document_chunks:
        return {"answer": "请先上传文档，然后再提问。", "sources": []}
    
    question = request.question
    relevant_chunks = []
    
    question_lower = question.lower()
    question_words = question_lower.split()
    
    for chunk in document_chunks:
        chunk_lower = chunk.lower()
        match_count = 0
        for word in question_words[:5]:
            if word in chunk_lower:
                match_count += 1
        
        if match_count >= 1 or len(question_words) <= 1:
            relevant_chunks.append(chunk)
            if len(relevant_chunks) >= 5:
                break
    
    if not relevant_chunks:
        relevant_chunks = document_chunks[:3]
    
    if relevant_chunks:
        context = "\n\n".join(relevant_chunks)
        
        prompt = f"""你是一个专业的智能问答助手，擅长根据提供的文档内容准确回答用户问题。

## 参考文档
---
{context}
---

## 用户问题
{question}

## 回答要求
- 基于文档内容回答问题
- 如果文档中有明确答案，直接给出
- 如果文档中没有相关信息，请说明
- 使用中文回答"""
        
        answer = query_deepseek(prompt)
    else:
        answer = "抱歉，文档中没有找到与您问题相关的内容。"
    
    chat_history.append({"question": question, "answer": answer})
    if len(chat_history) > 10:
        chat_history = chat_history[-10:]
    
    return {"answer": answer, "sources": relevant_chunks[:3]}

@app.post("/clear_memory")
def clear_memory():
    global document_chunks, chat_history
    document_chunks = []
    chat_history = []
    return {"status": "success", "message": "已清空"}

@app.get("/health")
def health_check():
    return {"status": "healthy", "chunks_count": len(document_chunks), "has_api_key": DEEPSEEK_API_KEY is not None}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)