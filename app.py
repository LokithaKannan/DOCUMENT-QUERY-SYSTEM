#!/usr/bin/env python3
import time
import io
from typing import List, Tuple
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException, Depends, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, HttpUrl, Field
import httpx
import PyPDF2
from docx import Document
import numpy as np
import faiss
import cohere

# Config
COHERE_API_KEY = "eNmK8c7WDPCvhyKAqnGpxg6KweVf2AsTeZKlHXFC"
VALID_TOKEN = "a2f2755d83e10061e77fd9aa515215102dd2a699fd795b2702fe1fc424d0e6a6"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 25
TOP_K_RESULTS = 2
MAX_BATCH_SIZE = 32

# Initialize
co = cohere.Client(COHERE_API_KEY)
security = HTTPBearer()

def verify_token(credentials: HTTPAuthorizationCredentials = Security(security)):
    if credentials.credentials != VALID_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid token")
    return credentials.credentials

# Models
class QueryRequest(BaseModel):
    documents: HttpUrl
    questions: List[str] = Field(..., max_items=20)


class QueryResponse(BaseModel):
    answers: List[str]
    processing_time: float
    total_chunks: int
    cache_hit: bool

@dataclass
class FastChunk:
    text: str
    chunk_id: int
    page_num: int = 0
    similarity_score: float = 0.0

class DocumentProcessor:
    def __init__(self):
        self._client = httpx.AsyncClient(timeout=5.0)
    
    async def download(self, url: str) -> bytes:
        response = await self._client.get(str(url))
        response.raise_for_status()
        return response.content
    
    def extract_pdf(self, content: bytes) -> List[str]:
        try:
            import fitz
            pdf_doc = fitz.open(stream=content, filetype="pdf")
            pages = []
            for page_num in range(min(pdf_doc.page_count, 50)):
                text = pdf_doc[page_num].get_text()
                if text.strip():
                    pages.append(text.strip())
            pdf_doc.close()
            return pages if pages else ["Failed to extract text"]
        except:
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))
            pages = []
            for i in range(min(len(pdf_reader.pages), 50)):
                try:
                    text = pdf_reader.pages[i].extract_text()
                    if text.strip():
                        pages.append(text.strip())
                except:
                    continue
            return pages if pages else ["Failed to extract text"]
    
    def extract_docx(self, content: bytes) -> List[str]:
        doc = Document(io.BytesIO(content))
        text = ' '.join([p.text for p in doc.paragraphs if p.text.strip()])
        pages = []
        for i in range(0, len(text), 1500):
            page = text[i:i+1500]
            if page.strip():
                pages.append(page)
        return pages if pages else ["No text found"]
    
    def chunk_text(self, text: str) -> List[str]:
        if len(text) <= CHUNK_SIZE:
            return [text] if text.strip() else []
        
        chunks = []
        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunk = text[start:end]
            if chunk.strip() and len(chunk.strip()) > 50:
                chunks.append(chunk.strip())
            start = end - CHUNK_OVERLAP
        return chunks

class EmbeddingManager:
    def __init__(self):
        self.index = None
        self.chunks = []
        self._cache = {}
    
    async def embed(self, texts: List[str], input_type: str = "search_document") -> np.ndarray:
        cache_key = hash(tuple(texts))
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        all_embeddings = []
        for i in range(0, len(texts), MAX_BATCH_SIZE):
            batch = texts[i:i + MAX_BATCH_SIZE]
            response = co.embed(
                texts=batch,
                model="embed-english-v3.0",
                input_type=input_type,
                truncate="END"
            )
            all_embeddings.extend(response.embeddings)
        
        embeddings_array = np.array(all_embeddings, dtype=np.float32)
        if len(self._cache) < 10:
            self._cache[cache_key] = embeddings_array
        return embeddings_array
    
    async def build_index(self, chunks: List[FastChunk]):
        texts = [chunk.text for chunk in chunks]
        embeddings = await self.embed(texts)
        
        self.index = faiss.IndexFlatIP(1024)
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        self.chunks = chunks
    
    async def search(self, queries: List[str]) -> List[List[FastChunk]]:
        query_embeddings = await self.embed(queries, "search_query")
        faiss.normalize_L2(query_embeddings)
        
        scores, indices = self.index.search(query_embeddings, min(TOP_K_RESULTS, len(self.chunks)))
        
        results = []
        for query_idx in range(len(queries)):
            query_results = []
            for i, chunk_idx in enumerate(indices[query_idx]):
                if chunk_idx < len(self.chunks) and scores[query_idx][i] > 0.1:
                    chunk = self.chunks[chunk_idx]
                    chunk.similarity_score = float(scores[query_idx][i])
                    query_results.append(chunk)
            results.append(query_results)
        return results

class LLMProcessor:
    @staticmethod
    async def generate_answers(queries: List[str], context_chunks_list: List[List[FastChunk]]) -> List[str]:
        answers = []
        for query, context_chunks in zip(queries, context_chunks_list):
            try:
                context = context_chunks[0].text if context_chunks else "No relevant information found."
                prompt = f"Q: {query}\nInfo: {context[:800]}\nA:"
                
                response = co.generate(
                    model="command-r-plus",
                    prompt=prompt,
                    max_tokens=100,
                    temperature=0.05,
                    p=0.6
                )
                
                answer = response.generations[0].text.strip()
                if not answer:
                    answer = "No answer found."
                elif len(answer) > 300:
                    answer = answer[:300] + "..."
                answers.append(answer)
            except Exception as e:
                answers.append(f"Error: {str(e)[:50]}")
        return answers

class RetrievalSystem:
    def __init__(self):
        self.doc_processor = DocumentProcessor()
        self.embedding_manager = EmbeddingManager()
        self.llm_processor = LLMProcessor()
        self.cache = {}
    
    async def process_document(self, url: str) -> Tuple[List[FastChunk], bool]:
        if url in self.cache:
            chunks = self.cache[url]
            await self.embedding_manager.build_index(chunks)
            return chunks, True
        
        content = await self.doc_processor.download(url)
        
        if '.pdf' in url.lower():
            pages = self.doc_processor.extract_pdf(content)
        elif '.docx' in url.lower():
            pages = self.doc_processor.extract_docx(content)
        else:
            try:
                pages = self.doc_processor.extract_pdf(content)
            except:
                pages = self.doc_processor.extract_docx(content)
        
        all_chunks = []
        chunk_id = 0
        for page_num, page_text in enumerate(pages[:30]):
            if page_text.strip():
                text_chunks = self.doc_processor.chunk_text(page_text)
                for chunk_text in text_chunks:
                    chunk = FastChunk(text=chunk_text, chunk_id=chunk_id, page_num=page_num)
                    all_chunks.append(chunk)
                    chunk_id += 1
        
        await self.embedding_manager.build_index(all_chunks)
        
        if len(self.cache) < 5:
            self.cache[url] = all_chunks
        
        return all_chunks, False
    
    async def answer_questions(self, questions: List[str]) -> Tuple[List[str], int]:
        context_chunks_list = await self.embedding_manager.search(questions)
        answers = await self.llm_processor.generate_answers(questions, context_chunks_list)
        return answers, len(self.embedding_manager.chunks)

# FastAPI app
app = FastAPI(title="Fast Document Query System", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

system = RetrievalSystem()

@app.post("/hackrx/run", response_model=QueryResponse)
async def run_query(request: QueryRequest, token: str = Depends(verify_token)):
    start_time = time.time()
    
    try:
        chunks, cache_hit = await system.process_document(str(request.documents))
        answers, total_chunks = await system.answer_questions(request.questions)
        processing_time = time.time() - start_time
        
        return QueryResponse(
            answers=answers,
            processing_time=processing_time,
            total_chunks=total_chunks,
            cache_hit=cache_hit
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)[:200])

@app.get("/health")
async def health():
    return {"status": "healthy", "target": "<30 seconds"}

@app.get("/")
async def root():
    return {"service": "Fast Document Query System", "version": "1.0.0"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("__main__:app", host="0.0.0.0", port=8000, reload=False)