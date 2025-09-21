import os
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
import psycopg2
import psycopg2.extras
from typing import List, Dict, Any
import google.generativeai as genai

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

DB_CONFIG = {
    "dbname": os.getenv("DB_NAME"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "host": os.getenv("DB_HOST"),
}

genai.configure(api_key=GEMINI_API_KEY)
app = FastAPI(
    title="Gemini RAG API",
    description="An API for searching FAQs and generating answers using Gemini models."
)

class QueryRequest(BaseModel):
    query: str
    limit: int = 5

class SearchResult(BaseModel):
    question_id: int
    question: str
    answer: str

class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]

class RagResponse(BaseModel):
    query: str
    generated_answer: str
    references: List[SearchResult]


def get_db_connection():
    return psycopg2.connect(**DB_CONFIG)

def get_embedding(text: str) -> List[float]:
    embedding_result = genai.embed_content(
        model="models/embedding-001",
        content=text,
        task_type="RETRIEVAL_QUERY"
    )
    return embedding_result['embedding']

def search_in_db(query_embedding: List[float], limit: int) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            cur.execute(
                """
                SELECT question_id, question, answer
                FROM faq
                ORDER BY question_embedding <-> %s::vector
                LIMIT %s;
                """,
                (query_embedding, limit)
            )
            return [dict(row) for row in cur.fetchall()]

# API Endpoints
@app.post("/search", response_model=SearchResponse)
def search_embeddings(request: QueryRequest):
    query_embedding = get_embedding(request.query)
    results = search_in_db(query_embedding, request.limit)
    return {
        "query": request.query,
        "results": results
    }

@app.post("/rag", response_model=RagResponse)
def rag_search(request: QueryRequest):
    query_embedding = get_embedding(request.query)
    results = search_in_db(query_embedding, request.limit)

    if not results:
        return {
            "query": request.query,
            "generated_answer": "I'm sorry, I couldn't find any relevant information to answer your question.",
            "references": []
        }
    context = "\n\n".join([f"Question: {row['question']}\nAnswer: {row['answer']}" for row in results])

    rag_prompt = f"""
    You are a helpful and empathetic assistant.
    Your task is to answer the user's question based *only* on the context provided below.
    If the context does not contain the answer, state that you cannot answer the question with the given information.

    --- CONTEXT ---
    {context}
    --- END OF CONTEXT ---

    USER'S QUESTION:
    {request.query}
    """

    model = genai.GenerativeModel('gemini-1.5-flash')
    completion = model.generate_content(rag_prompt)
    answer = completion.text

    return {
        "query": request.query,
        "generated_answer": answer,
        "references": results
    }