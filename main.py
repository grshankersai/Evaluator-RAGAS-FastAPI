from fastapi import FastAPI, HTTPException,BackgroundTasks
from pydantic import BaseModel
import ollama
import random
from typing import List, Dict


from sqlalchemy.orm import Session

from database import SessionLocal
from models import RagEvaluation
from evaluation import evaluate_rag_pipeline

# =========================================================
# FASTAPI APP
# =========================================================

app = FastAPI(
    title="Mock RAG API",
    description="Mock RAG pipeline for evaluation testing",
    version="1.0"
)

# =========================================================
# MOCK DOCUMENT STORE
# =========================================================

DOCUMENTS = [
    {
        "id": 1,
        "text": "Retrieval Augmented Generation (RAG) combines information retrieval with large language models."
    },
    {
        "id": 2,
        "text": "Vector databases store embeddings and enable semantic similarity search."
    },
    {
        "id": 3,
        "text": "Chunking is the process of splitting large documents into smaller passages."
    },
    {
        "id": 4,
        "text": "Embedding models convert text into dense numerical vectors."
    },
    {
        "id": 5,
        "text": "Hybrid search combines keyword search with semantic similarity search."
    },
    {
        "id": 6,
        "text": "Reciprocal Rank Fusion (RRF) is used to combine ranked retrieval results."
    },
    {
        "id": 7,
        "text": "Hallucination occurs when an LLM generates unsupported information."
    },
    {
        "id": 8,
        "text": "Groundedness measures whether the answer is supported by retrieved documents."
    },
    {
        "id": 9,
        "text": "Faithfulness evaluation checks whether generated answers align with context."
    },
    {
        "id": 10,
        "text": "Latency and retrieval accuracy are important metrics in RAG systems."
    }
]

# =========================================================
# REQUEST / RESPONSE SCHEMAS
# =========================================================

class ChatRequest(BaseModel):
    question: str


class RetrievedDocument(BaseModel):
    id: int
    text: str


class ChatResponse(BaseModel):
    question: str
    retrieved_documents: List[RetrievedDocument]
    answer: str


# =========================================================
# MOCK RETRIEVAL FUNCTION
# =========================================================

def retrieve_documents(query: str, top_k: int = 3) -> List[Dict]:
    """
    Mock retrieval logic.
    Randomly returns documents.
    Later you can replace this with:
    - Vector DB retrieval
    - Hybrid search
    - Reranking
    """

    retrieved_docs = random.sample(DOCUMENTS, top_k)

    return retrieved_docs


# =========================================================
# PROMPT BUILDER
# =========================================================

def build_prompt(question: str, docs: List[Dict]) -> str:

    context = "\n\n".join(
        [f"Document {doc['id']}: {doc['text']}" for doc in docs]
    )

    prompt = f"""
        You are a helpful RAG assistant.

        Answer the user's question ONLY using the retrieved documents below.

        Retrieved Documents:
        {context}

        User Question:
        {question}

        Answer:
        """

    return prompt


# =========================================================
# CHAT ENDPOINT
# =========================================================

@app.post("/chat", response_model=ChatResponse,)
async def chat(request: ChatRequest,background_tasks: BackgroundTasks):

    try:

        # ---------------------------------------------
        # STEP 1: RETRIEVE DOCUMENTS
        # ---------------------------------------------
        retrieved_docs = retrieve_documents(request.question)

        # ---------------------------------------------
        # STEP 2: BUILD PROMPT
        # ---------------------------------------------
        prompt = build_prompt(
            question=request.question,
            docs=retrieved_docs
        )

        # ---------------------------------------------
        # STEP 3: LLM GENERATION
        # ---------------------------------------------
        response = ollama.chat(
            model="gemma4:31b-cloud",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        answer = response["message"]["content"]


        db: Session = SessionLocal()

        new_record = RagEvaluation(
            question=request.question,
            answer=answer,
            retrieved_contexts=retrieved_docs,
            evaluation_status="pending"
        )

        db.add(new_record)

        db.commit()

        db.refresh(new_record)


        background_tasks.add_task(
            evaluate_rag_pipeline,
            new_record.id
        )

        # ---------------------------------------------
        # STEP 4: RETURN RESPONSE
        # ---------------------------------------------
        return ChatResponse(
            question=request.question,
            retrieved_documents=retrieved_docs,
            answer=answer
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# =========================================================
# HEALTH CHECK
# =========================================================

@app.get("/")
async def health():
    return {
        "status": "running",
        "message": "Mock RAG API is up"
    }