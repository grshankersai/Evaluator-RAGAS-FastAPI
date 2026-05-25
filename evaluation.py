from sqlalchemy.orm import Session

from database import SessionLocal
from models import RagEvaluation

from ragas import evaluate
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    ContextUtilization
)
from langchain_ollama import ChatOllama

from datasets import Dataset
from langchain_ollama import OllamaEmbeddings


evaluator_llm = ChatOllama(
    model="gemma4:31b-cloud"
)
evaluator_embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

def evaluate_rag_pipeline(record_id: int):

    db: Session = SessionLocal()

    try:

        print(f"Starting evaluation for ID: {record_id}")

        # ---------------------------------------------
        # FETCH RECORD
        # ---------------------------------------------
        record = db.query(RagEvaluation).filter(
            RagEvaluation.id == record_id
        ).first()

        if not record:
            print("Record not found")
            return

        # ---------------------------------------------
        # PREPARE DATASET
        # ---------------------------------------------
        dataset = Dataset.from_dict({
            "question": [record.question],
            "answer": [record.answer],
            "contexts": [
                [
                    doc["text"]
                    for doc in record.retrieved_contexts
                ]
            ]
        })

        # ---------------------------------------------
        # RUN RAGAS
        # ---------------------------------------------
        result = evaluate(
            dataset=dataset,
            metrics=[
                Faithfulness(),
                AnswerRelevancy(),
                ContextUtilization()
            ],
            llm=evaluator_llm,
            embeddings=evaluator_embeddings
        )

        scores = result.to_pandas().iloc[0]

        # ---------------------------------------------
        # UPDATE DB
        # ---------------------------------------------
        record.faithfulness = float(scores["faithfulness"])

        record.answer_relevancy = float(scores["answer_relevancy"])

        record.context_precision = float(scores["context_utilization"])

        record.evaluation_status = "completed"

        db.commit()

        print(f"Evaluation completed for ID: {record_id}")

    except Exception as e:

        print("Evaluation failed:", str(e))

        record = db.query(RagEvaluation).filter(
            RagEvaluation.id == record_id
        ).first()

        if record:
            record.evaluation_status = "failed"
            record.evaluation_error = str(e)

            db.commit()

    finally:
        db.close()