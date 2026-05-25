from sqlalchemy import Column, Integer, Text, Float, String
from sqlalchemy.dialects.postgresql import JSONB
from database import Base


class RagEvaluation(Base):

    __tablename__ = "rag_evaluations"

    id = Column(Integer, primary_key=True, index=True)

    question = Column(Text, nullable=False)

    answer = Column(Text, nullable=False)

    retrieved_contexts = Column(JSONB, nullable=False)

    faithfulness = Column(Float)

    answer_relevancy = Column(Float)

    context_precision = Column(Float)

    context_utilization = Column(Float)

    hallucination_score = Column(Float)

    evaluation_status = Column(
        String(50),
        default="pending"
    )

    evaluation_error = Column(Text)