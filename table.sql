CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE rag_evaluations (

    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    question TEXT NOT NULL,

    answer TEXT NOT NULL,

    retrieved_contexts JSONB NOT NULL,

    faithfulness FLOAT,

    answer_relevancy FLOAT,

    context_precision FLOAT,

    context_utilization FLOAT,

    hallucination_score FLOAT,

    evaluation_status VARCHAR(50) DEFAULT 'pending',

    evaluation_error TEXT
);