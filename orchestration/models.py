import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI

from orchestration.schemas import (
    DocumentRelevanceEvaluation,
    TargetedQueryRewrite,
    RAGResponseEnvelope,
    RouteDecision
)

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

# =====================================================================
# 2. LLMs & Threshold Configuration
# =====================================================================

def build_structured_chain(schema, primary_model: str = "gemini-3.5-flash-lite", timeout: float = 30.0):
    """Creates a structured-output LLM chain with cross-generation fallbacks."""
    chains = []

    if primary_model == "gemini-3.5-flash-lite":
        model_specs = [
            ("gemini-3.5-flash-lite", {"thinking_level": "low"}),
            ("gemini-3.8-flash", {"thinking_level": "low"}),
            ("gemini-4-hydrogen", {"thinking_level": "low"}),
        ]
    else:
        model_specs = [
            ("gemini-3.8-flash", {"thinking_level": "low"}),
            ("gemini-3.5-flash-lite", {"thinking_level": "low"}),
            ("gemini-4-hydrogen", {"thinking_level": "low"}),
        ]

    for model_name, extra_kwargs in model_specs:
        base = ChatGoogleGenerativeAI(
            model=model_name,
            api_key=api_key,
            request_timeout=timeout,
            max_retries=1,
            **extra_kwargs,
        ).with_structured_output(
            schema,
            method="json_schema"
        )
        chains.append(base)

    return chains[0].with_fallbacks(chains[1:])

# 2. Attach structured output to the model
router_llm = build_structured_chain(
    RouteDecision,
    primary_model="gemini-3.5-flash-lite",
    timeout=20.0
)
evaluator_llm = build_structured_chain(
    DocumentRelevanceEvaluation,
    primary_model="gemini-3.5-flash-lite",
    timeout=25.0
)
rewriter_llm = build_structured_chain(
    TargetedQueryRewrite,
    primary_model="gemini-3.5-flash-lite",
    timeout=25.0
)

generator_llm = build_structured_chain(
    RAGResponseEnvelope,
    primary_model="gemini-3.8-flash",
    timeout=45.0
)