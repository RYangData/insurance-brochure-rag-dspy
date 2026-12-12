"""Settings shared by the indexer and the app. Everything comes from environment variables (or a .env file)."""
import os

import dspy
from dotenv import load_dotenv

load_dotenv()

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.environ.get("QDRANT_COLLECTION", "insurance_brochures")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")  # OpenAI embeddings (needs OPENAI_API_KEY)

BROCHURES = [
    "data/pruhealth-critical-illness-extended-care-iii-product-brochure.pdf",
    "data/pruhealth-critical-illness-first-protect-ii-product-brochure.pdf",
]


def get_lm() -> dspy.LM:
    """Pick the chat model from LLM_PROVIDER.

    anthropic (default): Claude via the Anthropic API, needs ANTHROPIC_API_KEY.
    bedrock: Claude on Amazon Bedrock via the standard AWS credential chain
             (AWS_PROFILE / AWS_REGION or any other source the chain supports).
    openai: the model the project was first built with (gpt-4-turbo), needs OPENAI_API_KEY.
    """
    provider = os.environ.get("LLM_PROVIDER", "anthropic").lower()
    max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "4000"))
    if provider == "anthropic":
        model = os.environ.get("LLM_MODEL", "claude-sonnet-5-5")
        return dspy.LM(f"anthropic/{model}", max_tokens=max_tokens)
    if provider == "bedrock":
        model = os.environ.get("BEDROCK_MODEL_ID", "anthropic.claude-sonnet-5-5")
        return dspy.LM(f"bedrock-anthropic/{model}", max_tokens=max_tokens)
    if provider == "openai":
        model = os.environ.get("LLM_MODEL", "gpt-4-turbo")
        return dspy.LM(f"openai/{model}", max_tokens=max_tokens)
    raise ValueError(f"Unknown LLM_PROVIDER {provider!r}: use anthropic, bedrock or openai")
