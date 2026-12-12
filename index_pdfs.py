"""Parse the two brochures with LlamaParse and index them into Qdrant.

Needs LLAMA_CLOUD_API_KEY (LlamaParse) and OPENAI_API_KEY (embeddings), and a running Qdrant.
"""
import nest_asyncio
import qdrant_client
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_parse import LlamaParse

from config import BROCHURES, COLLECTION_NAME, EMBEDDING_MODEL, QDRANT_URL

nest_asyncio.apply()

# Parsing instruction tuned in notebooks/experims_llama_parse_and_dspy.ipynb.
parser = LlamaParse(
    result_type="markdown",
    parsing_instruction="""
    This document is structured as an insurance product brochure.

    Identify the document title at the very beginning. The title usually serves as the product name.

    # General Formatting for Headers
    - Section titles should succinctly summarize the content that follows.
    - Only assign headers related to insurance products or key sections found in a product brochure.

    ## Sub-section Headers
    - Identify sub-sections related to the main sections.

    Parsing Tables
    - Handle tables with care to maintain consistency with the original format.

    Note: Maintain logical flow and structure for easy navigation and comprehension.
    """,
)


def main() -> None:
    documents = []
    for path in BROCHURES:
        print(f"Parsing {path}")
        documents += parser.load_data(path)

    Settings.embed_model = OpenAIEmbedding(model=EMBEDDING_MODEL)
    vector_store = QdrantVectorStore(client=qdrant_client.QdrantClient(url=QDRANT_URL), collection_name=COLLECTION_NAME)
    VectorStoreIndex.from_documents(documents, storage_context=StorageContext.from_defaults(vector_store=vector_store))
    print(f"Indexed {len(documents)} parsed documents into collection {COLLECTION_NAME!r}")


if __name__ == "__main__":
    main()
