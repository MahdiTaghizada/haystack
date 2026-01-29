import os
import sys
from haystack import Pipeline
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore
from haystack_integrations.components.retrievers.qdrant import QdrantEmbeddingRetriever
from haystack.components.builders import PromptBuilder
from haystack.components.embedders import SentenceTransformersTextEmbedder
from haystack_integrations.components.generators.ollama import OllamaGenerator

# Qdrant Configuration
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
INDEX_NAME = os.getenv("QDRANT_INDEX", "haystack_docs")

# Default Ollama URL (can be overridden by env var for Docker)
DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")

def run_rag_pipeline(question, model_name="llama3"):
    print(f"Using Qdrant at {QDRANT_HOST}:{QDRANT_PORT}")
    print(f"Using Ollama at {DEFAULT_OLLAMA_URL}")
    
    # 1. Init Document Store (Connect to existing)
    document_store = QdrantDocumentStore(
        url=QDRANT_HOST,
        index=INDEX_NAME,
        embedding_dim=384,
        recreate_index=False # Don't overwrite, just read
    )

    # 3. Setup Components
    model_path = os.getenv("EMBEDDING_MODEL_PATH")
    if model_path and os.path.exists(model_path):
        print(f"Using local embedding model: {model_path}")
        text_embedder = SentenceTransformersTextEmbedder(model=model_path)
    else:
        text_embedder = SentenceTransformersTextEmbedder(model="sentence-transformers/all-MiniLM-L6-v2")
        
    retriever = QdrantEmbeddingRetriever(document_store=document_store)
    
    template = """
    You are a helpful assistant. Answer the question based ONLY on the following context.
    If the answer is not in the context, say "I don't have enough information".

    Context:
    {% for document in documents %}
        {{ document.content }}
    {% endfor %}

    Question: {{ question }}
    
    Answer:
    """
    prompt_builder = PromptBuilder(template=template)
    
    # Configure Ollama
    try:
        llm = OllamaGenerator(model=model_name, url=DEFAULT_OLLAMA_URL)
    except Exception as e:
        print(f"Error initializing Ollama: {e}")
        return

    # 4. Build Pipeline
    rag_pipe = Pipeline()
    rag_pipe.add_component("text_embedder", text_embedder)
    rag_pipe.add_component("retriever", retriever)
    rag_pipe.add_component("prompt_builder", prompt_builder)
    rag_pipe.add_component("llm", llm)

    # Connect components
    rag_pipe.connect("text_embedder.embedding", "retriever.query_embedding")
    rag_pipe.connect("retriever", "prompt_builder.documents")
    rag_pipe.connect("prompt_builder", "llm")

    # 5. Run
    print(f"\nAsking Ollama ({model_name})...")
    result = rag_pipe.run({
        "text_embedder": {"text": question},
        "prompt_builder": {"question": question}
    })

    print("\n--- Answer ---")
    print(result["llm"]["replies"][0])
    print("--------------\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python rag.py \"Your question here\" [optional_model_name]")
    else:
        q = sys.argv[1]
        m = sys.argv[2] if len(sys.argv) > 2 else "llama3"
        run_rag_pipeline(q, m)
