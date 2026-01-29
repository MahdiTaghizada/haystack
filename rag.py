import os
import sys
import json
from haystack import Document, Pipeline
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.components.builders import PromptBuilder
from haystack.components.embedders import SentenceTransformersTextEmbedder
from haystack_integrations.components.generators.ollama import OllamaGenerator

# Path where the index is saved (must match indexing.py)
output_dir = os.getenv("DATA_DIR", os.path.join(os.getcwd(), "data"))
INDEX_FILE_PATH = os.path.join(output_dir, "haystack_index.json")

# Default Ollama URL (can be overridden by env var for Docker)
DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")

def run_rag_pipeline(question, model_name="llama3"):
    print(f"Loading index from {INDEX_FILE_PATH}...")
    print(f"Using Ollama at {DEFAULT_OLLAMA_URL}")
    
    # 1. Load Data
    if not os.path.exists(INDEX_FILE_PATH):
        print("Error: Index file not found. Please run indexing.py first.")
        return

    with open(INDEX_FILE_PATH, "r", encoding="utf-8") as f:
        docs_data = json.load(f)
    
    # Convert dicts back to Haystack Documents
    documents = [Document.from_dict(d) for d in docs_data]
    
    # 2. Init Document Store
    document_store = InMemoryDocumentStore()
    document_store.write_documents(documents)
    print(f"Loaded {len(documents)} documents into memory.")

    # 3. Setup Components
    text_embedder = SentenceTransformersTextEmbedder(model="sentence-transformers/all-MiniLM-L6-v2")
    retriever = InMemoryEmbeddingRetriever(document_store=document_store)
    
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
