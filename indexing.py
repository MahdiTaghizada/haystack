import os
import sys
from haystack import Document
from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentCleaner, DocumentSplitter
from haystack.components.embedders import SentenceTransformersDocumentEmbedder
from haystack.components.writers import DocumentWriter
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore

# Qdrant Configuration
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
INDEX_NAME = os.getenv("QDRANT_INDEX", "haystack_docs")

def index_pdf(pdf_path):
    print(f"Starting indexing process for: {pdf_path}")
    print(f"Connecting to Qdrant at {QDRANT_HOST}:{QDRANT_PORT} (Index: {INDEX_NAME})")
    
    if not os.path.exists(pdf_path):
        print(f"Error: The file '{pdf_path}' does not exist.")
        return

    # 1. Convert PDF to Haystack Documents
    print("1. Converting PDF...")
    converter = PyPDFToDocument()
    results = converter.run(sources=[pdf_path])
    documents = results["documents"]
    print(f"   Converted into {len(documents)} raw pages/documents.")

    # 2. Clean text
    print("2. Cleaning documents...")
    cleaner = DocumentCleaner()
    results = cleaner.run(documents=documents)
    documents = results["documents"]

    # 3. Split text
    print("3. Splitting documents...")
    splitter = DocumentSplitter(split_by="word", split_length=200, split_overlap=50)
    results = splitter.run(documents=documents)
    documents = results["documents"]
    print(f"   Split into {len(documents)} chunks.")

    # 4. Generate Embeddings
    model_path = os.getenv("EMBEDDING_MODEL_PATH")
    if model_path and os.path.exists(model_path):
        print(f"4. Generating embeddings using local model: {model_path}...")
        embedder = SentenceTransformersDocumentEmbedder(model=model_path)
    else:
        print("4. Generating embeddings using default model (download)...")
        embedder = SentenceTransformersDocumentEmbedder(model="sentence-transformers/all-MiniLM-L6-v2")
    
    embedder.warm_up()
    results = embedder.run(documents=documents)
    documents = results["documents"]

    # 5. Write to Qdrant
    print("5. Writing to Qdrant...")
    document_store = QdrantDocumentStore(
        url=QDRANT_HOST,
        index=INDEX_NAME, # Haystack 2.x Qdrant integration uses 'index' arg
        embedding_dim=384,
        recreate_index=True # Warning: Overwrites existing index with same name
    )
    
    writer = DocumentWriter(document_store=document_store)
    writer.run(documents=documents)
    print("   Success! Documents indexed in Qdrant.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python indexing.py <path_to_pdf>")
        print("Example: python indexing.py my_document.pdf")
    else:
        file_path = sys.argv[1]
        index_pdf(file_path)
