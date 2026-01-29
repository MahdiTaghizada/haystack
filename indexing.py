import os
import sys
import json
from haystack import Document
from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentCleaner, DocumentSplitter
from haystack.components.embedders import SentenceTransformersDocumentEmbedder

# Define the output path
# In Docker, we will mount a volume to /app/data
# Locally, it will create a 'data' folder if DATA_DIR is not set
output_dir = os.getenv("DATA_DIR", os.path.join(os.getcwd(), "data"))
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

INDEX_FILE_PATH = os.path.join(output_dir, "haystack_index.json")

def index_pdf(pdf_path):
    print(f"Starting indexing process for: {pdf_path}")
    print(f"Output directory: {output_dir}")
    
    if not os.path.exists(pdf_path):
        print(f"Error: The file '{pdf_path}' does not exist.")
        return

    # 1. Convert PDF to Haystack Documents
    print("1. Converting PDF...")
    converter = PyPDFToDocument()
    results = converter.run(sources=[pdf_path])
    documents = results["documents"]
    print(f"   Converted into {len(documents)} raw pages/documents.")

    # 2. Clean text (remove whitespace, header/footer noise etc.)
    print("2. Cleaning documents...")
    cleaner = DocumentCleaner()
    results = cleaner.run(documents=documents)
    documents = results["documents"]

    # 3. Split text into chunks
    print("3. Splitting documents...")
    splitter = DocumentSplitter(split_by="word", split_length=200, split_overlap=50)
    results = splitter.run(documents=documents)
    documents = results["documents"]
    print(f"   Split into {len(documents)} chunks.")

    # 4. Generate Embeddings
    print("4. Generating embeddings (this may take a moment)...")
    embedder = SentenceTransformersDocumentEmbedder(model="sentence-transformers/all-MiniLM-L6-v2")
    embedder.warm_up()
    results = embedder.run(documents=documents)
    documents = results["documents"]

    # 5. Save Documents to a JSON file on Desktop
    # We serialize the documents to a dictionary format to save locally
    print(f"5. Saving index to {INDEX_FILE_PATH}...")
    docs_to_save = [doc.to_dict() for doc in documents]
    
    try:
        with open(INDEX_FILE_PATH, "w", encoding="utf-8") as f:
            json.dump(docs_to_save, f, ensure_ascii=False, indent=2)
        print("   Success! Index saved.")
    except Exception as e:
        print(f"   Error saving file: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python indexing.py <path_to_pdf>")
        print("Example: python indexing.py my_document.pdf")
    else:
        file_path = sys.argv[1]
        index_pdf(file_path)
