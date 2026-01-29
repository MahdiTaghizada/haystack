# Haystack RAG Test Project

This project implements a simple RAG (Retrieval-Augmented Generation) pipeline using Haystack 2.x and Ollama.

## Setup

1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Ollama Setup:**
    Make sure Ollama is installed and running (`ollama serve`).
    Pull the model you want to use (default in script is `llama3`):
    ```bash
    ollama pull llama3
    ```

## Usage

### 1. Indexing (Process a PDF)
This script reads a PDF, splits it, creates embeddings, and saves the index to your Desktop (`Desktop/haystack_index.json`).

```bash
python indexing.py path/to/your/document.pdf
```
*Note: This creates `haystack_index.json` on your Desktop.*

### 2. Querying (RAG)
This script loads the index from the Desktop and answers your question using Ollama.

```bash
python rag.py "What is the main topic of the document?"
```

You can also specify a different model if you are not using `llama3`:
```bash
python rag.py "Question here" mistral
```
