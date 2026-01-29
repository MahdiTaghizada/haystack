# Haystack RAG Test Project (Dockerized)

This project implements a RAG pipeline using Haystack 2.x and Ollama. It can be run locally or via Docker.

## Prerequisites

1.  **Ollama**: Must be installed and running (`ollama serve`).
2.  **Pull Model**: `ollama pull llama3` (or your preferred model).
3.  **Docker**: Desktop installed.

## Setup & Running with Docker

1.  **Prepare Data**:
    Create a folder named `data` in this directory.
    Put your PDF file inside it (e.g., `data/rules.pdf`).

2.  **Build**:
    ```bash
    docker-compose build
    ```

3.  **Indexing (convert PDF to Index)**:
    Run the indexing script inside the container. Replace `rules.pdf` with your file name.
    
    ```bash
    docker-compose run --rm haystack-rag python indexing.py /app/data/rules.pdf
    ```
    *This will create `haystack_index.json` in your local `data/` folder.*

4.  **Querying (Ask Questions)**:
    Run the RAG script to ask questions.
    
    ```bash
    docker-compose run --rm haystack-rag python rag.py "What is this document about?"
    ```

## Running Locally (without Docker)

1.  Install: `pip install -r requirements.txt`
2.  Index: `python indexing.py path/to/my.pdf`
3.  Query: `python rag.py "My question"`

## Running on Linux Server

If you are running this on a Linux server where Ollama is running on the host machine:

1.  **Configure Ollama**: You must make Ollama listen on all interfaces (or the docker bridge IP) so the container can reach it. By default, it only listens on localhost.
    
    Stop Ollama and run it with:
    ```bash
    OLLAMA_HOST=0.0.0.0 ollama serve
    ```
    *(Or configure your systemd service environment variable)*

2.  **Docker Command**: The `docker-compose.yml` is already configured with `host.docker.internal:host-gateway`, so it should work automatically once Ollama is listening on 0.0.0.0.

## Company Deployment Guide (DSP Server)

Based on your infrastructure, here is the specific configuration for deploying the Haystack test on **DspServer**.

### Infrastructure Map
*   **DspServer (10.150.249.10)**: Will host this Haystack Application + Qdrant (existing).
*   **llmServer (10.150.249.12)**: Hosts the Ollama API.

### 1. Setup on DspServer (10.150.249.10)

This server already has `models` and `qdrant_storage`. We will configure the application to use the existing Qdrant instance if running, or use the local storage mapping.

1.  **Clone/Copy Project**: Copy this project folder to DspServer.
2.  **Configuration**:
    The generic `docker-compose.yml` needs to point to the specific LLM server.
    
    Update `docker-compose.yml` environment variables:
    ```yaml
    environment:
      - OLLAMA_URL=http://10.150.249.12:11434/api/generate
      # If using the existing Qdrant instance on port 6333
      - QDRANT_HOST=10.150.249.10
    ```

3.  **Run Application**:
    ```bash
    docker-compose build
    docker-compose run --rm haystack-rag python indexing.py /app/data/your_file.pdf
    ```

### 2. Using Existing Models (Offline Mode)

Since DspServer contains `models/gemma 2b embeddings` and `mpnet-base`, we can modify the code to load these local models instead of downloading them from HuggingFace.

*   **Embeddings**: Map the `/models` folder in `docker-compose.yml` and update `indexing.py` to load from that path.
*   **Qdrant**: If `qdrant_storage` is active on port 6333, we can switch `InMemoryDocumentStore` to `QdrantDocumentStore` for persistent vector storage.
