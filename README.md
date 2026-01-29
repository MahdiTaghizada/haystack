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

## Dual Server Setup (2 Servers)

**Scenario**:
*   **Server 1**: Runs this Haystack application (Docker).
*   **Server 2**: Runs Ollama.

**Configuration Steps**:

1.  **On Server 2 (Ollama)**:
    *   Find the server's IP address (e.g., `192.168.1.50`).
    *   Start Ollama allowing external connections:
        ```bash
        OLLAMA_HOST=0.0.0.0 ollama serve
        ```
    *   *Important*: Ensure your firewall (ufw, iptables) allows traffic on port `11434`.

2.  **On Server 1 (Haystack App)**:
    *   Open `docker-compose.yml`.
    *   Find the `OLLAMA_URL` environment variable.
    *   Replace `host.docker.internal` with Server 2's IP address.
    
    Example `docker-compose.yml` change:
    ```yaml
    environment:
      - OLLAMA_URL=http://192.168.1.50:11434/api/generate
    ```
    *   Rebuild/Run: `docker-compose run ...`
