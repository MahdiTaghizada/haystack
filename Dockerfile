FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies (needed for some python packages)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Set environment variables
ENV DATA_DIR=/app/data
ENV OLLAMA_URL=http://host.docker.internal:11434/api/generate

# Create data directory
RUN mkdir -p /app/data

# Default command (can be overridden)
CMD ["python", "rag.py", "Hello World"]
