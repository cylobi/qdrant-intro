#!/bin/bash

echo "========================================="
echo "Setting up Ollama with BGE-M3 model"
echo "========================================="

# Check if Ollama container is running
if ! docker ps | grep -q ollama-intro; then
    echo "Error: Ollama container is not running"
    echo "Please start containers: docker-compose up -d"
    exit 1
fi

echo ""
echo "Ollama container is running. Proceeding with model setup..."
echo ""

# Pull BGE-M3 model
echo "Pulling BGE-M3 model (this may take a few minutes, ~567MB)..."
docker exec ollama-intro ollama pull bge-m3

echo ""
echo "========================================="
echo "Verifying model installation..."
echo "========================================="
docker exec ollama-intro ollama list | grep bge-m3

echo ""
echo "========================================="
echo "Setup complete!"
echo "========================================="
echo ""
echo "Test the model with:"
echo "curl http://localhost:11434/api/embeddings -d '{\"model\":\"bge-m3\",\"prompt\":\"test\"}'"
echo ""
