#!/bin/bash
# Boots Ollama in the background, pulls the configured models if missing,
# then starts the Streamlit app. Used by Dockerfile.hf for Hugging Face Spaces.
set -e

echo "Starting Ollama server..."
ollama serve &
OLLAMA_PID=$!

# Wait for the Ollama API to come up
until curl -s http://localhost:11434 > /dev/null; do
    echo "Waiting for Ollama..."
    sleep 1
done

TEXT_MODEL="${OLLAMA_TEXT_MODEL:-llama3.2:1b}"
echo "Pulling text model: $TEXT_MODEL"
ollama pull "$TEXT_MODEL" || echo "WARNING: could not pull $TEXT_MODEL"

if [ "$ENABLE_VISION" = "true" ]; then
    VISION_MODEL="${OLLAMA_VISION_MODEL:-llava}"
    echo "Pulling vision model: $VISION_MODEL"
    ollama pull "$VISION_MODEL" || echo "WARNING: could not pull $VISION_MODEL"
fi

echo "Starting Streamlit..."
exec streamlit run app/main.py \
    --server.port=8501 \
    --server.address=0.0.0.0 \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false
