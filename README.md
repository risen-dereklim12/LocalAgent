# Gemma Local Inference API Service

A high-performance, local LLM inference application for **Gemma 4 E2B** (quantized for 16GB memory budgets) built using Hugging Face `transformers`, PyTorch, and FastAPI.

Optimized for **Apple Silicon (M1/M2/M3/M4 Metal GPU)**, **NVIDIA CUDA GPUs**, and **CPU** environments following strict Object-Oriented Architecture and PEP 8 guidelines.

---

## Features

- **Hardware Acceleration**: Automatic Metal GPU (`mps`) detection for Apple Silicon MacBooks and CUDA acceleration for NVIDIA GPUs.
- **Quantization Support**: 4-bit (BitsAndBytes NF4), 8-bit, and half-precision (`float16`/`bfloat16`) modes optimized for 16GB memory.
- **FastAPI Endpoints**: Production-ready REST endpoints for text generation, model metadata, and health checks.
- **Gemma Turn Formatting**: Native support for single-turn prompts and multi-turn chat messages using `<start_of_turn>` templates.
- **Automated Startup & Warmup**: One-click startup script with virtual environment auto-creation and GPU shader pre-compilation.

---

## Quick Start

### 1. Start the Server

Run the startup script from the root directory or inside the `.bin` folder:

```bash
./.bin/start_server.sh
```

> **Note**: On first launch, the script will automatically create a Python virtual environment (`.venv`), install dependencies from `requirements.txt`, setup `.env` from `.env.example`, pre-load model weights, and warm up GPU shaders.

### 2. Send a Generation Request

In a new terminal window, execute the sample request script:

```bash
./.bin/sample_request.sh
```

Or make a direct `curl` request:

```bash
curl -X POST "http://localhost:8003/api/v1/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Explain quantum computing in two sentences.",
    "max_new_tokens": 64,
    "temperature": 0.7
  }'
```

---

## Environment Configuration (`.env`)

Create or edit your `.env` file (copied automatically from `.env.example` on first run):

```env
# Model Settings (default: google/gemma-4-E2B-it)
MODEL_ID=google/gemma-4-E2B-it

# Quantization Configuration (options: 4bit, 8bit, none)
QUANTIZATION_TYPE=4bit

# Compute Precision (options: float16, bfloat16, float32)
COMPUTE_DTYPE=float16

# Default Generation Parameters
MAX_NEW_TOKENS=512
TEMPERATURE=0.7
TOP_P=0.95

# Hardware Allocation (auto, mps, cuda, cpu)
DEVICE_MAP=auto
MAX_MEMORY_GB=16

# Hugging Face Access Token (Required for gated models)
HF_TOKEN=your_huggingface_token_here
```

---

## API Reference

### 1. `POST /api/v1/generate`
Generates text output from a text prompt or chat message history.

**Request Body (JSON):**
```json
{
  "prompt": "Who was Albert Einstein?",
  "max_new_tokens": 128,
  "temperature": 0.7,
  "top_p": 0.95
}
```

**Chat History Example:**
```json
{
  "messages": [
    {"role": "user", "content": "Hello!"},
    {"role": "assistant", "content": "Hi there! How can I help you?"},
    {"role": "user", "content": "What is relativity?"}
  ],
  "max_new_tokens": 128
}
```

**Response (JSON):**
```json
{
  "generated_text": "Albert Einstein was a theoretical physicist...",
  "model_id": "google/gemma-4-E2B-it",
  "prompt_tokens": 14,
  "generated_tokens": 128,
  "execution_time_seconds": 2.15
}
```

---

### 2. `GET /api/v1/model-info`
Returns model metadata and hardware configuration status.

**Response (JSON):**
```json
{
  "model_id": "google/gemma-4-E2B-it",
  "quantization_type": "4bit",
  "compute_dtype": "float16",
  "device_map": "mps",
  "max_memory_gb": 16,
  "is_loaded": true
}
```

---

### 3. `GET /api/v1/health`
Health check endpoint.

**Response (JSON):**
```json
{
  "status": "ok",
  "model_loaded": true,
  "version": "1.0.0"
}
```

---

## Running Unit Tests

Execute the Pytest test suite using the virtual environment:

```bash
.venv/bin/pytest test_gemma_service.py -v
```

---

## Project Structure

```text
LocalAgent/
├── .bin/
│   ├── sample_request.sh      # Sample curl script for API testing
│   └── start_server.sh        # One-click server launcher script
├── config.py                  # Dataclass application configuration loader
├── exceptions.py              # Custom domain exception hierarchy
├── gemma_service.py           # Model lifecycle & inference OOP service
├── main.py                    # FastAPI REST application entry point
├── requirements.txt           # Dependency specifications
├── schemas.py                 # Pydantic request/response data contracts
├── test_gemma_service.py      # Pytest test suite
├── .env.example               # Reference environment variables
└── README.md                  # Project documentation
```
