"""Pydantic schemas for API requests, responses, and data contracts."""

from typing import List, Optional
from pydantic import BaseModel, Field


class Message(BaseModel):
    """Chat message schema for structured prompt formatting."""
    role: str = Field(..., description="Role of the message author, e.g., 'user', 'assistant', or 'system'")
    content: str = Field(..., description="Text content of the message")


class GenerationRequest(BaseModel):
    """Request payload for text generation."""
    prompt: Optional[str] = Field(None, description="Plain text prompt for single-turn generation")
    messages: Optional[List[Message]] = Field(None, description="Multi-turn chat history messages")
    max_new_tokens: Optional[int] = Field(512, ge=1, le=4096, description="Maximum number of tokens to generate")
    temperature: Optional[float] = Field(0.7, ge=0.0, le=2.0, description="Sampling temperature")
    top_p: Optional[float] = Field(0.95, ge=0.0, le=1.0, description="Top-p nucleus sampling probability")
    do_sample: Optional[bool] = Field(True, description="Whether to use sampling for generation")


class GenerationResponse(BaseModel):
    """Response payload for text generation."""
    generated_text: str = Field(..., description="Model output response")
    model_id: str = Field(..., description="Hugging Face model ID used")
    prompt_tokens: int = Field(0, description="Number of input prompt tokens")
    generated_tokens: int = Field(0, description="Number of output tokens generated")
    execution_time_seconds: float = Field(..., description="Time taken to process inference in seconds")


class ModelMetadata(BaseModel):
    """Metadata detailing loaded model status and hardware allocation."""
    model_id: str
    quantization_type: str
    compute_dtype: str
    device_map: str
    max_memory_gb: int
    is_loaded: bool


class HealthResponse(BaseModel):
    """Health check status response."""
    status: str
    model_loaded: bool
    version: str = "1.0.0"
