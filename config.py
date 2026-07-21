"""Application configuration management for local Gemma model inference."""

import os
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


@dataclass
class AppConfig:
    """Configuration settings for Gemma model inference service."""
    model_id: str = os.getenv("MODEL_ID", "google/gemma-4-E2B-it")
    quantization_type: str = os.getenv("QUANTIZATION_TYPE", "4bit")
    compute_dtype: str = os.getenv("COMPUTE_DTYPE", "float16")

    max_new_tokens: int = int(os.getenv("MAX_NEW_TOKENS", "512"))
    temperature: float = float(os.getenv("TEMPERATURE", "0.7"))
    top_p: float = float(os.getenv("TOP_P", "0.95"))
    device_map: str = os.getenv("DEVICE_MAP", "auto")
    hf_token: Optional[str] = os.getenv("HF_TOKEN", None)
    max_memory_gb: int = int(os.getenv("MAX_MEMORY_GB", "16"))

    def validate(self) -> None:
        """Validate configuration options."""
        valid_quantizations = {"4bit", "8bit", "none"}
        if self.quantization_type not in valid_quantizations:
            raise ValueError(
                f"Invalid quantization_type '{self.quantization_type}'. Must be one of {valid_quantizations}"
            )
        valid_dtypes = {"bfloat16", "float16", "float32"}
        if self.compute_dtype not in valid_dtypes:
            raise ValueError(
                f"Invalid compute_dtype '{self.compute_dtype}'. Must be one of {valid_dtypes}"
            )
