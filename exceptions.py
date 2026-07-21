"""Custom domain exceptions for the Gemma Local Inference Service."""

class LocalAgentException(Exception):
    """Base exception for all local agent errors."""
    pass


class ModelLoadingException(LocalAgentException):
    """Raised when loading the Hugging Face model or tokenizer fails."""
    pass


class InferenceException(LocalAgentException):
    """Raised when text generation or inference fails."""
    pass


class QuantizationConfigException(LocalAgentException):
    """Raised when there is an invalid quantization configuration."""
    pass
