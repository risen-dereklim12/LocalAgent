"""Unit tests for Gemma Local Inference Service using Pytest."""

from unittest.mock import MagicMock, patch
import pytest
import torch
from fastapi.testclient import TestClient


from config import AppConfig
from exceptions import InferenceException, QuantizationConfigException
from gemma_service import GemmaModelService, QuantizationConfigBuilder
from main import app
from schemas import GenerationRequest, GenerationResponse, Message


def test_config_validation():
    """Test AppConfig validation logic."""
    config = AppConfig(quantization_type="4bit", compute_dtype="bfloat16")
    config.validate()

    with pytest.raises(ValueError, match="Invalid quantization_type"):
        invalid_config = AppConfig(quantization_type="invalid_quant")
        invalid_config.validate()

    with pytest.raises(ValueError, match="Invalid compute_dtype"):
        invalid_dtype_config = AppConfig(compute_dtype="invalid_dtype")
        invalid_dtype_config.validate()


def test_schemas_validation():
    """Test Pydantic schema contracts."""
    req = GenerationRequest(
        prompt="Hello world",
        max_new_tokens=100,
        temperature=0.5,
    )
    assert req.prompt == "Hello world"
    assert req.max_new_tokens == 100

    msg = Message(role="user", content="Hi")
    chat_req = GenerationRequest(messages=[msg])
    assert len(chat_req.messages) == 1
    assert chat_req.messages[0].role == "user"

    resp = GenerationResponse(
        generated_text="Response text",
        model_id="google/gemma-4-E2B-it",
        prompt_tokens=10,
        generated_tokens=20,
        execution_time_seconds=0.15,
    )
    assert resp.generated_text == "Response text"
    assert resp.execution_time_seconds == 0.15


def test_quantization_config_builder():
    """Test QuantizationConfigBuilder factory outputs."""
    config_none = QuantizationConfigBuilder.build_config("none", "bfloat16")
    assert config_none is None

    config_4bit = QuantizationConfigBuilder.build_config("4bit", "bfloat16")
    assert config_4bit is not None
    assert config_4bit.load_in_4bit is True
    assert config_4bit.bnb_4bit_quant_type == "nf4"

    config_8bit = QuantizationConfigBuilder.build_config("8bit", "float16")
    assert config_8bit is not None
    assert config_8bit.load_in_8bit is True

    with pytest.raises(QuantizationConfigException):
        QuantizationConfigBuilder.build_config("unsupported_type", "bfloat16")


def test_gemma_service_initialization():
    """Test service initialization state."""
    service = GemmaModelService(config=AppConfig())
    assert service.is_loaded is False

    metadata = service.get_metadata()
    assert metadata.model_id == "google/gemma-4-E2B-it"
    assert metadata.quantization_type == "4bit"
    assert metadata.is_loaded is False


def test_format_prompt():
    """Test prompt formatting for plain text and chat messages."""
    service = GemmaModelService()

    # Plain text prompt (formatted as user turn fallback when tokenizer not loaded)
    req_text = GenerationRequest(prompt="Write a poem.")
    formatted_text = service.format_prompt(req_text)
    assert "<start_of_turn>user\nWrite a poem.<end_of_turn>" in formatted_text
    assert "<start_of_turn>model\n" in formatted_text

    # Chat messages fallback prompt formatting
    msgs = [
        Message(role="user", content="Hello"),
        Message(role="assistant", content="Hi there"),
        Message(role="user", content="How are you?"),
    ]
    req_chat = GenerationRequest(messages=msgs)
    formatted = service.format_prompt(req_chat)
    assert "<start_of_turn>user\nHello<end_of_turn>" in formatted
    assert "<start_of_turn>model\n" in formatted



def test_unloaded_service_raises_inference_exception():
    """Test that text generation fails when model is not loaded."""
    service = GemmaModelService()
    req = GenerationRequest(prompt="Test prompt")
    with pytest.raises(InferenceException, match="Model is not loaded"):
        service.generate_text(req)


@patch("gemma_service.AutoTokenizer.from_pretrained")
@patch("gemma_service.AutoModelForCausalLM.from_pretrained")
def test_mock_generation(mock_model_cls, mock_tokenizer_cls):
    """Test end-to-end service generation flow using mocks."""
    mock_inputs = MagicMock()
    mock_inputs.input_ids = torch.tensor([[101, 102, 103, 104, 105]])
    mock_inputs.to.return_value = mock_inputs

    mock_tokenizer = MagicMock()
    mock_tokenizer.eos_token_id = 1
    mock_tokenizer.return_value = mock_inputs
    mock_tokenizer.decode.return_value = "Mocked generated output"

    mock_model = MagicMock()
    mock_model.device = "cpu"
    mock_model.to.return_value = mock_model
    mock_model.generate.return_value = torch.tensor([[101, 102, 103, 104, 105, 201, 202, 203]])


    mock_tokenizer_cls.return_value = mock_tokenizer
    mock_model_cls.return_value = mock_model

    service = GemmaModelService(config=AppConfig())
    service.load_model()
    assert service.is_loaded is True

    req = GenerationRequest(prompt="Hello", max_new_tokens=20)
    response = service.generate_text(req)

    assert response.generated_text == "Mocked generated output"
    assert response.model_id == "google/gemma-4-E2B-it"
    assert response.prompt_tokens == 5
    assert response.generated_tokens == 3



def test_fastapi_endpoints():
    """Test FastAPI application endpoints."""
    client = TestClient(app)

    # Health endpoint
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data

    # Model info endpoint
    response = client.get("/api/v1/model-info")
    assert response.status_code == 200
    data = response.json()
    assert data["quantization_type"] == "4bit"
    assert data["max_memory_gb"] == 16
