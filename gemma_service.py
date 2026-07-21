"""Service class encapsulating Gemma model loading, quantization, and inference."""

import gc
import logging
import time
from typing import Any, Dict, Optional


import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from config import AppConfig
from exceptions import InferenceException, ModelLoadingException, QuantizationConfigException
from schemas import GenerationRequest, GenerationResponse, Message, ModelMetadata

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QuantizationConfigBuilder:
    """Factory builder for Hugging Face BitsAndBytesConfig."""

    @staticmethod
    def build_config(quantization_type: str, compute_dtype_str: str) -> Optional[BitsAndBytesConfig]:
        """Construct BitsAndBytesConfig for 4-bit or 8-bit quantization optimized for 16GB memory limits.

        Args:
            quantization_type: '4bit', '8bit', or 'none'.
            compute_dtype_str: Compute precision ('bfloat16', 'float16', or 'float32').

        Returns:
            Configured BitsAndBytesConfig object or None.
        """
        if quantization_type == "none":
            return None

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        compute_dtype = dtype_map.get(compute_dtype_str, torch.bfloat16)

        try:
            if quantization_type == "4bit":
                logger.info("Configuring NF4 4-bit quantization with compute dtype %s", compute_dtype_str)
                return BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                    llm_int8_enable_fp32_cpu_offload=True,
                )
            elif quantization_type == "8bit":
                logger.info("Configuring 8-bit quantization")
                return BitsAndBytesConfig(
                    load_in_8bit=True,
                    llm_int8_enable_fp32_cpu_offload=True,
                )
            else:
                raise QuantizationConfigException(f"Unsupported quantization type: {quantization_type}")
        except Exception as exc:
            logger.error("Failed to build BitsAndBytesConfig: %s", exc)
            raise QuantizationConfigException(f"Quantization setup failed: {str(exc)}") from exc


class GemmaModelService:
    """Service layer managing Gemma model lifecycle and inference requests."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        """Initialize the model service with configuration.

        Args:
            config: Application configuration instance.
        """
        self._config = config or AppConfig()
        self._config.validate()
        self._tokenizer: Optional[AutoTokenizer] = None
        self._model: Optional[AutoModelForCausalLM] = None
        self._is_loaded: bool = False

    @property
    def is_loaded(self) -> bool:
        """Check if the model and tokenizer are successfully loaded."""
        return self._is_loaded

    def load_model(self) -> None:
        """Load tokenizer and Gemma model from Hugging Face Hub with device-aware quantization and fallback."""
        try:
            logger.info("Loading tokenizer for model: %s", self._config.model_id)
            self._tokenizer = AutoTokenizer.from_pretrained(
                self._config.model_id,
                token=self._config.hf_token,
                trust_remote_code=True,
            )

            is_cuda_available = torch.cuda.is_available()
            is_mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

            dtype_map = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }
            # On Apple Silicon MPS, float16 runs at native hardware GPU speed
            if is_mps_available and self._config.compute_dtype == "bfloat16":
                logger.info("Apple MPS GPU detected: automatically using float16 precision for Metal hardware acceleration.")
                torch_dtype = torch.float16
            else:
                torch_dtype = dtype_map.get(self._config.compute_dtype, torch.float16)

            # Determine optimal device allocation
            device_map = self._config.device_map
            if device_map == "auto" and not is_cuda_available and is_mps_available:
                device_map = "mps"

            quantization_config = QuantizationConfigBuilder.build_config(
                self._config.quantization_type,
                self._config.compute_dtype,
            )

            logger.info(
                "Loading model %s (Quantization: %s, Device Map: %s)",
                self._config.model_id,
                self._config.quantization_type,
                device_map,
            )

            if is_cuda_available:
                logger.info("CUDA GPU detected. Loading model with device_map=%s", self._config.device_map)
                kwargs: Dict[str, Any] = {
                    "pretrained_model_name_or_path": self._config.model_id,
                    "device_map": self._config.device_map,
                    "dtype": torch_dtype,
                    "low_cpu_mem_usage": True,
                    "token": self._config.hf_token,
                    "trust_remote_code": True,
                }
                if quantization_config is not None:
                    kwargs["quantization_config"] = quantization_config
                self._model = AutoModelForCausalLM.from_pretrained(**kwargs)

            elif is_mps_available:
                logger.info(
                    "Apple Silicon GPU (MPS) detected. Loading model directly onto M3 Metal GPU (mps) in %s precision...",
                    torch_dtype,
                )
                self._model = AutoModelForCausalLM.from_pretrained(
                    self._config.model_id,
                    dtype=torch_dtype,
                    low_cpu_mem_usage=True,
                    token=self._config.hf_token,
                    trust_remote_code=True,
                ).to("mps")

            else:
                logger.info("CPU environment detected. Applying BitsAndBytes CPU offloading...")
                kwargs = {
                    "pretrained_model_name_or_path": self._config.model_id,
                    "device_map": "auto",
                    "dtype": torch_dtype,
                    "low_cpu_mem_usage": True,
                    "token": self._config.hf_token,
                    "trust_remote_code": True,
                }

                if quantization_config is not None:
                    kwargs["quantization_config"] = quantization_config
                self._model = AutoModelForCausalLM.from_pretrained(**kwargs)

            self._is_loaded = True
            logger.info(
                "Successfully loaded Gemma model %s on device: %s",
                self._config.model_id,
                getattr(self._model, "device", "unknown"),
            )

            # Warmup Metal GPU JIT kernels during startup so API requests run at full speed
            try:
                logger.info("Warming up GPU Metal shaders...")
                dummy_input = self._tokenizer("warmup", return_tensors="pt").to(self._model.device)
                with torch.inference_mode():
                    self._model.generate(**dummy_input, max_new_tokens=1, pad_token_id=self._tokenizer.eos_token_id or 1)
                logger.info("GPU Metal shader warmup complete.")
            except Exception as warmup_err:
                logger.warning("GPU warmup skipped: %s", warmup_err)

        except Exception as exc:
            self._is_loaded = False
            logger.error("Failed to load model %s: %s", self._config.model_id, exc)
            raise ModelLoadingException(f"Could not load Gemma model: {str(exc)}") from exc




    def format_prompt(self, request: GenerationRequest) -> str:
        """Format input prompt or chat messages into formatted text.

        Args:
            request: Generation request payload.

        Returns:
            Formatted prompt string.
        """
        messages = []
        if request.messages:
            messages = [{"role": msg.role, "content": msg.content} for msg in request.messages]
        elif request.prompt:
            messages = [{"role": "user", "content": request.prompt}]

        if messages and self._tokenizer and hasattr(self._tokenizer, "apply_chat_template"):
            try:
                return self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception as exc:
                logger.warning("apply_chat_template failed, using fallback turn format: %s", exc)

        if messages:
            formatted = ""
            for msg in messages:
                role = msg["role"]
                content = msg["content"]
                formatted += f"<start_of_turn>{role}\n{content}<end_of_turn>\n"
            formatted += "<start_of_turn>model\n"
            return formatted

        return request.prompt or ""

    def generate_text(self, request: GenerationRequest) -> GenerationResponse:
        """Perform text generation inference.

        Args:
            request: Generation request parameters.

        Returns:
            GenerationResponse with output text and performance metrics.
        """
        if not self._is_loaded or self._model is None or self._tokenizer is None:
            raise InferenceException("Model is not loaded. Call load_model() first.")

        formatted_prompt = self.format_prompt(request)
        if not formatted_prompt.strip():
            raise InferenceException("Prompt cannot be empty.")

        start_time = time.perf_counter()
        try:
            input_ids = self._tokenizer(formatted_prompt, return_tensors="pt").to(self._model.device)
            prompt_tokens = input_ids.input_ids.shape[1]

            max_tokens = request.max_new_tokens or self._config.max_new_tokens
            temperature = request.temperature if request.temperature is not None else self._config.temperature
            top_p = request.top_p if request.top_p is not None else self._config.top_p
            do_sample = request.do_sample if request.do_sample is not None else True

            logger.info("Starting inference generation with max_new_tokens=%d", max_tokens)

            pad_token_id = (
                self._tokenizer.pad_token_id
                if self._tokenizer.pad_token_id is not None
                else self._tokenizer.eos_token_id
            )

            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_tokens,
                "pad_token_id": pad_token_id,
                "use_cache": True,
            }

            if do_sample and temperature > 0:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
            else:
                gen_kwargs["do_sample"] = False

            with torch.inference_mode():
                output_ids = self._model.generate(**input_ids, **gen_kwargs)


            # Decode generated output (excluding input prompt tokens)
            generated_sequence = output_ids[0][prompt_tokens:]
            generated_text = self._tokenizer.decode(generated_sequence, skip_special_tokens=True)
            generated_tokens = len(generated_sequence)
            execution_time = time.perf_counter() - start_time

            return GenerationResponse(
                generated_text=generated_text,
                model_id=self._config.model_id,
                prompt_tokens=prompt_tokens,
                generated_tokens=generated_tokens,
                execution_time_seconds=round(execution_time, 4),
            )

        except Exception as exc:
            logger.error("Error during text generation: %s", exc)
            raise InferenceException(f"Text generation failed: {str(exc)}") from exc


    def get_metadata(self) -> ModelMetadata:
        """Get model metadata and current configuration status."""
        return ModelMetadata(
            model_id=self._config.model_id,
            quantization_type=self._config.quantization_type,
            compute_dtype=self._config.compute_dtype,
            device_map=self._config.device_map,
            max_memory_gb=self._config.max_memory_gb,
            is_loaded=self._is_loaded,
        )

    def unload_model(self) -> None:
        """Unload model from memory and release PyTorch GPU/CPU resources."""
        logger.info("Unloading Gemma model resources...")
        self._model = None
        self._tokenizer = None
        self._is_loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            try:
                torch.mps.empty_cache()
            except Exception:
                pass

