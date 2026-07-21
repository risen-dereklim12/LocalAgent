"""FastAPI application entry point for Gemma local inference API."""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse

from config import AppConfig
from exceptions import InferenceException, LocalAgentException, ModelLoadingException
from gemma_service import GemmaModelService
from schemas import GenerationRequest, GenerationResponse, HealthResponse, ModelMetadata

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app_config = AppConfig()
service = GemmaModelService(config=app_config)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Lifespan event handler for loading model resource on startup and cleanup on shutdown."""
    logger.info("Initializing Gemma Local Inference Service...")
    try:
        logger.info("Pre-loading model and warming up GPU on server startup...")
        service.load_model()
    except Exception as exc:
        logger.warning("Model loading on startup deferred: %s", exc)
    yield
    logger.info("Shutting down Gemma Local Inference Service...")
    service.unload_model()




app = FastAPI(
    title="Gemma 4 E2B Local Inference API",
    description="FastAPI web application for 16GB local inference using Hugging Face quantized Gemma model.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(LocalAgentException)
async def local_agent_exception_handler(request, exc: LocalAgentException):
    """Global exception handler for domain errors."""
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    if isinstance(exc, InferenceException):
        status_code = status.HTTP_400_BAD_REQUEST
    elif isinstance(exc, ModelLoadingException):
        status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return JSONResponse(
        status_code=status_code,
        content={"error": exc.__class__.__name__, "detail": str(exc)},
    )


@app.get("/api/v1/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """Check service health status and model readiness."""
    return HealthResponse(
        status="ok",
        model_loaded=service.is_loaded,
        version="1.0.0",
    )


@app.get("/api/v1/model-info", response_model=ModelMetadata, tags=["Model"])
async def get_model_info() -> ModelMetadata:
    """Retrieve model configuration and hardware allocation metadata."""
    return service.get_metadata()


@app.post("/api/v1/generate", response_model=GenerationResponse, tags=["Inference"])
async def generate_text(request: GenerationRequest) -> GenerationResponse:
    """Generate text from input prompt or conversation messages."""
    if not service.is_loaded:
        # Attempt lazy loading if not yet loaded
        try:
            service.load_model()
        except ModelLoadingException as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Model is not loaded and automatic loading failed: {str(exc)}",
            ) from exc

    return service.generate_text(request)
