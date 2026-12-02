"""FastAPI routes for Grounded Policy Question Answering (Phase 8)."""

import time
from typing import Any, Dict, List
from fastapi import APIRouter, Depends, status

from app.api.dependencies import (
    SchoolContext,
    Settings,
    get_school_context,
    get_settings,
)
from app.core.logging_utils import format_log_msg, get_request_id, sanitize_log_text
from app.logging_config import get_logger
from app.modules.context.router import get_context_service
from app.modules.context.service import ContextService
from app.modules.generation.provider import AzureOpenAIChatProvider
from app.modules.generation.schemas import AnswerRequest, AnswerResponse
from app.modules.generation.service import AnswerService
from app.schemas.common import ApiResponse, current_utc_time

router = APIRouter(tags=["Query & Answering"])
logger = get_logger(__name__)


def get_answer_service(
    context_service: ContextService = Depends(get_context_service),
    settings: Settings = Depends(get_settings),
) -> AnswerService:
    """Dependency provider for AnswerService with configured Azure OpenAI LLM provider."""
    llm_provider = AzureOpenAIChatProvider(
        endpoint=settings.AZURE_OPENAI_ENDPOINT,
        api_key=settings.AZURE_OPENAI_API_KEY,
        api_version=settings.AZURE_OPENAI_API_VERSION,
        deployment_name=settings.AZURE_OPENAI_CHAT_DEPLOYMENT,
        temperature=settings.AZURE_OPENAI_CHAT_TEMPERATURE,
        max_tokens=settings.AZURE_OPENAI_CHAT_MAX_TOKENS,
        timeout_seconds=settings.AZURE_OPENAI_TIMEOUT_SECONDS,
    )
    return AnswerService(
        context_service=context_service,
        llm_provider=llm_provider,
    )


@router.post(
    "/answer",
    response_model=ApiResponse[AnswerResponse],
    status_code=status.HTTP_200_OK,
    summary="Grounded Policy Question Answering",
    description="Executes the full RAG pipeline: Retrieval ➔ Reranking ➔ Context Assembly ➔ Grounded LLM Generation ➔ Citation Validation.",
)
async def generate_policy_answer(
    request: AnswerRequest,
    school_context: SchoolContext = Depends(get_school_context),
    service: AnswerService = Depends(get_answer_service),
    settings: Settings = Depends(get_settings),
) -> ApiResponse[AnswerResponse]:
    """Generate an authoritative, strictly-grounded HR policy answer with validated source citations."""
    req_id = get_request_id()
    start_time = time.perf_counter()
    timestamp_str = current_utc_time().isoformat()

    divider = "-" * 72
    logger.info("\n%s\n[NEW QUESTION] request_id=%s\n%s", divider, req_id, divider)

    start_kwargs: Dict[str, Any] = {
        "timestamp": timestamp_str,
        "school_id": school_context.school_id or "unspecified",
    }
    if settings.LOG_QA_CONTENT:
        start_kwargs["question"] = f'"{sanitize_log_text(request.question, settings.LOG_QA_MAX_QUESTION_LENGTH)}"'
    else:
        start_kwargs["question_length"] = len(request.question or "")

    logger.info(format_log_msg(module="qa_pipeline", status="started", request_id=req_id, **start_kwargs))

    try:
        response = await service.generate_answer(request, school_context)
        duration_ms = (time.perf_counter() - start_time) * 1000.0

        # Determine pipeline status: greeting, success, insufficient_evidence, empty, failed
        if response.status == "greeting":
            pipeline_status = "greeting"
        elif response.context_tokens == 0:
            pipeline_status = "empty"
        elif response.insufficient_evidence:
            pipeline_status = "insufficient_evidence"
        else:
            pipeline_status = "success"

        citations_list = [c.citation_label for c in (response.citations or [])]
        citations_str = f"[{', '.join(citations_list)}]" if citations_list else "[]"
        ans_len = len(response.answer or "")

        comp_kwargs: Dict[str, Any] = {
            "pipeline_status": pipeline_status,
            "duration_ms": duration_ms,
            "citations": citations_str,
            "citations_count": len(citations_list),
            "response_length": ans_len,
            "context_tokens": response.context_tokens,
        }
        if settings.LOG_QA_CONTENT:
            comp_kwargs["answer"] = f'"{sanitize_log_text(response.answer, settings.LOG_QA_MAX_ANSWER_LENGTH)}"'
        else:
            comp_kwargs["answer_length"] = ans_len

        logger.info(
            format_log_msg(
                module="qa_pipeline",
                status="completed",
                request_id=req_id,
                **comp_kwargs,
            )
        )
        return ApiResponse(
            success=True,
            data=response,
        )
    except Exception as exc:
        duration_ms = (time.perf_counter() - start_time) * 1000.0
        logger.error(
            format_log_msg(
                module="qa_pipeline",
                status="failed",
                pipeline_status="failed",
                duration_ms=duration_ms,
                request_id=req_id,
                error=sanitize_log_text(str(exc), 300),
            )
        )
        raise
