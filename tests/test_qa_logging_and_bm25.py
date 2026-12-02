"""Tests for QA Question & Answer Logging, Request ID Consistency, and BM25 Health Diagnostics."""

import json
import logging
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.dependencies import SchoolContext, get_school_context, get_settings
from app.config import Settings
from app.core.exceptions import GenerationException
from app.core.logging_utils import (
    clear_request_id,
    get_request_id,
    sanitize_log_text,
    set_request_id,
)
from app.modules.bm25.schemas import BM25ChunkRecord
from app.modules.bm25.sqlite_provider import SQLiteFTSBM25IndexProvider
from app.modules.generation.router import get_answer_service, router
from app.modules.generation.schemas import (
    AnswerRequest,
    AnswerResponse,
    CitationItem,
)
from app.modules.retrieval.filtering import PolicyScopeFilter
from app.modules.retrieval.schemas import QueryUnderstandingResult, RetrievedChunk
from app.modules.retrieval.service import RetrievalService


# ==============================================================================
# Unit Tests: Text Sanitization & Logging Safety
# ==============================================================================


def test_sanitize_log_text_newlines_and_spaces():
    """Verify newlines, carriage returns, and tabs are collapsed into single spaces."""
    raw = "What is the policy\r\nfor annual leave\tin Delhi?"
    sanitized = sanitize_log_text(raw, max_length=100)
    assert sanitized == "What is the policy for annual leave in Delhi?"
    assert "\n" not in sanitized
    assert "\r" not in sanitized
    assert "\t" not in sanitized


def test_sanitize_log_text_control_characters():
    """Verify non-printable control characters are removed."""
    raw = "Policy\x00\x08Title\x1fHere"
    sanitized = sanitize_log_text(raw, max_length=100)
    assert sanitized == "PolicyTitleHere"


def test_sanitize_log_text_truncation_with_ellipsis():
    """Verify long text is safely truncated with ellipsis."""
    raw = "A" * 150
    sanitized = sanitize_log_text(raw, max_length=50)
    assert len(sanitized) == 50
    assert sanitized.endswith("...")
    assert sanitized == "A" * 47 + "..."


def test_sanitize_log_text_empty_and_none():
    """Verify None and empty strings return empty string."""
    assert sanitize_log_text(None) == ""
    assert sanitize_log_text("") == ""
    assert sanitize_log_text("   ") == ""


# ==============================================================================
# Endpoint Tests: QA Logging at Start, Completion, and Failure
# ==============================================================================


@pytest.fixture
def qa_test_app():
    """Create test FastAPI app for testing QA question/answer logging."""
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/query")

    @app.middleware("http")
    async def request_id_middleware(request, call_next):
        req_id = request.headers.get("X-Request-ID")
        active_id = set_request_id(req_id)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = active_id
            return response
        finally:
            clear_request_id()

    return app


def test_qa_logging_success_with_content_enabled(qa_test_app, caplog):
    """Verify start and completion logs emit sanitized question and answer when LOG_QA_CONTENT=True."""
    mock_service = MagicMock()
    mock_response = AnswerResponse(
        question="What is the maternity leave entitlement?",
        answer="Eligible employees are entitled to 26 weeks paid maternity leave [Source 1].",
        citations=[
            CitationItem(
                citation_label="[Source 1]",
                citation_reference="[Source 1: Leave Policy, pages 4-5, Maternity]",
                document_id="doc-123",
                document_name="Leave Policy",
                version=1,
                page_start=4,
                page_end=5,
                heading="Maternity Leave",
            )
        ],
        insufficient_evidence=False,
        conflicting_evidence=False,
        limitations=None,
        context_tokens=350,
        model_name="gpt-4.1-mini",
        status="success",
    )
    mock_service.generate_answer = AsyncMock(return_value=mock_response)

    test_settings = Settings(LOG_QA_CONTENT=True)
    qa_test_app.dependency_overrides[get_answer_service] = lambda: mock_service
    qa_test_app.dependency_overrides[get_settings] = lambda: test_settings
    qa_test_app.dependency_overrides[get_school_context] = lambda: SchoolContext(school_id="sch-delhi-01")

    client = TestClient(qa_test_app)
    with caplog.at_level(logging.INFO):
        res = client.post(
            "/api/v1/query/answer",
            json={"question": "What is the maternity leave entitlement?"},
            headers={"X-Request-ID": "testreq1"},
        )

    assert res.status_code == 200
    qa_test_app.dependency_overrides.clear()

    # Verify structured logs
    start_logs = [r.message for r in caplog.records if "module=qa_pipeline" in r.message and "status=started" in r.message]
    comp_logs = [r.message for r in caplog.records if "module=qa_pipeline" in r.message and "status=completed" in r.message]

    assert len(start_logs) == 1
    assert "request_id=testreq1" in start_logs[0]
    assert 'question="What is the maternity leave entitlement?"' in start_logs[0]
    assert "timestamp=" in start_logs[0]

    assert len(comp_logs) == 1
    assert "request_id=testreq1" in comp_logs[0]
    assert "pipeline_status=success" in comp_logs[0]
    assert "duration_ms=" in comp_logs[0]
    assert 'answer="Eligible employees are entitled to 26 weeks' in comp_logs[0]
    assert "citations=[[Source 1]]" in comp_logs[0]
    assert "citations_count=1" in comp_logs[0]
    assert "response_length=" in comp_logs[0]


def test_qa_logging_with_content_disabled(qa_test_app, caplog):
    """Verify question and answer text are omitted when LOG_QA_CONTENT=False, logging only lengths."""
    mock_service = MagicMock()
    mock_response = AnswerResponse(
        question="What is the probation period?",
        answer="Probation period is 6 months.",
        citations=[],
        insufficient_evidence=False,
        conflicting_evidence=False,
        limitations=None,
        context_tokens=150,
        model_name="gpt-4.1-mini",
        status="success",
    )
    mock_service.generate_answer = AsyncMock(return_value=mock_response)

    test_settings = Settings(LOG_QA_CONTENT=False)
    qa_test_app.dependency_overrides[get_answer_service] = lambda: mock_service
    qa_test_app.dependency_overrides[get_settings] = lambda: test_settings
    qa_test_app.dependency_overrides[get_school_context] = lambda: SchoolContext(school_id="sch-delhi-01")

    client = TestClient(qa_test_app)
    with caplog.at_level(logging.INFO):
        res = client.post(
            "/api/v1/query/answer",
            json={"question": "What is the probation period?"},
            headers={"X-Request-ID": "testreq2"},
        )

    assert res.status_code == 200
    qa_test_app.dependency_overrides.clear()

    start_logs = [r.message for r in caplog.records if "module=qa_pipeline" in r.message and "status=started" in r.message]
    comp_logs = [r.message for r in caplog.records if "module=qa_pipeline" in r.message and "status=completed" in r.message]

    assert len(start_logs) == 1
    assert "question_length=" in start_logs[0]
    assert 'question="' not in start_logs[0]

    assert len(comp_logs) == 1
    assert "answer_length=" in comp_logs[0]
    assert 'answer="' not in comp_logs[0]


def test_qa_logging_empty_retrieval_response(qa_test_app, caplog):
    """Verify empty retrieval fast-path logs pipeline_status=empty."""
    mock_service = MagicMock()
    mock_response = AnswerResponse(
        question="What is the non-existent policy?",
        answer="The available HR policies do not provide sufficient information to answer this question.",
        citations=[],
        insufficient_evidence=True,
        conflicting_evidence=False,
        limitations="No relevant active policy documents were found.",
        context_tokens=0,
        model_name="none",
        status="insufficient_evidence",
    )
    mock_service.generate_answer = AsyncMock(return_value=mock_response)

    test_settings = Settings(LOG_QA_CONTENT=True)
    qa_test_app.dependency_overrides[get_answer_service] = lambda: mock_service
    qa_test_app.dependency_overrides[get_settings] = lambda: test_settings
    qa_test_app.dependency_overrides[get_school_context] = lambda: SchoolContext(school_id="sch-delhi-01")

    client = TestClient(qa_test_app)
    with caplog.at_level(logging.INFO):
        res = client.post(
            "/api/v1/query/answer",
            json={"question": "What is the non-existent policy?"},
            headers={"X-Request-ID": "emptyreq"},
        )

    assert res.status_code == 200
    qa_test_app.dependency_overrides.clear()

    comp_logs = [r.message for r in caplog.records if "module=qa_pipeline" in r.message and "status=completed" in r.message]
    assert len(comp_logs) == 1
    assert "pipeline_status=empty" in comp_logs[0]
    assert "citations=[]" in comp_logs[0]


def test_qa_logging_failed_request(qa_test_app, caplog):
    """Verify failed request logs failure with consistent request_id and re-raises exception."""
    mock_service = MagicMock()
    mock_service.generate_answer = AsyncMock(side_effect=GenerationException("LLM timeout"))

    test_settings = Settings(LOG_QA_CONTENT=True)
    qa_test_app.dependency_overrides[get_answer_service] = lambda: mock_service
    qa_test_app.dependency_overrides[get_settings] = lambda: test_settings
    qa_test_app.dependency_overrides[get_school_context] = lambda: SchoolContext(school_id="sch-delhi-01")

    client = TestClient(qa_test_app, raise_server_exceptions=False)
    with caplog.at_level(logging.INFO):
        res = client.post(
            "/api/v1/query/answer",
            json={"question": "Trigger failure?"},
            headers={"X-Request-ID": "failreq1"},
        )

    qa_test_app.dependency_overrides.clear()

    fail_logs = [r.message for r in caplog.records if "module=qa_pipeline" in r.message and "status=failed" in r.message]
    assert len(fail_logs) == 1
    assert "request_id=failreq1" in fail_logs[0]
    assert "pipeline_status=failed" in fail_logs[0]
    assert "error=LLM timeout" in fail_logs[0]


# ==============================================================================
# BM25 Index Health, Keyword Search & Stage Breakdown Tests
# ==============================================================================


def test_bm25_raw_matches_vs_filtered_matches(caplog):
    """Verify BM25 search separates and logs raw FTS5 matches vs filtered candidates."""
    provider = SQLiteFTSBM25IndexProvider(db_path=":memory:")

    chunks = [
        BM25ChunkRecord(
            chunk_id="chunk-delhi-1",
            document_id="doc-1",
            generation=1,
            chunk_index=0,
            content="Annual leave entitlement is 20 days per calendar year for teachers in Delhi.",
            document_name="Delhi Leave Policy",
            school_id="sch-delhi-01",
            state="Delhi",
        ),
        BM25ChunkRecord(
            chunk_id="chunk-mumbai-1",
            document_id="doc-2",
            generation=1,
            chunk_index=0,
            content="Annual leave entitlement is 25 days per calendar year for teachers in Mumbai.",
            document_name="Mumbai Leave Policy",
            school_id="sch-mumbai-02",
            state="Maharashtra",
        ),
    ]
    provider.index_chunks(chunks)

    with caplog.at_level(logging.INFO):
        # Search with school filter for Delhi: both match "leave entitlement" in FTS, but only 1 passes metadata filter
        results = provider.search(
            query="leave entitlement",
            top_k=10,
            filters={"school_id": "sch-delhi-01"},
        )

    assert len(results) == 1
    assert results[0].chunk_id == "chunk-delhi-1"
    assert provider.last_raw_matches == 2
    assert provider.last_filtered_matches == 1

    search_logs = [r.message for r in caplog.records if "module=bm25_search" in r.message]
    assert len(search_logs) == 1
    assert "raw_fts_matches=2" in search_logs[0]
    assert "filtered_matches=1" in search_logs[0]


def test_bm25_health_check_diagnostics():
    """Verify SQLite BM25 health_check returns diagnostic status, total documents, and chunk counts."""
    provider = SQLiteFTSBM25IndexProvider(db_path=":memory:")
    health_before = provider.health_check()
    assert health_before["status"] == "healthy"
    assert health_before["total_chunks"] == 0
    assert health_before["total_documents"] == 0

    chunks = [
        BM25ChunkRecord(
            chunk_id="c1",
            document_id="doc-a",
            generation=1,
            content="Probation policy details for staff.",
            document_name="Doc A",
        ),
        BM25ChunkRecord(
            chunk_id="c2",
            document_id="doc-b",
            generation=1,
            content="Medical benefits policy details.",
            document_name="Doc B",
        ),
    ]
    provider.index_chunks(chunks)

    health_after = provider.health_check()
    assert health_after["status"] == "healthy"
    assert health_after["total_chunks"] == 2
    assert health_after["total_documents"] == 2
    assert health_after["fts_indexed_rows"] == 2
    assert health_after["fts5_available"] is True


# ==============================================================================
# Retrieval Diagnostic Scope Logging (Inconsistent Retrieval Diagnosis)
# ==============================================================================


@pytest.mark.asyncio
async def test_validation_diagnostic_logging_tenant_mismatch(caplog):
    """Verify that when candidates are rejected due to tenant mismatch, diagnostic logs capture the reason and candidate schools."""
    mock_doc_repo = MagicMock()
    mock_doc_repo.get_by_id = AsyncMock(
        return_value={
            "document_id": "doc-delhi",
            "document_name": "Delhi HR Policy",
            "lifecycle_status": "active",
            "school_id": "sch-delhi-01",
            "effective_from": "2020-01-01",
            "effective_to": None,
        }
    )
    mock_idx_repo = MagicMock()
    mock_idx_repo.get_tracking_record = AsyncMock(
        return_value={
            "document_id": "doc-delhi",
            "active_generation": 1,
            "indexing_status": "indexed",
        }
    )
    mock_vec_repo = MagicMock()
    mock_emb_prov = MagicMock()

    service = RetrievalService(
        document_repo=mock_doc_repo,
        indexing_repo=mock_idx_repo,
        vector_repo=mock_vec_repo,
        embedding_provider=mock_emb_prov,
    )

    # 3 candidates from Delhi school
    raw_ids = ["c1", "c2", "c3"]
    raw_docs = ["Text 1", "Text 2", "Text 3"]
    raw_metas = [
        {"chunk_id": "c1", "document_id": "doc-delhi", "school_id": "sch-delhi-01", "generation": 1},
        {"chunk_id": "c2", "document_id": "doc-delhi", "school_id": "sch-delhi-01", "generation": 1},
        {"chunk_id": "c3", "document_id": "doc-delhi", "school_id": "sch-delhi-01", "generation": 1},
    ]
    raw_dists = [0.1, 0.2, 0.3]

    understanding = QueryUnderstandingResult(
        original_query="What is the policy?",
        normalized_query="what is the policy",
        intent="general_inquiry",
    )

    # Query with mismatched school context: sch-mumbai-02
    school_context_mismatch = SchoolContext(school_id="sch-mumbai-02")

    with caplog.at_level(logging.INFO):
        valid_chunks, _ = await service._validate_dense_candidates(
            raw_ids=raw_ids,
            raw_docs=raw_docs,
            raw_metas=raw_metas,
            raw_dists=raw_dists,
            understanding=understanding,
            school_context=school_context_mismatch,
            doc_cache={},
            tracking_cache={},
        )

    # All 3 chunks must be rejected due to tenant scope mismatch
    assert len(valid_chunks) == 0

    val_logs = [r.message for r in caplog.records if "module=dense_validation" in r.message]
    assert len(val_logs) == 1
    assert "evaluated=3" in val_logs[0]
    assert "valid_chunks=0" in val_logs[0]
    assert "rejected=3" in val_logs[0]
    assert "tenant_scope_mismatch" in val_logs[0]
    assert "query_school=sch-mumbai-02" in val_logs[0]
    assert "sch-delhi-01" in val_logs[0]
