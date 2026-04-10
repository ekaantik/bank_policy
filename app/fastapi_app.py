"""
FastAPI ASGI entry — policy comparison API on port 8000 by default.

Coexists with Flask QA RAG in app/app.py (port 5000). Run::

    uv run uvicorn app.fastapi_app:app --reload --port 8000

OpenAPI: GET /docs
"""
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create one shared MistralConfig when the API key is available (DI)."""
    from .common.llm_client import load_mistral_config_optional

    app.state.mistral_config = load_mistral_config_optional()
    yield


def create_fastapi_app() -> FastAPI:
    application = FastAPI(
        title="Policy Compliance API",
        description=(
            "Policy registry, hierarchical segment comparison, semantic search, "
            "and compliance gap analysis for bank-vendor policy contracts.\n\n"
            "**Primary flow**: `POST /policies` → `POST /policies/{id}/versions` → `POST /comparisons`\n\n"
            "**Secondary audit flow** (optional): "
            "`POST /question-comparisons` → `GET /question-comparisons/{job_id}/questions` "
            "→ `GET /question-comparisons/{job_id}/answers` → `GET /question-comparisons/{job_id}/gaps`\n\n"
            "*Legacy session flow (`/sessions`) is retained for internal debugging only "
            "and does not appear in this schema.*"
        ),
        version="2.0.0",
        lifespan=lifespan,
    )

    # ── v2 Public endpoints ────────────────────────────────────────────────────
    from .views.policies_api import router as policies_router
    from .views.comparisons_api import router as comparisons_router
    from .views.question_comparisons_api import router as question_comparisons_router
    from .views.system_api import router as system_router

    # ── Legacy / debug endpoints (hidden from public OpenAPI schema) ───────────
    from .views.comparison_api import router as comparison_router
    from .views.tools_api import router as tools_router
    from .views.sessions_api import router as sessions_router

    # Public routes — appear in /docs
    application.include_router(policies_router)
    application.include_router(comparisons_router)
    application.include_router(question_comparisons_router)
    application.include_router(system_router)

    # Internal/debug routes — callable but hidden from /docs and generated clients
    application.include_router(comparison_router, include_in_schema=False)
    application.include_router(tools_router,      include_in_schema=False)
    application.include_router(sessions_router,   include_in_schema=False)

    return application


app = create_fastapi_app()
