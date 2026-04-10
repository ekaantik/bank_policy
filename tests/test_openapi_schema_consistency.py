"""
OpenAPI schema consistency tests.

Enforces two guarantees:
  1. Internal/debug routers (sessions, comparison_api, tools)
     are ABSENT from the public OpenAPI schema served by the FastAPI app.
  2. All expected public routers (policies, comparisons, question-comparisons, health)
     ARE present in the schema as tag groups.

This turns the README statement "internal endpoints are not in the OpenAPI schema"
into an executable contract that will fail CI if the routers are accidentally
re-exposed.
"""
import pytest
from fastapi.testclient import TestClient

from app.fastapi_app import app


@pytest.fixture(scope="module")
def openapi_schema():
    """Fetch and cache the OpenAPI schema once for the whole module."""
    with TestClient(app) as client:
        response = client.get("/openapi.json")
    assert response.status_code == 200, "OpenAPI schema must be reachable"
    return response.json()


# ── Internal routers must be absent ──────────────────────────────────────────

class TestInternalRoutersAbsentFromSchema:
    """
    `/sessions`, `/compare` (legacy one-shot), and `/tools` must not appear
    anywhere in the paths of the public OpenAPI schema.
    """

    def test_sessions_routes_not_in_schema(self, openapi_schema):
        paths = openapi_schema.get("paths", {})
        session_paths = [p for p in paths if p.startswith("/sessions")]
        assert session_paths == [], (
            f"/sessions routes must not appear in public schema, found: {session_paths}"
        )

    def test_legacy_compare_policies_not_in_schema(self, openapi_schema):
        paths = openapi_schema.get("paths", {})
        legacy_paths = [p for p in paths if p.startswith("/compare")]
        assert legacy_paths == [], (
            f"/compare routes must not appear in public schema, found: {legacy_paths}"
        )

    def test_tools_routes_not_in_schema(self, openapi_schema):
        paths = openapi_schema.get("paths", {})
        tools_paths = [p for p in paths if p.startswith("/tools")]
        assert tools_paths == [], (
            f"/tools routes must not appear in public schema, found: {tools_paths}"
        )


# ── Public routers must be present ───────────────────────────────────────────

class TestPublicRoutersPresentInSchema:
    """
    The primary and secondary public workflows must all appear in the schema.
    """

    def test_policies_routes_present(self, openapi_schema):
        paths = openapi_schema.get("paths", {})
        policy_paths = [p for p in paths if p.startswith("/policies")]
        assert policy_paths, "At least one /policies route must be in the public schema"

    def test_comparisons_routes_present(self, openapi_schema):
        paths = openapi_schema.get("paths", {})
        comparison_paths = [p for p in paths if p.startswith("/comparisons")]
        assert comparison_paths, "At least one /comparisons route must be in the public schema"

    def test_question_comparisons_routes_present(self, openapi_schema):
        paths = openapi_schema.get("paths", {})
        qc_paths = [p for p in paths if p.startswith("/question-comparisons")]
        assert qc_paths, (
            "At least one /question-comparisons route must be in the public schema. "
            "If it is missing, the router is not registered or include_in_schema was wrongly set."
        )

    def test_health_route_present(self, openapi_schema):
        paths = openapi_schema.get("paths", {})
        has_health = any(p in ("/health", "/") for p in paths)
        assert has_health, "A /health (or root) endpoint must be in the public schema"


# ── Tag group consistency ─────────────────────────────────────────────────────

class TestTagGroupConsistency:
    """
    Verifies that the expected logical tag groups appear in the schema.
    Tags drive the Swagger UI grouping and generated SDK namespaces.
    """

    def _tags_in_schema(self, openapi_schema) -> set:
        tags = set()
        for path_item in openapi_schema.get("paths", {}).values():
            for operation in path_item.values():
                if isinstance(operation, dict):
                    for tag in operation.get("tags", []):
                        tags.add(tag)
        return tags

    def test_policies_tag_present(self, openapi_schema):
        assert "policies" in self._tags_in_schema(openapi_schema), (
            "Expected 'policies' tag in OpenAPI schema"
        )

    def test_comparisons_tag_present(self, openapi_schema):
        assert "comparisons" in self._tags_in_schema(openapi_schema), (
            "Expected 'comparisons' tag in OpenAPI schema"
        )

    def test_question_comparisons_tag_present(self, openapi_schema):
        assert "question-comparisons" in self._tags_in_schema(openapi_schema), (
            "Expected 'question-comparisons' tag in OpenAPI schema. "
            "The secondary audit router must be registered as a public route."
        )

    def test_sessions_tag_absent(self, openapi_schema):
        """The legacy 'sessions' tag must not appear — it is an internal-only router."""
        assert "sessions" not in self._tags_in_schema(openapi_schema), (
            "Tag 'sessions' must NOT appear in the public schema — "
            "the router should be registered with include_in_schema=False"
        )
