"""Compatibility coverage for the REST API server.

These tests lock down the self-hosted endpoints that platform-compatible
clients depend on: auth header variants, CORS preflight, v1/v2 routes, and
env-driven model configuration.
"""

import importlib
import os
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("fastapi", reason="fastapi not installed")

from fastapi.testclient import TestClient


@pytest.fixture
def _mock_memory():
    mock_instance = MagicMock()
    mock_instance.get.return_value = {"id": "mem-1", "memory": "existing memory", "user_id": "alice"}
    mock_instance.get_all.return_value = [
        {"id": "mem-1", "memory": "existing memory", "user_id": "alice"},
        {"id": "mem-2", "memory": "another memory", "user_id": "alice"},
    ]
    mock_instance.add.return_value = {"results": [{"id": "mem-3", "event": "ADD", "memory": "stored"}]}
    mock_instance.search.return_value = {"results": [{"id": "mem-1", "memory": "existing memory", "rerank_score": 0.91}]}
    mock_instance.update.return_value = {"message": "Memory updated"}
    mock_instance.history.return_value = [{"id": "mem-1", "old_memory": "old", "new_memory": "new"}]
    mock_instance.delete.return_value = None
    mock_instance.delete_all.return_value = {"message": "Memories deleted"}
    mock_instance.reset.return_value = None

    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-openai-key"}):
        with patch("mem0.Memory.from_config", return_value=mock_instance):
            yield mock_instance


def _load_server(env_overrides: dict):
    import server.main as server_main

    with patch.dict(os.environ, env_overrides, clear=False):
        importlib.reload(server_main)
    return server_main


class TestServerCompatibility:
    API_KEY = "compat-test-key-123456"

    @pytest.fixture(autouse=True)
    def _setup(self, _mock_memory):
        self.server_main = _load_server(
            {
                "ADMIN_API_KEY": self.API_KEY,
                "OPENAI_API_KEY": "test-openai-key",
                "OPENAI_BASE_URL": "https://mem0.example.invalid/v1",
                "LLM_MODEL": "example-llm",
                "EMBEDDER_MODEL": "example-embedder",
                "EMBEDDING_DIMS": "3072",
            }
        )
        self.client = TestClient(self.server_main.app)
        self.mock = _mock_memory

    def test_env_driven_llm_embedder_and_reranker_config(self):
        cfg = self.server_main.DEFAULT_CONFIG
        assert cfg["llm"]["config"]["model"] == "example-llm"
        assert cfg["llm"]["config"]["openai_base_url"] == "https://mem0.example.invalid/v1"
        assert cfg["embedder"]["config"]["model"] == "example-embedder"
        assert cfg["embedder"]["config"]["embedding_dims"] == 3072
        assert cfg["vector_store"]["config"]["embedding_model_dims"] == 3072
        assert cfg["reranker"]["provider"] == "llm_reranker"
        assert cfg["reranker"]["config"]["provider"] == "openai"
        assert cfg["reranker"]["config"]["llm"]["config"]["openai_base_url"] == "https://mem0.example.invalid/v1"

    def test_authorization_token_header_is_accepted(self):
        resp = self.client.get(
            "/v1/memories/mem-1/",
            headers={"Authorization": f"Token {self.API_KEY}"},
        )
        assert resp.status_code == 200
        assert resp.json()["id"] == "mem-1"

    def test_authorization_bearer_header_is_accepted(self):
        resp = self.client.get(
            "/v1/memories/mem-1/",
            headers={"Authorization": f"Bearer {self.API_KEY}"},
        )
        assert resp.status_code == 200

    def test_cors_preflight_works_for_platform_routes(self):
        resp = self.client.options(
            "/v2/memories/search/",
            headers={
                "Origin": "https://client.example.invalid",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        assert resp.status_code == 200
        assert resp.headers["access-control-allow-origin"] == "*"

    def test_v1_list_route_returns_count_wrapper(self):
        resp = self.client.get(
            "/v1/memories/",
            params={"user_id": "alice"},
            headers={"X-API-Key": self.API_KEY},
        )
        assert resp.status_code == 200
        assert resp.json()["count"] == 2
        assert len(resp.json()["results"]) == 2

    def test_v2_search_route_flattens_results(self):
        resp = self.client.post(
            "/v2/memories/search/",
            headers={"X-API-Key": self.API_KEY},
            json={"query": "memory", "filters": {"user_id": "alice"}, "top_k": 3, "threshold": 0},
        )
        assert resp.status_code == 200
        assert resp.json()[0]["id"] == "mem-1"
        _, kwargs = self.mock.search.call_args
        assert kwargs["limit"] == 3
        assert kwargs["threshold"] == 0
        assert kwargs["user_id"] == "alice"

    def test_v1_update_supports_metadata_only_payload(self):
        resp = self.client.put(
            "/v1/memories/mem-1/",
            headers={"X-API-Key": self.API_KEY},
            json={"metadata": {"source": "compat-test"}},
        )
        assert resp.status_code == 200
        self.mock.get.assert_called_with("mem-1")
        self.mock.update.assert_called_with(
            memory_id="mem-1",
            data="existing memory",
            metadata={"source": "compat-test"},
        )

    def test_ping_and_org_compat_routes_exist(self):
        ping_resp = self.client.get("/v1/ping/", headers={"X-API-Key": self.API_KEY})
        assert ping_resp.status_code == 200
        assert ping_resp.json()["status"] == "ok"

        org_resp = self.client.get(
            "/api/v1/orgs/organizations/",
            headers={"X-API-Key": self.API_KEY},
        )
        assert org_resp.status_code == 200
        assert org_resp.json() == []
