import logging
import os
import secrets
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from mem0 import Memory

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Load environment variables
load_dotenv()

ADMIN_API_KEY = os.environ.get("ADMIN_API_KEY", "")

MIN_KEY_LENGTH = 16

if not ADMIN_API_KEY:
    logging.warning(
        "ADMIN_API_KEY not set - API endpoints are UNSECURED! "
        "Set ADMIN_API_KEY environment variable for production use."
    )
else:
    if len(ADMIN_API_KEY) < MIN_KEY_LENGTH:
        logging.warning(
            "ADMIN_API_KEY is shorter than %d characters - consider using a longer key for production.",
            MIN_KEY_LENGTH,
        )
    logging.info("API key authentication enabled")

POSTGRES_HOST = os.environ.get("POSTGRES_HOST", "postgres")
POSTGRES_PORT = os.environ.get("POSTGRES_PORT", "5432")
POSTGRES_DB = os.environ.get("POSTGRES_DB", "postgres")
POSTGRES_USER = os.environ.get("POSTGRES_USER", "postgres")
POSTGRES_PASSWORD = os.environ.get("POSTGRES_PASSWORD", "postgres")
POSTGRES_COLLECTION_NAME = os.environ.get("POSTGRES_COLLECTION_NAME", "memories")

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://neo4j:7687")
NEO4J_USERNAME = os.environ.get("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "mem0graph")

MEMGRAPH_URI = os.environ.get("MEMGRAPH_URI", "bolt://localhost:7687")
MEMGRAPH_USERNAME = os.environ.get("MEMGRAPH_USERNAME", "memgraph")
MEMGRAPH_PASSWORD = os.environ.get("MEMGRAPH_PASSWORD", "mem0graph")

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL")
HISTORY_DB_PATH = os.environ.get("HISTORY_DB_PATH", "/app/history/history.db")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4.1-nano-2025-04-14")
EMBEDDER_MODEL = os.environ.get("EMBEDDER_MODEL", "text-embedding-3-small")
EMBEDDING_DIMS = int(os.environ.get("EMBEDDING_DIMS", "1536"))

LLM_CONFIG = {"api_key": OPENAI_API_KEY, "temperature": 0.2, "model": LLM_MODEL}
if OPENAI_BASE_URL:
    LLM_CONFIG["openai_base_url"] = OPENAI_BASE_URL

EMBEDDER_CONFIG = {"api_key": OPENAI_API_KEY, "model": EMBEDDER_MODEL, "embedding_dims": EMBEDDING_DIMS}
if OPENAI_BASE_URL:
    EMBEDDER_CONFIG["openai_base_url"] = OPENAI_BASE_URL

RERANKER_LLM_CONFIG = {"model": LLM_MODEL, "api_key": OPENAI_API_KEY}
if OPENAI_BASE_URL:
    RERANKER_LLM_CONFIG["openai_base_url"] = OPENAI_BASE_URL

DEFAULT_CONFIG = {
    "version": "v1.1",
    "vector_store": {
        "provider": "pgvector",
        "config": {
            "host": POSTGRES_HOST,
            "port": int(POSTGRES_PORT),
            "dbname": POSTGRES_DB,
            "user": POSTGRES_USER,
            "password": POSTGRES_PASSWORD,
            "collection_name": POSTGRES_COLLECTION_NAME,
            "embedding_model_dims": EMBEDDING_DIMS,
        },
    },
    "graph_store": {
        "provider": "neo4j",
        "config": {"url": NEO4J_URI, "username": NEO4J_USERNAME, "password": NEO4J_PASSWORD},
    },
    "llm": {"provider": "openai", "config": LLM_CONFIG},
    "embedder": {"provider": "openai", "config": EMBEDDER_CONFIG},
    "reranker": {
        "provider": "llm_reranker",
        "config": {
            "provider": "openai",
            "model": LLM_MODEL,
            "api_key": OPENAI_API_KEY,
            "llm": {"provider": "openai", "config": RERANKER_LLM_CONFIG},
        },
    },
    "history_db_path": HISTORY_DB_PATH,
}


MEMORY_INSTANCE = Memory.from_config(DEFAULT_CONFIG)

app = FastAPI(
    title="Mem0 REST APIs",
    description=(
        "A REST API for managing and searching memories for your AI Agents and Apps.\n\n"
        "## Authentication\n"
        "When the ADMIN_API_KEY environment variable is set, all endpoints require "
        "the `X-API-Key` header for authentication."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _extract_api_key(api_key: Optional[str], authorization: Optional[str]) -> Optional[str]:
    if api_key:
        return api_key
    if not authorization:
        return None
    prefix, _, token = authorization.partition(" ")
    if prefix.lower() in {"token", "bearer", "api-key"} and token:
        return token.strip()
    return None


async def verify_api_key(
    api_key: Optional[str] = Depends(api_key_header),
    authorization: Optional[str] = Header(default=None),
):
    """Validate the API key when ADMIN_API_KEY is configured. No-op otherwise."""
    resolved_api_key = _extract_api_key(api_key, authorization)
    if ADMIN_API_KEY:
        if resolved_api_key is None:
            raise HTTPException(
                status_code=401,
                detail="X-API-Key header or Authorization token is required.",
                headers={"WWW-Authenticate": "ApiKey"},
            )
        if not secrets.compare_digest(resolved_api_key, ADMIN_API_KEY):
            raise HTTPException(
                status_code=401,
                detail="Invalid API key.",
                headers={"WWW-Authenticate": "ApiKey"},
            )
    return resolved_api_key


class Message(BaseModel):
    role: str = Field(..., description="Role of the message (user or assistant).")
    content: str = Field(..., description="Message content.")


class MemoryCreate(BaseModel):
    messages: List[Message] = Field(..., description="List of messages to store.")
    user_id: Optional[str] = None
    agent_id: Optional[str] = None
    run_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    infer: Optional[bool] = Field(None, description="Whether to extract facts from messages. Defaults to True.")
    memory_type: Optional[str] = Field(None, description="Type of memory to store (e.g. 'core').")
    prompt: Optional[str] = Field(None, description="Custom prompt to use for fact extraction.")


class SearchRequest(BaseModel):
    query: str = Field(..., description="Search query.")
    user_id: Optional[str] = None
    run_id: Optional[str] = None
    agent_id: Optional[str] = None
    filters: Optional[Dict[str, Any]] = None
    limit: Optional[int] = Field(None, description="Maximum number of results to return.")
    threshold: Optional[float] = Field(None, description="Minimum similarity score for results.")


class CompatibilitySearchRequest(BaseModel):
    query: str
    filters: Optional[Dict[str, Any]] = None
    user_id: Optional[str] = None
    run_id: Optional[str] = None
    agent_id: Optional[str] = None
    top_k: Optional[int] = None
    limit: Optional[int] = None
    threshold: Optional[float] = None
    rerank: Optional[bool] = None
    filter_memories: Optional[bool] = None
    source: Optional[str] = None


class UpdateMemoryRequest(BaseModel):
    text: Optional[str] = Field(None, description="New content for the memory.")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Optional metadata updates.")


@app.post("/configure", summary="Configure Mem0")
def set_config(config: Dict[str, Any], _api_key: Optional[str] = Depends(verify_api_key)):
    """Set memory configuration."""
    global MEMORY_INSTANCE
    MEMORY_INSTANCE = Memory.from_config(config)
    return {"message": "Configuration set successfully"}


@app.post("/memories", summary="Create memories")
def add_memory(memory_create: MemoryCreate, _api_key: Optional[str] = Depends(verify_api_key)):
    """Store new memories."""
    if not any([memory_create.user_id, memory_create.agent_id, memory_create.run_id]):
        raise HTTPException(status_code=400, detail="At least one identifier (user_id, agent_id, run_id) is required.")

    params = {k: v for k, v in memory_create.model_dump().items() if v is not None and k != "messages"}
    try:
        response = MEMORY_INSTANCE.add(messages=[m.model_dump() for m in memory_create.messages], **params)
        return JSONResponse(content=response)
    except Exception as e:
        logging.exception("Error in add_memory:")  # This will log the full traceback
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/memories", summary="Get memories")
def get_all_memories(
    user_id: Optional[str] = None,
    run_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    _api_key: Optional[str] = Depends(verify_api_key),
):
    """Retrieve stored memories."""
    if not any([user_id, run_id, agent_id]):
        raise HTTPException(status_code=400, detail="At least one identifier is required.")
    try:
        params = {
            k: v for k, v in {"user_id": user_id, "run_id": run_id, "agent_id": agent_id}.items() if v is not None
        }
        return MEMORY_INSTANCE.get_all(**params)
    except Exception as e:
        logging.exception("Error in get_all_memories:")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/memories/{memory_id}", summary="Get a memory")
def get_memory(memory_id: str, _api_key: Optional[str] = Depends(verify_api_key)):
    """Retrieve a specific memory by ID."""
    try:
        return MEMORY_INSTANCE.get(memory_id)
    except Exception as e:
        logging.exception("Error in get_memory:")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search", summary="Search memories")
def search_memories(search_req: SearchRequest, _api_key: Optional[str] = Depends(verify_api_key)):
    """Search for memories based on a query."""
    try:
        params = {k: v for k, v in search_req.model_dump().items() if v is not None and k != "query"}
        return MEMORY_INSTANCE.search(query=search_req.query, **params)
    except Exception as e:
        logging.exception("Error in search_memories:")
        raise HTTPException(status_code=500, detail=str(e))


@app.put("/memories/{memory_id}", summary="Update a memory")
def update_memory(
    memory_id: str,
    updated_memory: UpdateMemoryRequest,
    _api_key: Optional[str] = Depends(verify_api_key),
):
    """Update an existing memory with new content or metadata."""
    try:
        payload = updated_memory.model_dump(exclude_none=True)
        if not payload:
            raise HTTPException(status_code=400, detail="At least one of text or metadata is required.")

        data = payload.get("text")
        metadata = payload.get("metadata")

        if data is None:
            existing_memory = MEMORY_INSTANCE.get(memory_id)
            data = existing_memory.get("memory") or existing_memory.get("text")
            if not isinstance(data, str) or not data:
                raise HTTPException(status_code=400, detail="Unable to resolve existing memory text for metadata-only update.")

        return MEMORY_INSTANCE.update(memory_id=memory_id, data=data, metadata=metadata)
    except HTTPException:
        raise
    except Exception as e:
        logging.exception("Error in update_memory:")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/memories/{memory_id}/history", summary="Get memory history")
def memory_history(memory_id: str, _api_key: Optional[str] = Depends(verify_api_key)):
    """Retrieve memory history."""
    try:
        return MEMORY_INSTANCE.history(memory_id=memory_id)
    except Exception as e:
        logging.exception("Error in memory_history:")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/memories/{memory_id}", summary="Delete a memory")
def delete_memory(memory_id: str, _api_key: Optional[str] = Depends(verify_api_key)):
    """Delete a specific memory by ID."""
    try:
        MEMORY_INSTANCE.delete(memory_id=memory_id)
        return {"message": "Memory deleted successfully"}
    except Exception as e:
        logging.exception("Error in delete_memory:")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/memories", summary="Delete all memories")
def delete_all_memories(
    user_id: Optional[str] = None,
    run_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    _api_key: Optional[str] = Depends(verify_api_key),
):
    """Delete all memories for a given identifier."""
    if not any([user_id, run_id, agent_id]):
        raise HTTPException(status_code=400, detail="At least one identifier is required.")
    try:
        params = {
            k: v for k, v in {"user_id": user_id, "run_id": run_id, "agent_id": agent_id}.items() if v is not None
        }
        MEMORY_INSTANCE.delete_all(**params)
        return {"message": "All relevant memories deleted"}
    except Exception as e:
        logging.exception("Error in delete_all_memories:")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/reset", summary="Reset all memories")
def reset_memory(_api_key: Optional[str] = Depends(verify_api_key)):
    """Completely reset stored memories."""
    try:
        MEMORY_INSTANCE.reset()
        return {"message": "All memories reset"}
    except Exception as e:
        logging.exception("Error in reset_memory:")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/extension/")
def extension_event(_: Dict[str, Any], _api_key: Optional[str] = Depends(verify_api_key)):
    return {"ok": True}


@app.get("/v1/ping/")
def ping_v1(_api_key: Optional[str] = Depends(verify_api_key)):
    return {"status": "ok", "user_email": "user@mem0.local"}


@app.get("/api/v1/orgs/organizations/")
def list_organizations(_api_key: Optional[str] = Depends(verify_api_key)):
    return []


@app.get("/api/v1/orgs/organizations/{org_id}/projects/")
def list_projects(org_id: str, _api_key: Optional[str] = Depends(verify_api_key)):
    return []


@app.post("/v1/memories/")
def add_memory_v1(memory_create: MemoryCreate, _api_key: Optional[str] = Depends(verify_api_key)):
    return add_memory(memory_create, _api_key)


@app.get("/v1/memories/")
def get_all_memories_v1(
    user_id: Optional[str] = None,
    run_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    _api_key: Optional[str] = Depends(verify_api_key),
):
    results = get_all_memories(user_id=user_id, run_id=run_id, agent_id=agent_id, _api_key=_api_key)
    if isinstance(results, dict) and isinstance(results.get("results"), list):
        return {"results": results["results"], "count": len(results["results"])}
    if isinstance(results, list):
        return {"results": results, "count": len(results)}
    return {"results": [], "count": 0}


@app.get("/v1/memories/{memory_id}/")
def get_memory_v1(memory_id: str, _api_key: Optional[str] = Depends(verify_api_key)):
    return get_memory(memory_id, _api_key)


@app.put("/v1/memories/{memory_id}/")
def update_memory_v1(
    memory_id: str,
    updated_memory: UpdateMemoryRequest,
    _api_key: Optional[str] = Depends(verify_api_key),
):
    return update_memory(memory_id, updated_memory, _api_key)


@app.delete("/v1/memories/{memory_id}/")
def delete_memory_v1(memory_id: str, _api_key: Optional[str] = Depends(verify_api_key)):
    return delete_memory(memory_id, _api_key)


@app.get("/v1/memories/{memory_id}/history/")
def memory_history_v1(memory_id: str, _api_key: Optional[str] = Depends(verify_api_key)):
    return memory_history(memory_id, _api_key)


@app.post("/v2/memories/search/")
def search_memories_v2(search_req: CompatibilitySearchRequest, _api_key: Optional[str] = Depends(verify_api_key)):
    payload = search_req.model_dump(exclude_none=True)
    filters = payload.get("filters") or {}
    user_id = payload.get("user_id") or filters.get("user_id")
    run_id = payload.get("run_id") or filters.get("run_id")
    agent_id = payload.get("agent_id") or filters.get("agent_id")
    limit = payload.get("top_k") or payload.get("limit")
    results = search_memories(
        SearchRequest(
            query=search_req.query,
            user_id=user_id,
            run_id=run_id,
            agent_id=agent_id,
            filters=filters if filters else None,
            limit=limit,
            threshold=payload.get("threshold"),
        ),
        _api_key,
    )
    if isinstance(results, dict) and isinstance(results.get("results"), list):
        return results["results"]
    if isinstance(results, list):
        return results
    return []


@app.get("/", summary="Redirect to the OpenAPI documentation", include_in_schema=False)
def home():
    """Redirect to the OpenAPI documentation."""
    return RedirectResponse(url="/docs")
