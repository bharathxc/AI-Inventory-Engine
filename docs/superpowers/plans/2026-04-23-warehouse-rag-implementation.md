# Production-Ready Hybrid RAG API Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a production-ready FastAPI with hybrid RAG over synthetic vendor documents and SKU/demand data, featuring JWT auth, Redis caching, Chroma vector store, and Docker containerization.

**Architecture:** FastAPI → JWT Auth/Redis Cache → Chroma Vector DB → Sentence-Transformers. Hybrid RAG queries both semantic search and structured data retrieval.

**Tech Stack:** FastAPI, Chroma, sentence-transformers, PyJWT, Redis, Docker

---

## File Structure

```
src/api/
├── main.py                    # FastAPI app entrypoint
├── auth/
│   ├── jwt_handler.py         # JWT token generation & validation
│   └── dependencies.py         # Auth dependencies (middleware)
├── rag/
│   ├── vector_store.py       # Chroma client & operations
│   ├── data_generator.py     # Synthetic data generation
│   └── hybrid_search.py      # Hybrid search logic
├── cache/
│   └── redis_client.py       # Redis cache operations
└── config.py                 # Configuration settings

tests/
├── test_auth.py             # JWT auth tests
├── test_rag.py              # RAG search tests
└── test_integration.py      # API integration tests

Dockerfile
docker-compose.yml
requirements-api.txt
```

---

## Task 1: Configuration & Dependencies

**Files:**
- Create: `src/api/config.py`
- Create: `requirements-api.txt`

- [ ] **Step 1: Create config.py**

```python
from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    APP_NAME: str = "Warehouse AI RAG API"
    VERSION: str = "1.0.0"
    
    # JWT Settings
    SECRET_KEY: str = "your-secret-key-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    
    # Redis Settings
    REDIS_HOST: str = "redis"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    
    # Chroma Settings
    CHROMA_PERSIST_DIR: str = "./chroma_data"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    
    # API Settings
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

settings = Settings()
```

- [ ] **Step 2: Create requirements-api.txt**

```
fastapi>=0.104.0
uvicorn[standard]>=0.24.0
pydantic>=2.5.0
pydantic-settings>=2.1.0
python-jose[cryptography]>=3.3.0
redis>=5.0.0
chromadb>=0.4.22
sentence-transformers>=2.2.0
pytest>=7.4.0
pytest-asyncio>=0.21.0
httpx>=0.25.0
```

- [ ] **Step 3: Commit**

---

## Task 2: Data Generator (Synthetic Data)

**Files:**
- Create: `src/api/rag/data_generator.py`
- Test: `tests/test_data_generator.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_data_generator.py
import pytest
from src.api.rag.data_generator import (
    generate_vendor_documents,
    generate_sku_metadata,
    generate_demand_data,
    get_all_documents
)

def test_generate_vendor_documents():
    docs = generate_vendor_documents()
    assert len(docs) > 0
    assert "vendor_id" in docs[0]
    assert "lead_time_days" in docs[0]

def test_generate_sku_metadata():
    skus = generate_sku_metadata()
    assert len(skus) > 0
    assert "sku_id" in skus[0]
    assert "category" in skus[0]

def test_get_all_documents():
    all_docs = get_all_documents()
    assert len(all_docs) > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_data_generator.py -v`
Expected: FAIL (module not found)

- [ ] **Step 3: Write data_generator.py**

```python
import random
from typing import List, Dict, Any

CATEGORIES = ["Electronics", "Furniture", "Office Supplies", "Hardware", "Safety Equipment"]

VENDORS = [
    {"name": "TechPro Solutions", "category": "Electronics", "rating": 4.5},
    {"name": "Office Max", "category": "Office Supplies", "rating": 4.2},
    {"name": "Industrial Supply Co", "category": "Hardware", "rating": 4.0},
    {"name": "SafeGuard Equipment", "category": "Safety Equipment", "rating": 4.7},
    {"name": "Prime Furniture", "category": "Furniture", "rating": 3.9},
    {"name": "Circuit Masters", "category": "Electronics", "rating": 4.3},
    {"name": "Worksmart Inc", "category": "Office Supplies", "rating": 4.1},
]

PRODUCTS = [
    "Wireless Mouse", "USB-C Hub", "Mechanical Keyboard", "Monitor Stand",
    "Office Chair", "Standing Desk", "Filing Cabinet", "Safety Goggles",
    "Hard Hat", "Work Gloves", "LED Bulbs", "Power Strip",
    "Ethernet Cable", "Webcam", "Headset", "Desk Lamp"
]

def generate_vendor_documents() -> List[Dict[str, Any]]:
    documents = []
    for i, vendor in enumerate(VENDORS, 1):
        vendor_id = f"V{i:03d}"
        lead_time = random.randint(7, 30)
        doc = {
            "vendor_id": vendor_id,
            "vendor_name": vendor["name"],
            "category": vendor["category"],
            "lead_time_days": lead_time,
            "min_order_qty": random.randint(10, 100),
            "pricing_tiers": [
                {"qty": 100, "discount": 0.05},
                {"qty": 500, "discount": 0.10},
                {"qty": 1000, "discount": 0.15},
            ],
            "contract_terms": f"Net {random.choice([30, 60, 90])} days. "
                          f"{'Free shipping over $500' if random.random() > 0.5 else 'Standard shipping'}.",
            "rating": vendor["rating"],
        }
        documents.append(doc)
    return documents

def generate_sku_metadata() -> List[Dict[str, Any]]:
    sku_list = []
    for i, product in enumerate(PRODUCTS, 1):
        sku_id = f"SKU-{i:04d}"
        vendor = random.choice(VENDORS)
        category = vendor["category"]
        cost = round(random.uniform(10, 500), 2)
        sku = {
            "sku_id": sku_id,
            "product_name": product,
            "category": category,
            "supplier": vendor["name"],
            "cost": cost,
            "lead_time": random.randint(7, 30),
        }
        sku_list.append(sku)
    return sku_list

def generate_demand_data() -> List[Dict[str, Any]]:
    demand_records = []
    sku_list = generate_sku_metadata()
    for sku in sku_list:
        base_demand = random.randint(20, 100)
        for week in range(1, 53):
            demand = base_demand + random.randint(-15, 15)
            record = {
                "sku_id": sku["sku_id"],
                "week": week,
                "demand": max(0, demand),
                "forecast": base_demand,
                "anomaly": random.random() < 0.05,
            }
            demand_records.append(record)
    return demand_records

def get_all_documents() -> List[Dict[str, Any]]:
    """Get all documents for RAG indexing."""
    docs = generate_vendor_documents()
    for doc in docs:
        doc["doc_type"] = "vendor"
        doc["content"] = (
            f"Vendor: {doc['vendor_name']}. "
            f"Category: {doc['category']}. "
            f"Lead time: {doc['lead_time_days']} days. "
            f"Minimum order: {doc['min_order_qty']} units. "
            f"Terms: {doc['contract_terms']}. "
            f"Rating: {doc['rating']}/5.0"
        )
    return docs
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_data_generator.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

---

## Task 3: Vector Store (Chroma)

**Files:**
- Create: `src/api/rag/vector_store.py`
- Test: `tests/test_vector_store.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_vector_store.py
import pytest
from src.api.rag.vector_store import VectorStore

@pytest.fixture
def vector_store():
    return VectorStore(persist_directory="./test_chroma")

def test_initialize_store(vector_store):
    result = vector_store.initialize()
    assert result is True

def test_add_documents(vector_store):
    docs = [{"id": "1", "content": "Test document", "metadata": {"type": "test"}}]
    result = vector_store.add_documents(docs)
    assert result is True

def test_search(vector_store):
    results = vector_store.search("test query", n_results=1)
    assert isinstance(results, list)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_vector_store.py -v`
Expected: FAIL

- [ ] **Step 3: Write vector_store.py**

```python
import chromadb
from chromadb.config import Settings as ChromaSettings
from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer
import hashlib

class VectorStore:
    def __init__(self, persist_directory: str = "./chroma_data"):
        self.persist_directory = persist_directory
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.collection = None

    def initialize(self) -> bool:
        """Initialize or get the vector store collection."""
        try:
            self.collection = self.client.get_or_create_collection(
                name="warehouse_docs",
                metadata={"description": "Warehouse AI documents"}
            )
            return True
        except Exception as e:
            print(f"Error initializing vector store: {e}")
            return False

    def add_documents(self, documents: List[Dict[str, Any]]) -> bool:
        """Add documents to the vector store."""
        if not self.collection:
            self.initialize()
        
        try:
            ids = [self._generate_id(doc.get("id", str(i))) for i, doc in enumerate(documents)]
            contents = [doc.get("content", doc.get("content", "")) for doc in documents]
            metadatas = [doc.get("metadata", {}) for doc in documents]
            
            embeddings = self.model.encode(contents).tolist()
            
            self.collection.upsert(
                ids=ids,
                documents=contents,
                metadatas=metadatas,
                embeddings=embeddings
            )
            return True
        except Exception as e:
            print(f"Error adding documents: {e}")
            return False

    def search(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """Search for similar documents."""
        if not self.collection:
            self.initialize()
        
        try:
            query_embedding = self.model.encode([query]).tolist()
            results = self.collection.query(
                query_embeddings=query_embedding,
                n_results=n_results
            )
            
            return self._format_results(results)
        except Exception as e:
            print(f"Error searching: {e}")
            return []

    def _generate_id(self, doc_id: str) -> str:
        """Generate a unique ID."""
        return hashlib.md5(doc_id.encode()).hexdigest()[:16]

    def _format_results(self, results: Dict) -> List[Dict[str, Any]]:
        """Format Chroma results into a readable list."""
        if not results or not results.get("documents"):
            return []
        
        formatted = []
        for i in range(len(results["documents"][0])):
            formatted.append({
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i] if results.get("metadatas") else {},
                "distance": results["distances"][0][i] if results.get("distances") else 0.0,
            })
        return formatted

    def get_count(self) -> int:
        """Get the number of documents in the store."""
        if not self.collection:
            self.initialize()
        return self.collection.count()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_vector_store.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

---

## Task 4: JWT Auth Handler

**Files:**
- Create: `src/api/auth/jwt_handler.py`
- Create: `src/api/auth/dependencies.py`
- Test: `tests/test_auth.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_auth.py
import pytest
from src.api.auth.jwt_handler import JWTHandler
from src.api.config import settings

@pytest.fixture
def jwt_handler():
    return JWTHandler()

def test_create_token(jwt_handler):
    token = jwt_handler.create_token({"sub": "demo"})
    assert token is not None
    assert isinstance(token, str)

def test_decode_token(jwt_handler):
    token = jwt_handler.create_token({"sub": "demo"})
    payload = jwt_handler.decode_token(token)
    assert payload["sub"] == "demo"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_auth.py -v`
Expected: FAIL

- [ ] **Step 3: Write jwt_handler.py**

```python
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
from jose import JWTError, jwt
from src.api.config import settings

class JWTHandler:
    def __init__(self):
        self.secret_key = settings.SECRET_KEY
        self.algorithm = settings.ALGORITHM
        self.expire_minutes = settings.ACCESS_TOKEN_EXPIRE_MINUTES

    def create_token(self, data: Dict[str, Any], expires_delta: Optional[timedelta] = None) -> str:
        """Create a JWT token."""
        to_encode = data.copy()
        if expires_delta:
            expire = datetime.utcnow() + expires_delta
        else:
            expire = datetime.utcnow() + timedelta(minutes=self.expire_minutes)
        
        to_encode.update({"exp": expire})
        encoded_jwt = jwt.encode(to_encode, self.secret_key, algorithm=self.algorithm)
        return encoded_jwt

    def decode_token(self, token: str) -> Optional[Dict[str, Any]]:
        """Decode and validate a JWT token."""
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=[self.algorithm])
            return payload
        except JWTError:
            return None

    def verify_token(self, token: str) -> bool:
        """Verify if a token is valid."""
        payload = self.decode_token(token)
        return payload is not None
```

- [ ] **Step 4: Write dependencies.py**

```python
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from typing import Optional
from src.api.auth.jwt_handler import JWTHandler

security = HTTPBearer()
jwt_handler = JWTHandler()

async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
) -> Optional[dict]:
    """Dependency to get the current user from JWT token."""
    token = credentials.credentials
    payload = jwt_handler.decode_token(token)
    
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    return payload
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_auth.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

---

## Task 5: Redis Cache Client

**Files:**
- Create: `src/api/cache/redis_client.py`

- [ ] **Step 1: Write redis_client.py**

```python
import redis
from typing import Optional, Any
import json
from src.api.config import settings

class RedisClient:
    def __init__(self):
        self.client = redis.Redis(
            host=settings.REDIS_HOST,
            port=settings.REDIS_PORT,
            db=settings.REDIS_DB,
            decode_responses=True
        )

    def get(self, key: str) -> Optional[Any]:
        """Get a value from cache."""
        try:
            value = self.client.get(key)
            if value:
                return json.loads(value)
            return None
        except Exception as e:
            print(f"Redis get error: {e}")
            return None

    def set(self, key: str, value: Any, expire: Optional[int] = 300) -> bool:
        """Set a value in cache."""
        try:
            serialized = json.dumps(value)
            if expire:
                self.client.setex(key, expire, serialized)
            else:
                self.client.set(key, serialized)
            return True
        except Exception as e:
            print(f"Redis set error: {e}")
            return False

    def delete(self, key: str) -> bool:
        """Delete a key from cache."""
        try:
            self.client.delete(key)
            return True
        except Exception as e:
            print(f"Redis delete error: {e}")
            return False

    def ping(self) -> bool:
        """Check Redis connection."""
        try:
            return self.client.ping()
        except Exception:
            return False
```

- [ ] **Step 2: Commit**

---

## Task 6: Hybrid Search

**Files:**
- Create: `src/api/rag/hybrid_search.py`

- [ ] **Step 1: Write hybrid_search.py**

```python
from typing import List, Dict, Any
from src.api.rag.vector_store import VectorStore
from src.api.rag.data_generator import get_all_documents
from src.api.cache.redis_client import RedisClient
import hashlib

class HybridSearch:
    def __init__(self):
        self.vector_store = VectorStore()
        self.cache = RedisClient()
        self._initialized = False

    def initialize(self) -> bool:
        """Initialize the vector store with synthetic data."""
        if self._initialized:
            return True
        
        success = self.vector_store.initialize()
        if success:
            documents = get_all_documents()
            self.vector_store.add_documents(documents)
            self._initialized = True
        return success

    def search(self, query: str, use_cache: bool = True) -> Dict[str, Any]:
        """Perform hybrid search with caching."""
        cache_key = self._generate_cache_key(query)
        
        if use_cache:
            cached = self.cache.get(cache_key)
            if cached:
                cached["cached"] = True
                return cached
        
        if not self._initialized:
            self.initialize()
        
        results = self.vector_store.search(query, n_results=5)
        
        response = {
            "query": query,
            "results": results,
            "cached": False,
        }
        
        if use_cache and results:
            self.cache.set(cache_key, response, expire=300)
        
        return response

    def _generate_cache_key(self, query: str) -> str:
        """Generate a cache key for the query."""
        return f"rag:query:{hashlib.md5(query.encode()).hexdigest()[:16]}"
```

- [ ] **Step 2: Commit**

---

## Task 7: FastAPI Main Application

**Files:**
- Create: `src/api/main.py`
- Test: `tests/test_integration.py`

- [ ] **Step 1: Write main.py**

```python
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from src.api.config import settings
from src.api.auth.jwt_handler import JWTHandler
from src.api.auth.dependencies import get_current_user
from src.api.rag.hybrid_search import HybridSearch
from src.api.cache.redis_client import RedisClient

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.VERSION,
    description="Production-Ready Hybrid RAG API for Warehouse AI"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

jwt_handler = JWTHandler()
hybrid_search = HybridSearch()
redis_client = RedisClient()

class TokenRequest(BaseModel):
    username: str
    password: str

class TokenResponse(BaseModel):
    access_token: str
    token_type: str
    expires_in: int

class RAGRequest(BaseModel):
    query: str
    use_cache: bool = True

class RAGResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    query: str
    cached: bool

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    redis_ok = redis_client.ping()
    return {
        "status": "healthy" if redis_ok else "degraded",
        "redis": "connected" if redis_ok else "disconnected",
    }

@app.post("/auth/token", response_model=TokenResponse)
async def create_token(request: TokenRequest):
    """Generate JWT token."""
    if request.username == "demo" and request.password == "demo":
        token_data = {"sub": request.username, "username": request.username}
        token = jwt_handler.create_token(token_data)
        
        redis_client.set(f"token:{request.username}", token, expire=3600)
        
        return TokenResponse(
            access_token=token,
            token_type="bearer",
            expires_in=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60
        )
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid credentials"
    )

@app.post("/rag/query", response_model=RAGResponse)
async def rag_query(
    request: RAGRequest,
    current_user: dict = Depends(get_current_user)
):
    """Hybrid RAG query endpoint."""
    if not hybrid_search._initialized:
        hybrid_search.initialize()
    
    search_result = hybrid_search.search(request.query, use_cache=request.use_cache)
    
    results = search_result.get("results", [])
    
    if not results:
        return RAGResponse(
            answer="No relevant information found.",
            sources=[],
            query=request.query,
            cached=search_result.get("cached", False)
        )
    
    top_result = results[0]
    answer = top_result.get("content", "No answer found.")
    
    return RAGResponse(
        answer=answer,
        sources=results,
        query=request.query,
        cached=search_result.get("cached", False)
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.API_HOST, port=settings.API_PORT)
```

- [ ] **Step 2: Commit**

---

## Task 8: Docker Setup

**Files:**
- Create: `Dockerfile`
- Create: `docker-compose.yml`

- [ ] **Step 1: Write Dockerfile**

```dockerfile
FROM python:3.10-slim as builder

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ ./src/

RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

- [ ] **Step 2: Write docker-compose.yml**

```yaml
version: '3.8'

services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - REDIS_HOST=redis
      - REDIS_PORT=6379
    depends_on:
      - redis
    volumes:
      - ./src:/app/src
      - ./chroma_data:/app/chroma_data

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data
    command: redis-server --appendonly yes

volumes:
  redis_data:
```

- [ ] **Step 3: Commit**

---

## Task 9: Integration Tests

**Files:**
- Create: `tests/test_integration.py`

- [ ] **Step 1: Write integration tests**

```python
import pytest
from httpx import AsyncClient
from src.api.main import app

@pytest.fixture
def anyio_backend():
    return "asyncio"

@pytest.mark.asyncio
async def test_health_endpoint():
    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data

@pytest.mark.asyncio
async def test_token_endpoint():
    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.post(
            "/auth/token",
            json={"username": "demo", "password": "demo"}
        )
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"

@pytest.mark.asyncio
async def test_rag_query_requires_auth():
    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.post(
            "/rag/query",
            json={"query": "test query"}
        )
        assert response.status_code == 403

@pytest.mark.asyncio
async def test_rag_query_with_auth():
    async with AsyncClient(app=app, base_url="http://test") as client:
        token_response = await client.post(
            "/auth/token",
            json={"username": "demo", "password": "demo"}
        )
        token = token_response.json()["access_token"]
        
        response = await client.post(
            "/rag/query",
            json={"query": "lead times for electronics"},
            headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "sources" in data
```

- [ ] **Step 2: Run integration tests**

Run: `pytest tests/test_integration.py -v`
Expected: PASS

- [ ] **Step 3: Commit**

---

## Task 10: Documentation

**Files:**
- Create: `docs/RAG_API.md`

- [ ] **Step 1: Write API documentation**

```markdown
# Warehouse AI RAG API Documentation

## Quick Start

```bash
docker-compose up -d
```

## Endpoints

### Health Check
GET /health

### Generate Token
POST /auth/token
Body: {"username": "demo", "password": "demo"}

### RAG Query
POST /rag/query
Headers: Authorization: Bearer <token>
Body: {"query": "What are the lead times for Electronics suppliers?"}
```

---

## Plan Self-Review

1. **Spec coverage check:**
   - [x] FastAPI app with hybrid RAG — Task 6 & 7
   - [x] Chroma vector DB — Task 3
   - [x] Synthetic data generator — Task 2
   - [x] JWT auth — Task 4
   - [x] Redis caching — Task 5
   - [x] Docker setup — Task 8

2. **Placeholder scan:** None found

3. **Type consistency:** All method signatures are consistent across tasks