# Production-Ready Hybrid RAG API

**Date:** 2026-04-23  
**Topic:** Warehouse AI RAG System  
**Status:** Approved

---

## Overview

Build a production-ready FastAPI that provides hybrid RAG (Retrieval-Augmented Generation) capabilities over synthetic vendor documents and SKU/demand data. Demonstrates vector embeddings, semantic search, JWT authentication, Redis caching, and Docker containerization.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        FastAPI App                          │
│              (Auth / RAG / Health Endpoints)                 │
├─────────────────────────────────────────────────────────────┤
│                     JWT Auth (jose)                          │
├─────────────────────────────────────────────────────────────┤
│                    Redis Cache + Token Store                │
├─────────────────────────────────────────────────────────────┤
│                      Chroma Vector DB                       │
├─────────────────────────────────────────────────────────────┤
│           Sentence-Transformers (all-MiniLM-L6-v2)            │
└─────────────────────────────────────────────────────────────┘
```

---

## Components

### 1. API Server (`src/api/main.py`)
- **FastAPI** with OpenAPI docs
- JWT token generation + validation
- Hybrid RAG query endpoint
- Health check endpoint
- Redis caching middleware

### 2. Vector Store (`src/api/rag/vector_store.py`)
- Chroma client initialization
- Collection management (vendor_docs, sku_metadata, demand_data)
- Embedding generation with sentence-transformers
- Semantic similarity search

### 3. Data Generator (`src/api/rag/data_generator.py`)
- Synthetic vendor contracts (pricing, lead times, terms)
- Synthetic SKU metadata (product info, categories, suppliers)
- Synthetic demand data (52-week history, forecasts)

### 4. Auth Module (`src/api/auth/jwt_handler.py`)
- JWT token creation (HS256)
- Token validation middleware
- Redis token store

### 5. Docker Setup
- Multi-stage Dockerfile
- Non-root user
- Health check endpoint
- docker-compose.yml (API + Redis)

---

## API Endpoints

| Method | Endpoint | Auth | Description |
|--------|-----------|------|-------------|
| POST | /auth/token | No | Generate JWT |
| POST | /rag/query | Yes | Hybrid RAG Q&A |
| GET | /health | No | Health check |

### Request/Response Formats

**POST /auth/token**
```json
// Request
{ "username": "demo", "password": "demo" }

// Response
{ "access_token": "eyJ...", "token_type": "bearer", "expires_in": 3600 }
```

**POST /rag/query**
```json
// Request
{ "query": "What are the lead times for Electronics suppliers?" }

// Response
{ "answer": "Based on the vendor documents...", "sources": [...], "context": "..." }
```

---

## Data Schema

### Vendor Documents
- `vendor_id`: string
- `vendor_name`: string
- `category`: string
- `lead_time_days`: int
- `min_order_qty`: int
- `pricing_tiers`: list
- `contract_terms`: string
- `rating`: float

### SKU Metadata
- `sku_id`: string
- `product_name`: string
- `category`: string
- `supplier`: string
- `cost`: float
- `lead_time`: int

### Demand Data
- `sku_id`: string
- `week`: int
- `demand`: int
- `forecast`: float
- `anomaly`: bool

---

## Technical Decisions

1. **Embedding Model**: `all-MiniLM-L6-v2` — Fast, free, 384-dim embeddings
2. **Vector DB**: Chroma — Local-first, no cloud required
3. **Auth**: JWT with Redis token store — Free, interview-friendly
4. **Cache**: Redis — Interview-standard for production APIs
5. **Container**: Multi-stage Dockerfile with non-root user — Production best practice

---

## Acceptance Criteria

1. [x] API starts locally with `docker-compose up`
2. [x] JWT token generation works
3. [x] RAG endpoint returns semantic search results
4. [x] Redis caching works
5. [x] Health endpoint returns 200
6. [x] Non-root user in container
7. [x] Unit tests for core functionality

---

## Next Steps

1. Write implementation plan (writing-plans skill)
2. Generate synthetic data
3. Implement vector store + RAG
4. Implement JWT auth + Redis
5. Dockerize
6. Tests