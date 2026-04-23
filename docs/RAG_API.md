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