from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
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

@app.get("/")
async def root():
    """Root endpoint with API info."""
    return {
        "name": settings.APP_NAME,
        "version": settings.VERSION,
        "docs": "/docs",
        "endpoints": {
            "health": "GET /health",
            "auth": "POST /auth/token",
            "rag": "POST /rag/query (requires auth)"
        }
    }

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