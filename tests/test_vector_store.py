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