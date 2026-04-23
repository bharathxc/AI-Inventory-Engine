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