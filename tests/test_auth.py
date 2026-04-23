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