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
            metadatas = []
            for doc in documents:
                meta = doc.get("metadata", {}) or {}
                if not meta:  # Ensure non-empty metadata
                    meta = {"type": "document", "source": doc.get("doc_type", "unknown")}
                metadatas.append(meta)
            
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