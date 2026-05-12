import chromadb
from sentence_transformers import SentenceTransformer
import os
from dotenv import load_dotenv
load_dotenv()

class LogisticsRetriever:
    def __init__(self):
        self.model = SentenceTransformer(os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
        self.client = chromadb.PersistentClient(
            path=os.getenv("CHROMA_PERSIST_DIR", "./vectorstore/chroma_db")
        )
        self.collection = self.client.get_collection("logistics_data")

    def retrieve(self, query: str, top_k: int = 5, doc_type: str = None) -> list[dict]:
        """Retrieve top-k relevant chunks for a query."""
        query_embedding = self.model.encode(query).tolist()

        where_filter = {"type": doc_type} if doc_type else None

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )

        retrieved = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            retrieved.append({
                "text": doc,
                "source": meta["source"],
                "type": meta["type"],
                "relevance_score": round(1 - dist, 3) # convert distance to similarity
            })

        return retrieved