import json
import os
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import time
load_dotenv()
CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "./vectorstore/chroma_db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
BATCH_SIZE = 500
def ingest_chunks():
    print("Loading chunks...")
    with open("data/processed/chunks.json", "r") as f:
        chunks = json.load(f)
    print(f"Loaded {len(chunks)} chunks")

    # Init embedding model
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    # Init ChromaDB
    os.makedirs(CHROMA_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Delete existing collection if rebuilding
    try:
        client.delete_collection("logistics_data")
        print("Deleted existing collection")
    except:
        pass

    collection = client.create_collection(
        name="logistics_data",
        metadata={"hnsw:space": "cosine"} # cosine similarity for semantic search
    )

 # Batch ingest
    print("Embedding and ingesting...")
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i+BATCH_SIZE]
        texts = [c["text"] for c in batch]
        ids = [f"chunk_{i+j}" for j, _ in enumerate(batch)]
        metadatas = [{"source": c["source"], "type": c["type"]} for c in batch]
        embeddings = model.encode(texts, show_progress_bar=False).tolist()
        collection.add(
            documents=texts,
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas
        )
        print(f"Ingested batch {i//BATCH_SIZE + 1}/{(len(chunks)//BATCH_SIZE)+1}")
    print(f"\nDone. Total documents in collection: {collection.count()}")
    return collection
if __name__ == "__main__":
    ingest_chunks()
