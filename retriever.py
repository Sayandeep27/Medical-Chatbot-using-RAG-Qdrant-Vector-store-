from langchain_qdrant import QdrantVectorStore
from langchain_community.embeddings import SentenceTransformerEmbeddings
from qdrant_client import QdrantClient

# -----------------------------
# Embeddings
# -----------------------------
embeddings = SentenceTransformerEmbeddings(
    model_name="NeuML/pubmedbert-base-embeddings"
)

# -----------------------------
# Qdrant client
# -----------------------------
client = QdrantClient(
    url="http://localhost:6333",
    prefer_grpc=False
)

print("Qdrant client connected")

# -----------------------------
# Attach to existing collection
# -----------------------------
db = QdrantVectorStore(
    client=client,
    collection_name="vector_db",
    embedding=embeddings,   # NOTE: singular here (this class uses embedding)
)

print("Connected to vector_db")

# -----------------------------
# Test query
# -----------------------------
query = "What is Metastatic disease?"

docs = db.similarity_search_with_score(query, k=2)

for doc, score in docs:
    print({
        "score": score,
        "content": doc.page_content,
        "metadata": doc.metadata
    })
