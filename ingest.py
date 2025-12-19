from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.vectorstores import Qdrant
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance

# -----------------------------
# Embeddings
# -----------------------------
embeddings = SentenceTransformerEmbeddings(
    model_name="NeuML/pubmedbert-base-embeddings"
)

# -----------------------------
# Load PDFs
# -----------------------------
loader = DirectoryLoader(
    "data/",
    glob="**/*.pdf",
    loader_cls=PyPDFLoader,
    show_progress=True
)
documents = loader.load()

# -----------------------------
# Split text
# -----------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)
texts = text_splitter.split_documents(documents)

# -----------------------------
# Qdrant client
# -----------------------------
client = QdrantClient(
    url="http://localhost:6333",
    prefer_grpc=False
)

# -----------------------------
# MANUALLY create collection (critical)
# -----------------------------
client.recreate_collection(
    collection_name="vector_db",
    vectors_config=VectorParams(
        size=embeddings.embed_query("test").__len__(),
        distance=Distance.COSINE,
    ),
)

# -----------------------------
# Attach LangChain to existing collection
# -----------------------------
qdrant = Qdrant(
    client=client,
    collection_name="vector_db",
    embeddings=embeddings,
)

# -----------------------------
# Add documents (NO recreate!)
# -----------------------------
qdrant.add_documents(texts)

print("✅ Vector DB Successfully Created!")
