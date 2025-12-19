import os

os.environ["LANGCHAIN_VERBOSE"] = "false"
os.environ["LANGCHAIN_DEBUG"] = "false"

from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from langchain_groq import ChatGroq
from langchain_qdrant import Qdrant
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient

# ------------------ APP ------------------
app = FastAPI()
templates = Jinja2Templates(directory="templates")

# ------------------ LLM ------------------
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1,
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")

)

# ------------------ PROMPT ------------------
prompt = ChatPromptTemplate.from_template(
    """You are a medical assistant.
Use ONLY the context provided.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{question}

Answer:"""
)

# ------------------ EMBEDDINGS ------------------
embeddings = HuggingFaceEmbeddings(
    model_name="NeuML/pubmedbert-base-embeddings"
)

# ------------------ QDRANT ------------------
client = QdrantClient(url="http://localhost:6333")

vectorstore = Qdrant(
    client=client,
    collection_name="vector_db",
    embeddings=embeddings,  # NOTE: embedding (singular)
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ------------------ RAG CHAIN ------------------
rag_chain = (
    {
        "context": retriever,
        "question": RunnablePassthrough(),
    }
    | prompt
    | llm
    | StrOutputParser()
)

# ------------------ ROUTES ------------------
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/get_response")
async def get_response(query: str = Form(...)):
    try:
        docs = retriever.invoke(query)
        context = "\n\n".join(d.page_content for d in docs)

        answer = rag_chain.invoke(query)

        return JSONResponse(
            {
                "answer": answer,
                "source_document": context,
                "doc": f"{len(docs)} documents retrieved",
            }
        )

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
