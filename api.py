import os
import shutil
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from services.ingestion_service import IngestionService
from services.retriever_service import RetrieverService
from services.llm_service import LLMService
from services.rag_chain import RAGChain

load_dotenv()

DB_PATH = "./chroma_db"

# Singleton — chaîne RAG initialisée une seule fois au démarrage
rag_chain: RAGChain | None = None


def build_chain() -> RAGChain:
    retriever = RetrieverService(persist_directory=DB_PATH).get_retriever(k=4)
    llm = LLMService().get_llm()
    return RAGChain(llm=llm, retriever=retriever)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_chain
    if os.path.exists(DB_PATH):
        rag_chain = build_chain()
        print("✅ Chaîne RAG initialisée depuis ChromaDB existant")
    else:
        print("⚠️  Aucun index trouvé — ingère d'abord un document via POST /ingest")
    yield


app = FastAPI(title="RAG API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200"],  # Angular dev server
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Schémas ----------

class AskRequest(BaseModel):
    question: str

class AskResponse(BaseModel):
    answer: str
    sources: list[dict]


# ---------- Routes ----------

@app.get("/health")
def health():
    return {"status": "ok", "index_ready": rag_chain is not None}


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest):
    if rag_chain is None:
        raise HTTPException(status_code=503, detail="Index non disponible. Ingère d'abord un document.")
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="La question ne peut pas être vide.")
    return rag_chain.ask(body.question)


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    global rag_chain

    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Seuls les fichiers PDF sont acceptés.")

    # Sauvegarde temporaire
    tmp_path = f"/tmp/{file.filename}"
    with open(tmp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Supprime l'index existant pour ré-ingérer proprement
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)

    service = IngestionService(persist_directory=DB_PATH)
    service.ingest(tmp_path)
    os.remove(tmp_path)

    rag_chain = build_chain()

    return {"status": "ok", "file": file.filename}
