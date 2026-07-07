from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from dotenv import load_dotenv
from pathlib import Path

from app.services.auth import verify_api_key
from app.services.document_ingest import extract_text_from_upload
from app.services.rag_chain import HealthcareRAG

load_dotenv()

app = FastAPI(title="Healthcare RAG API", version="1.0.0")
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent.parent / "templates"))


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: list


class UploadResponse(BaseModel):
    message: str
    text_length: int


rag = None


def get_rag() -> HealthcareRAG:
    global rag
    if rag is None:
        rag = HealthcareRAG()
    return rag


@app.get("/", response_class=HTMLResponse)
async def root(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/query", response_model=QueryResponse)
def query(payload: QueryRequest, request: Request) -> QueryResponse:
    verify_api_key(request)
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    result = get_rag().answer(payload.question, model=request.headers.get("X-Model"), api_key=request.headers.get("X-API-Key"))
    return QueryResponse(answer=result["answer"], sources=result["sources"])


@app.post("/index")
def index_data(request: Request) -> dict:
    verify_api_key(request)
    get_rag().store.load_and_index()
    return {"message": "Indexing completed"}


@app.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...), request: Request = None) -> UploadResponse:
    verify_api_key(request)
    text = extract_text_from_upload(file)
    if not text.strip():
        raise HTTPException(status_code=400, detail="No text could be extracted from the file")
    get_rag().store.add_text(text, source=file.filename)
    return UploadResponse(message="File uploaded and indexed", text_length=len(text))
