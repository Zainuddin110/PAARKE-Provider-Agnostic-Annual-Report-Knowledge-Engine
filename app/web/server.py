"""FastAPI backend for the Provider-Agnostic Annual Report Knowledge Engine."""

from __future__ import annotations

import threading
import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.config import Settings
from app.engine.qa_engine import AnnualReportQAEngine
from app.llm.base import LLMConfigurationError, LLMProviderError

WEB_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"


class QueryRequest(BaseModel):
    doc_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    provider: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or Settings.from_env()
    engine = AnnualReportQAEngine(cfg)

    app = FastAPI(
        title="Annual Report Knowledge Engine",
        description="Audit-grade, provider-agnostic Q&A engine powered by PyMuPDF local extraction.",
        version="1.0.0",
    )
    app.state.settings = cfg
    app.state.engine = engine
    app.state.upload_jobs: dict[str, dict] = {}
    app.state.jobs_lock = threading.Lock()

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "default_provider": cfg.llm_provider,
                "providers": cfg.configured_providers(),
            },
        )

    @app.get("/api/health")
    async def health() -> dict:
        docs = engine.store.list_documents()
        return {
            "status": "ok",
            "active_provider": cfg.llm_provider,
            "providers": cfg.configured_providers(),
            "indexed_documents": len(docs),
            "extraction_engine": "PyMuPDF (fitz) - local only",
        }

    @app.get("/api/documents")
    async def list_documents() -> dict:
        docs = engine.store.list_documents()
        return {"documents": [d.model_dump() for d in docs]}

    @app.post("/api/documents/upload")
    async def upload_document(
        file: UploadFile = File(...),
        force_reindex: bool = Query(default=False),
    ) -> dict:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only .pdf Annual Report files are supported.")
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

        try:
            meta = await run_in_threadpool(
                engine.ingest_pdf_bytes,
                file.filename,
                content,
                force_reindex,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to parse PDF with PyMuPDF: {exc}") from exc

        return {"document": meta.model_dump()}

    @app.post("/api/documents/upload-async")
    async def upload_document_async(
        file: UploadFile = File(...),
        force_reindex: bool = Query(default=False),
    ) -> dict:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only .pdf Annual Report files are supported.")
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

        job_id = uuid.uuid4().hex[:12]
        filename = file.filename
        with app.state.jobs_lock:
            app.state.upload_jobs[job_id] = {
                "job_id": job_id,
                "filename": filename,
                "status": "running",
                "current_page": 0,
                "total_pages": 0,
                "percent": 0,
                "section": "Starting PyMuPDF...",
                "document": None,
                "error": None,
            }

        def _worker() -> None:
            def _on_progress(page_num: int, total_pages: int, section: str) -> None:
                pct = min(100, int(round((page_num / max(1, total_pages)) * 100)))
                with app.state.jobs_lock:
                    app.state.upload_jobs[job_id].update(
                        {
                            "current_page": page_num,
                            "total_pages": total_pages,
                            "percent": pct,
                            "section": section,
                        }
                    )

            try:
                meta = engine.ingest_pdf_bytes(
                    filename,
                    content,
                    force_reindex=force_reindex,
                    progress_callback=_on_progress,
                )
                with app.state.jobs_lock:
                    app.state.upload_jobs[job_id].update(
                        {
                            "status": "done",
                            "percent": 100,
                            "current_page": meta.total_pages,
                            "total_pages": meta.total_pages,
                            "section": "Complete",
                            "document": meta.model_dump(),
                        }
                    )
            except Exception as exc:
                with app.state.jobs_lock:
                    app.state.upload_jobs[job_id].update(
                        {
                            "status": "error",
                            "error": f"Failed to parse PDF with PyMuPDF: {exc}",
                        }
                    )

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id}

    @app.get("/api/jobs/{job_id}")
    async def get_upload_job(job_id: str) -> dict:
        with app.state.jobs_lock:
            job = app.state.upload_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
            return dict(job)

    @app.get("/api/documents/{doc_id}/chunks")
    async def get_document_chunks(
        doc_id: str,
        tables_only: bool = Query(default=False),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict:
        try:
            chunks = engine.store.load_chunks(doc_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if tables_only:
            chunks = [c for c in chunks if c.contains_table]
        return {
            "doc_id": doc_id,
            "total_matching": len(chunks),
            "chunks": [c.model_dump() for c in chunks[:limit]],
        }

    @app.delete("/api/documents/{doc_id}")
    async def delete_document(doc_id: str) -> dict:
        deleted = engine.store.delete_document(doc_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return {"deleted": True, "doc_id": doc_id}

    @app.post("/api/query")
    async def query_document(payload: QueryRequest) -> dict:
        try:
            response = await run_in_threadpool(
                engine.query,
                payload.doc_id,
                payload.question,
                payload.provider,
                None,
                payload.top_k,
            )
            return response.model_dump()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except LLMConfigurationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LLMProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()

if __name__ == "__main__":
    settings = Settings.from_env()
    uvicorn.run("app.web.server:app", host=settings.host, port=settings.port, reload=False)
