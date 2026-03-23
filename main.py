# main.py
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import logging
from pathlib import Path
import shutil
from datetime import datetime
import os

from app.document_processor import DocumentProcessor
from app.ollama_client import OllamaClient

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Bearer Token
API_TOKEN = os.getenv("API_TOKEN", "jesusai-secret-token-2024")
security = HTTPBearer()

def verify_token(credentials: HTTPAuthorizationCredentials = Security(security)):
    """Verifica el Bearer Token"""
    if credentials.credentials != API_TOKEN:
        raise HTTPException(
            status_code=401,
            detail="Token inválido o no autorizado"
        )
    return credentials.credentials

# Inicializar FastAPI
app = FastAPI(
    title="JesusAI API",
    description="API de IA para Jesús Abikarram con soporte RAG",
    version="2.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Inicializar servicios
doc_processor = DocumentProcessor()
ollama_client = OllamaClient()

# ============================================
# MODELOS PYDANTIC
# ============================================

class ChatMessage(BaseModel):
    role: str  # "user" o "assistant"
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    use_documents: bool = True
    model: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 2000

class QueryRequest(BaseModel):
    query: str
    use_documents: bool = True
    model: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 2000

# ============================================
# ENDPOINTS
# ============================================

@app.get("/")
async def root():
    """Endpoint raíz"""
    return {
        "service": "JesusAI API",
        "version": "2.0.0",
        "description": "API de IA con soporte RAG para Jesús Abikarram",
        "endpoints": {
            "health": "/health",
            "chat": "/chat",
            "query": "/query",
            "upload": "/documents/upload",
            "reindex": "/documents/reindex",
            "list": "/documents/list",
            "models": "/models"
        }
    }

@app.get("/health")
async def health_check():
    """Health check del sistema"""
    try:
        # Verificar Ollama
        ollama_health = ollama_client.health_check()
        
        # Verificar DocumentProcessor
        doc_stats = doc_processor.get_stats()
        
        return {
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "services": {
                "ollama": ollama_health,
                "documents": doc_stats
            }
        }
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return {
            "status": "unhealthy",
            "error": str(e)
        }

@app.post("/chat")
async def chat(request: ChatRequest, token: str = Depends(verify_token)):
    """
    Chat con JesusAI con soporte RAG
    """
    try:
        logger.info(f"Chat request - Messages: {len(request.messages)}, Use docs: {request.use_documents}")
        
        # Convertir mensajes a formato dict
        messages = [{"role": msg.role, "content": msg.content} for msg in request.messages]
        
        # Obtener último mensaje del usuario para búsqueda
        last_user_message = next(
            (msg["content"] for msg in reversed(messages) if msg["role"] == "user"),
            None
        )
        
        # Buscar contexto si está habilitado
        context = None
        if request.use_documents and last_user_message:
            context = doc_processor.get_context_for_query(last_user_message, k=4)
            logger.info(f"Context length: {len(context) if context else 0}")
        
        # Generar respuesta
        response = ollama_client.chat(
            messages=messages,
            model=request.model,
            context=context,
            temperature=request.temperature,
            max_tokens=request.max_tokens
        )
        
        return response
        
    except Exception as e:
        logger.error(f"Error in chat: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
async def query(request: QueryRequest, token: str = Depends(verify_token)):
    """
    Query simple (sin historial de chat)
    """
    try:
        logger.info(f"Query request: {request.query[:50]}...")
        
        # Buscar contexto si está habilitado
        context = None
        if request.use_documents:
            context = doc_processor.get_context_for_query(request.query, k=4)
        
        # Preparar mensaje
        if context:
            prompt = f"""Basándote en la siguiente información de los documentos:

{context}

Responde a esta pregunta: {request.query}

Si la respuesta está en los documentos, cita la fuente. Si no está, indícalo claramente."""
        else:
            prompt = request.query
        
        # Generar respuesta
        response = ollama_client.generate(
            prompt=prompt,
            model=request.model,
            temperature=request.temperature,
            max_tokens=request.max_tokens
        )
        
        return response
        
    except Exception as e:
        logger.error(f"Error in query: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...), token: str = Depends(verify_token)):
    """
    Sube un documento PDF para indexar
    """
    try:
        # Verificar que sea PDF
        if not file.filename.endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Solo se aceptan archivos PDF")
        
        # Guardar archivo
        file_path = Path(doc_processor.documents_dir) / file.filename
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        logger.info(f"Archivo guardado: {file.filename}")
        
        # Indexar documento
        chunks_count = doc_processor.index_document(file_path)
        
        return {
            "status": "success",
            "filename": file.filename,
            "chunks_indexed": chunks_count,
            "message": f"Documento {file.filename} indexado correctamente"
        }
        
    except Exception as e:
        logger.error(f"Error uploading document: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/documents/reindex")
async def reindex_documents(token: str = Depends(verify_token)):
    """
    Reindexa todos los documentos
    """
    try:
        logger.info("Iniciando reindexación de documentos")
        
        results = doc_processor.index_all_documents()
        
        total_chunks = sum(results.values())
        
        return {
            "status": "success",
            "documents_processed": len(results),
            "total_chunks": total_chunks,
            "details": results
        }
        
    except Exception as e:
        logger.error(f"Error reindexing: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents/list")
async def list_documents(token: str = Depends(verify_token)):
    """
    Lista todos los documentos y estadísticas
    """
    try:
        stats = doc_processor.get_stats()
        
        return {
            "status": "success",
            "statistics": stats
        }
        
    except Exception as e:
        logger.error(f"Error listing documents: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models")
async def list_models(token: str = Depends(verify_token)):
    """
    Lista modelos disponibles en Ollama
    """
    try:
        models = ollama_client.list_models()
        
        return {
            "status": "success",
            "models": models,
            "default_model": ollama_client.default_model
        }
        
    except Exception as e:
        logger.error(f"Error listing models: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/models/pull/{model_name}")
async def pull_model(model_name: str, token: str = Depends(verify_token)):
    """
    Descarga un modelo de Ollama
    """
    try:
        result = ollama_client.pull_model(model_name)
        return result
        
    except Exception as e:
        logger.error(f"Error pulling model: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ============================================
# STARTUP
# ============================================

@app.on_event("startup")
async def startup_event():
    """
    Ejecutar al inicio de la aplicación
    """
    logger.info("=" * 50)
    logger.info("JesusAI API Starting...")
    logger.info("=" * 50)
    
    # Verificar Ollama
    health = ollama_client.health_check()
    if health["status"] == "healthy":
        logger.info(f"✅ Ollama conectado: {ollama_client.host}")
        logger.info(f"✅ Modelos disponibles: {health['models_available']}")
    else:
        logger.error(f"❌ Ollama no disponible: {health.get('error')}")
    
    # Estadísticas de documentos
    stats = doc_processor.get_stats()
    logger.info(f"📄 Documentos indexados: {stats['total_pdfs']}")
    logger.info(f"📊 Chunks totales: {stats['total_chunks']}")
    
    logger.info("=" * 50)
    logger.info("JesusAI API Ready!")
    logger.info("=" * 50)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
