# app/document_processor.py
import logging
import os
from typing import List, Dict
from pathlib import Path
import pickle
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentProcessor:
    """
    Procesa PDFs y crea vectorstore para RAG
    """
    
    def __init__(
        self,
        documents_path: str = "/app/documents",
        vectorstore_path: str = "/app/vectorstore"
    ):
        self.documents_path = Path(documents_path)
        self.vectorstore_path = Path(vectorstore_path)
        self.vectorstore = None
        
        # Crear directorios si no existen
        self.documents_path.mkdir(parents=True, exist_ok=True)
        self.vectorstore_path.mkdir(parents=True, exist_ok=True)
        
        # Inicializar embeddings
        logger.info("Inicializando embeddings...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cuda'}
        )
        
        # Text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        
        logger.info("DocumentProcessor inicializado")
    
    def load_vectorstore(self):
        """Carga el vectorstore existente"""
        try:
            chroma_path = self.vectorstore_path / "chroma.sqlite3"
            
            if chroma_path.exists():
                logger.info("Cargando vectorstore existente...")
                self.vectorstore = Chroma(
                    persist_directory=str(self.vectorstore_path),
                    embedding_function=self.embeddings
                )
                logger.info("Vectorstore cargado correctamente")
            else:
                logger.warning("No existe vectorstore, necesita indexar documentos")
        except Exception as e:
            logger.error(f"Error cargando vectorstore: {e}")
            self.vectorstore = None
    
    def index_document(self, file_path: Path) -> int:
        """
        Indexa un documento PDF individual
        
        Returns:
            Número de chunks creados
        """
        try:
            logger.info(f"Indexando documento: {file_path.name}")
            
            # Cargar PDF
            loader = PyPDFLoader(str(file_path))
            pages = loader.load()
            
            # Dividir en chunks
            chunks = self.text_splitter.split_documents(pages)
            
            logger.info(f"Documento dividido en {len(chunks)} chunks")
            
            # Agregar al vectorstore
            if self.vectorstore is None:
                self.vectorstore = Chroma.from_documents(
                    documents=chunks,
                    embedding=self.embeddings,
                    persist_directory=str(self.vectorstore_path)
                )
            else:
                self.vectorstore.add_documents(chunks)
            
            # Persistir
            self.vectorstore.persist()
            
            logger.info(f"Documento {file_path.name} indexado correctamente")
            return len(chunks)
            
        except Exception as e:
            logger.error(f"Error indexando {file_path.name}: {e}")
            return 0
    
    def index_all_documents(self) -> Dict[str, int]:
        """
        Indexa todos los PDFs de la carpeta documents
        
        Returns:
            Dict con nombre de archivo y cantidad de chunks
        """
        results = {}
        
        try:
            # Limpiar vectorstore anterior
            logger.info("Reiniciando vectorstore...")
            self.vectorstore = None
            
            # Obtener todos los PDFs
            pdf_files = list(self.documents_path.glob("*.pdf"))
            
            if not pdf_files:
                logger.warning("No se encontraron archivos PDF")
                return results
            
            logger.info(f"Encontrados {len(pdf_files)} archivos PDF")
            
            # Indexar cada PDF
            for pdf_file in pdf_files:
                chunks_count = self.index_document(pdf_file)
                results[pdf_file.name] = chunks_count
            
            logger.info(f"Indexación completada: {sum(results.values())} chunks totales")
            
            return results
            
        except Exception as e:
            logger.error(f"Error en indexación masiva: {e}")
            return results
    
    def get_context_for_query(self, query: str, k: int = 4) -> str:
        """
        Obtiene contexto relevante para una consulta
        
        Args:
            query: Pregunta del usuario
            k: Número de chunks a recuperar
            
        Returns:
            Texto con contexto relevante
        """
        try:
            if self.vectorstore is None:
                self.load_vectorstore()
            
            if self.vectorstore is None:
                logger.warning("Vectorstore no disponible")
                return ""
            
            # Buscar documentos similares
            docs = self.vectorstore.similarity_search(query, k=k)
            
            if not docs:
                return ""
            
            # Formatear contexto
            context_parts = []
            for i, doc in enumerate(docs, 1):
                source = doc.metadata.get('source', 'Unknown')
                page = doc.metadata.get('page', '?')
                context_parts.append(
                    f"[Documento {i} - {Path(source).name}, Página {page}]\n{doc.page_content}"
                )
            
            context = "\n\n---\n\n".join(context_parts)
            
            logger.info(f"Contexto recuperado: {len(docs)} documentos")
            
            return context
            
        except Exception as e:
            logger.error(f"Error obteniendo contexto: {e}")
            return ""
    
    def search(self, query: str, k: int = 4) -> List[Dict]:
        """Búsqueda básica (compatibilidad)"""
        try:
            context = self.get_context_for_query(query, k)
            if not context:
                return []
            
            return [{"content": context, "metadata": {}}]
        except:
            return []
    
    def reindex(self) -> bool:
        """Reindexa todos los documentos"""
        try:
            results = self.index_all_documents()
            return len(results) > 0
        except:
            return False
    
    def get_stats(self) -> Dict:
        """Obtiene estadísticas del sistema"""
        pdf_count = 0
        total_chunks = 0
        
        # Contar PDFs
        if self.documents_path.exists():
            pdf_count = len(list(self.documents_path.glob("*.pdf")))
        
        # Contar chunks en vectorstore
        if self.vectorstore is not None:
            try:
                total_chunks = self.vectorstore._collection.count()
            except:
                total_chunks = 0
        
        return {
            "documents_path": str(self.documents_path),
            "vectorstore_path": str(self.vectorstore_path),
            "vectorstore_ready": self.vectorstore is not None,
            "total_pdfs": pdf_count,
            "total_chunks": total_chunks
        }
