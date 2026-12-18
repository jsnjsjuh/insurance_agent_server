from langchain_ollama import OllamaEmbeddings
from langchain_milvus import Milvus, BM25BuiltInFunction
from app.core.config import settings
from app.core.logging import get_logger
from app.rag.pipeline import RAGPipeline
from app.rag.retriever import ParentChunkRetriever
logger = get_logger(__name__)

embeddings = OllamaEmbeddings(
    model="qwen3-embedding:4b",
    dimensions=2560,
)

vector_store = Milvus(
    embedding_function=embeddings,
    collection_name="insurance_collection",
    vector_field=["dense", "sparse"],
    builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),
    connection_args={"uri": settings.rag.milvus_url},
    auto_id=True,
)


# 2.创建Pipeline
rag_pipeline = RAGPipeline(vector_store)
# 3.创建Retriever
retriever = ParentChunkRetriever(vector_store)

# 4.关闭资源
def close_rag():
    rag_pipeline.close()
    vector_store.client.close()
    logger.info("rag_pipeline和vector_store已关闭~")


__all__ = ['rag_pipeline', 'retriever', 'close_rag']