from langchain_milvus import Milvus
from pymilvus import Function, FunctionType
from app.rag.repository import ParentChunkRepository
from app.infra.database import AsyncSessionFactory

def create_cross_encoder_ranker(query: str):
    return Function(
        name="dashscope_semantic_ranker",           # ranker名词，唯一即可
        input_field_names=["text"],                 # 原始文档字段
        function_type=FunctionType.RERANK,          # ranker类型，这里是固定值
        params={
            "reranker": "model",                    # rerank类型，基于模型rerank，也就是cross-encoder
            "provider": "ali",                      # rerank模型提供者
            "model_name": "gte-rerank-v2",          # rerank模型名称
            "queries": [query],                     # 查询条件
            "max_client_batch_size": 5,             # 向模型发送请求时的批处理限制
        },
    )


class ParentChunkRetriever:
    """父块检索器"""
    def __init__(self, vector_store: Milvus):
        self.vector_store = vector_store

    async def retrieve(self, query: str, k: int, product_id: int):
        # 混合检索，召回子块
        child_chunks = await self.vector_store.asimilarity_search(
            query=query,
            k=k,
            expr=f"product_id == {product_id}",
            fetch_k=10,
            reranker=create_cross_encoder_ranker(query)

        )
        # 根据子块的metadata取parent_id，去重后查询父块
        parent_ids = list(dict.fromkeys(chunk.metadata.get("parent_id") for chunk in child_chunks))

        if not parent_ids:
            return []

        async with AsyncSessionFactory() as session:
            repo = ParentChunkRepository(session)
            parents = await repo.query_by_ids(parent_ids)

        parent_chunk_map = {str(parent.id): parent for parent in parents}

        return [parent_chunk_map.get(parent_id) for parent_id in parent_ids]