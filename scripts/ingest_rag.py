"""构建 RAG 知识库。

流程：
1. 初始化 Embedding 模型与 Milvus 向量库；
2. 初始化 RAGPipeline；
3. 查询所有上架产品；
4. 逐个产品解析保险条款，切分父子块并写入 Milvus / PostgreSQL。

用法（在项目根目录执行）：
    python scripts/ingest_rag.py             # 全量构建
    python scripts/ingest_rag.py 1 2 3       # 只构建指定产品 ID
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# 直接以脚本方式运行时，把项目根目录加入 sys.path，保证能导入 app 包
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_milvus import BM25BuiltInFunction, Milvus
from langchain_ollama import OllamaEmbeddings

from app.core.config import APP_ROOT, settings
from app.core.logging import configure_logging, get_logger
from app.infra.database import AsyncSessionFactory, close_database
from app.modules.product.service import ProductService
from app.rag.pipeline import RAGPipeline

logger = get_logger(__name__)

# 与 notebooks/day09/rag_pipeline.ipynb 保持一致
EMBEDDING_MODEL = "qwen3-embedding:4b"
EMBEDDING_DIMENSIONS = 2560
COLLECTION_NAME = "insurance_collection"

# 保险条款 PDF 存放目录
KB_DIR = APP_ROOT / "data" / "raw" / "kb"


def build_vector_store() -> Milvus:
    """初始化 Embedding 模型与 Milvus 向量库。"""
    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        dimensions=EMBEDDING_DIMENSIONS,
    )
    return Milvus(
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
        vector_field=["dense", "sparse"],
        builtin_function=BM25BuiltInFunction(
            analyzer_params={"type": "chinese"}
        ),
        connection_args={"uri": settings.rag.milvus_url},
        auto_id=True,
    )


async def ingest_products(product_ids: list[int] | None = None) -> None:
    """查询产品并构建 RAG 知识库。"""
    vector_store = build_vector_store()
    pipeline = RAGPipeline(vector_store)

    try:
        # 1.查询所有上架产品
        async with AsyncSessionFactory() as session:
            products = await ProductService(session).list_products()

        # 2.可按产品 ID 过滤，方便只重建部分知识库
        if product_ids:
            products = [p for p in products if p.id in product_ids]

        if not products:
            logger.warning("未查询到需要构建知识库的产品")
            return

        logger.info("开始构建 RAG 知识库", total=len(products))

        success, failed, skipped = 0, 0, 0
        for index, product in enumerate(products, start=1):
            clause_path = KB_DIR / product.clause_name
            logger.info(
                f"[{index}/{len(products)}] 处理产品",
                product_id=product.id,
                name=product.name,
                clause_name=product.clause_name,
            )

            # 条款文件缺失时跳过，避免单个产品中断整个构建
            if not clause_path.is_file():
                skipped += 1
                logger.warning(
                    "条款文件不存在，已跳过",
                    product_id=product.id,
                    path=str(clause_path),
                )
                continue

            try:
                await pipeline.ingest(product)
                success += 1
                logger.info("产品知识库构建完成✅️", product_id=product.id, name=product.name)
            except Exception:
                failed += 1
                logger.exception("产品知识库构建失败❌", product_id=product.id, name=product.name)

        logger.info(
            "RAG 知识库构建结束",
            total=len(products),
            success=success,
            failed=failed,
            skipped=skipped,
        )
    finally:
        pipeline.close()
        vector_store.client.close()
        await close_database()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建保险产品 RAG 知识库")
    parser.add_argument(
        "product_ids",
        nargs="*",
        type=int,
        help="只构建指定产品 ID，不传则构建全部上架产品",
    )
    return parser.parse_args()


def main() -> None:
    configure_logging(settings.logging.level)
    args = parse_args()
    asyncio.run(ingest_products(args.product_ids or None))


if __name__ == "__main__":
    main()
