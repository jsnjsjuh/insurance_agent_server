from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import delete, select
from app.rag.models import ParentChunk


class ParentChunkRepository:

    def __init__(self, session: AsyncSession):
        self.session = session


    def add_parent_chunk(self, parent_chunk: list[ParentChunk]):
        """添加父块"""
        self.session.add_all(parent_chunk)

    async def delete_by_product(self, product_id: str):
        """根据产品ID删除父块"""
        await self.session.execute(
            delete(ParentChunk).where(ParentChunk.product_id == product_id)
        )

    async def query_by_ids(self, ids: list[str]):
        """根据父块ID查询父块"""
        result = await self.session.scalars(
            select(ParentChunk).where(ParentChunk.id.in_(ids))
        )
        return result.all()