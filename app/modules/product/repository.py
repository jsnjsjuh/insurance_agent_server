from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from .models import Product


class ProductRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def query_by_category(self, category: str | None = None) -> list[Product]:
        # 1.动态条件
        # 1.1.产品必须是上架的产品
        conditions = [Product.status == "active"]
        # 如果category不为空，添加分类的条件
        if category:
            conditions.append(Product.category == category)

        # SELECT * FROM "products"
        # WHERE status = 'active' AND category = 'medical'
        # order_by id ASC
        result = await self.session.execute(
            select(Product).where(*conditions)
            .order_by(Product.id.asc())
        )

        return result.scalars().all()


    async def find_candidates(self, categories: list[str], premium_min: Decimal | None, limit_per_category: int) -> list[Product]:
        """查询所有候选产品"""
        candidate_products: list[Product] = []

        for category in categories:
            conditions = [Product.status == "active", Product.category == category]
            if premium_min is not None:
                conditions.append(Product.min_premium <= premium_min)

            products = await self.session.scalars(
                select(Product)
                .where(*conditions)
                .order_by(Product.min_premium.asc().nullslast(), Product.id.asc())
                .limit(limit_per_category)
            )

            candidate_products.extend(products.all())
        return candidate_products



