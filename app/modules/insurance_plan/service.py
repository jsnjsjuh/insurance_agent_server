from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.insurance_plan.repository import InsurancePlanRepository
from app.modules.insurance_plan.schemas import InsurancePlanCreate


class InsurancePlanService:

    def __init__(self, session: AsyncSession,):
        self.session = session
        self.repository = InsurancePlanRepository(session)

    async def create_plan(self, data: InsurancePlanCreate, user_id: int):

        try:
            plan = await self.repository.create(data, user_id)
            await self.session.commit()
            return plan.id
        except Exception:
            await self.session.rollback()
            raise

