import json
from decimal import Decimal
from fastapi.encoders import jsonable_encoder
from langchain.tools import tool
from langchain_core.callbacks.manager import dispatch_custom_event
from langgraph.prebuilt import ToolRuntime
from langgraph.types import interrupt
from sqlalchemy.orm import DeclarativeBase
from app.common.models import Base
from app.agents.schemas import InsuranceAgentContext
from app.modules.insurance_plan.schemas import InsurancePlanCreate
from app.modules.insurance_plan.service import InsurancePlanService
from app.modules.product.models import Product
from app.infra.database import AsyncSessionFactory
from app.modules.product.schemas import ProductResponse
from app.modules.product.service import ProductService
from app.rag.models import ParentChunk


@tool
async def query_candidate_products(
        categories: list[str],
        premium_min: Decimal | None = None,
        limit_per_category: int = 5
):
    """
    根据险种和保费条件查询可用于推荐的候选保险产品。当用户咨询具体保险产品或需要保险产品推荐时使用。

    Args:
        categories: 产品分类列表，可选值 medical、critical_illness、life、accident。
        premium_min: 最低保费上限，可选参数，只返回最低保费小于该值的产品。
        limit_per_category: 每个险种最多返回的产品数量，可选参数，默认5。
    """
    async with AsyncSessionFactory() as session:
        # 初始化service
        service = ProductService(session)
        # 调用service得到候选产品
        products: list[Product] = await service.list_candidates(categories, premium_min, limit_per_category)

        # 返回给AI，最好是把Product处理成json格式
        return jsonable_encoder(products)



@tool
async def retrieve_insurance_clause(query: str, k: int, product_id: int):
    """
    查询指定保险产品的条款内容

    Args:
        query: 需要从保险条例中查询的问题
        k: 返回文档的个数
        product_id: 保险产品的id
    """
    from app.rag import retriever
    chunks: list[ParentChunk] = await retriever.retrieve(query, k, product_id)
    if not chunks:
        return "没有查询到相关保险条款。"

    # 把model转化字典数据
    sources = {
        # 给文档编号，最终格式{“ref-001:{"content": ""}}
        f"ref-{i:03d}": {
            "product_id": chunk.product_id,
            "clause_name": chunk.clause_name,
            "section_path": chunk.section_path,
            "content": chunk.content,
        }
        for i, chunk in enumerate(chunks, start=1)
    }
    dispatch_custom_event(
        name="additional_info",
        data={"type": "additional_info", "data": sources}
    )

    return json.dumps(sources, ensure_ascii=False)

@tool
async def save_insurance_plan(plan: InsurancePlanCreate, runtime: ToolRuntime[InsuranceAgentContext]) -> dict[str, str]:
    """
    请用户确认后，保存当前保险推荐方案。

    """
    from app.modules.users.models import User
    print(("当前已注册的的表：", Base.metadata.tables.keys()))

    decision = interrupt(   # 中断执行，把方案发给用户看看
        {
            "plan": plan.model_dump(mode='json'),
            "confirm_info": "是否确认保存这份保险推荐方案?",
            "action": ["approve", "reject"]
        }
    )
    if decision.get("action") != "approve":
        return {"message": f"用户取消保存保险方案，原因：{decision.get("reject_reason")}"}

    async with AsyncSessionFactory() as session:
        service = InsurancePlanService(session)
        plan_id = await service.create_plan(data=plan, user_id=runtime.context.user_id)

        return {"plan_id": str(plan_id), "message": "保险方案保存成功"}
