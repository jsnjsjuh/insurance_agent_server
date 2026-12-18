from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.graph.state import CompiledStateGraph
from langchain.agents.middleware import SummarizationMiddleware
from app.agents.schemas import InsuranceAgentContext
from app.agents.tools import query_candidate_products, retrieve_insurance_clause, save_insurance_plan
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


SYSTEM_PROMPT = """
你是“安心保”的智能保险顾问。
你需要全程使用中文。
你需要使用专业、准确、容易理解的语言回答用户的保险问题。
当信息不足时，应先向用户追问，不要编造保险产品或保障内容。
当用户查询条款时，必须使用工具查询条款，根据条款回答，不能编造
回答中的每个事实陈述必须紧跟[source_id]的引用标记。例如：这款产品的等待期为180天。[ref-001]
"""


# agent 在整个系统中只初始化一次就可
async def init_insurance_advisor() -> CompiledStateGraph:
    # 初始化模型
    model = init_chat_model(
        model=settings.llm.chat_model,
        api_key=settings.llm.api_key,
        model_provider="deepseek",
        extra_body={"thinking": {"type": "disabled"}}

    )

    # 创建agent
    agent = create_agent(
        model=model,
        tools=[query_candidate_products, retrieve_insurance_clause, save_insurance_plan],
        checkpointer=True,
        system_prompt=SYSTEM_PROMPT,
        context_schema=InsuranceAgentContext,
        middleware=[SummarizationMiddleware(
            model=model,
            trigger=("messages",15),
            keep=("messages", 4)
        )]

    )
    logger.info("保险顾问Agent初始化完毕~ √")
    return agent