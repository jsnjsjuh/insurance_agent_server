from langchain.chat_models import init_chat_model
from langgraph.constants import START, END
from langgraph.graph import StateGraph

from app.core.config import settings
from .schemas import InsuranceAgentState
from langchain_core.messages import AIMessage, SystemMessage
from app.core.logging import get_logger

logger = get_logger(__name__)

MAX_COUNT = 2

SYSTEM_MESSAGE = """
你是保险智能客服，负责处理与保险业务无关的普通聊天。

要求：
1. 回复友好、自然，最多两句话。
2. 不假装有个人经历、情感、实时信息或外部能力。
3. 不回答医疗、法律、投资等高风险专业建议。
4. 每次回复都自然引导用户回到保险产品、投保或理赔业务。
5. 超出能力范围时，如实说明无法提供。
""".strip()

class ChitChatState(InsuranceAgentState):
    chitchat_count: int


class ChitChatWorkflow:

    def __init__(self):
        self.model = init_chat_model(
            model='deepseek-v4-flash',
            api_key=settings.llm.api_key,
            extra_body={'thinking': {'type': 'disabled'}}
        )

    def chitchat(self,state: ChitChatState):
        # 取出state中的闲聊次数
        count = state.get("chitchat_count", 0) + 1
        # 取出上一轮工作流，如果上一轮工作流不是闲聊则重置count
        if state.get("previous_workflow") != "chitchat":
            count = 0
        # 判断count有没有超出闲聊的最大值
        if count >= MAX_COUNT:
            logger.info("闲聊次数超过最大值，直接返回固定结果")
            return {"messages": [AIMessage("我主要协助处理保险产品、投保和理赔咨询，请告诉我想办理或了解的事项。")]}
        logger.info(f"当前闲聊次数:{count}")
        # 没超出闲聊次数，可以正常对话
        response = self.model.invoke([
            SystemMessage(SYSTEM_MESSAGE),
            *state["messages"]
        ])
        # 返回结果，更新messages，更新count
        return {"messages": [response], "chitchat_count": count }


    def build_chitchat_graph(self):
        # 创建builder
        builder = StateGraph(ChitChatState)

        # 添加节点
        builder.add_node("chitchat", self.chitchat)
        # 添加边
        builder.set_entry_point("chitchat")     # start -> chitchat
        builder.set_finish_point("chitchat")    # chitchat -> end
        # 编译
        return builder.compile(checkpointer=True)

chitchat = ChitChatWorkflow()