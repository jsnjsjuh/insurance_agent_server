from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langgraph.types import Command
from .schemas import InsuranceAgentState, Intent
from langchain_core.messages import AIMessage, BaseMessage
from .intent_router import router
from .chitchat import chitchat
from app.agents.insurance_advisor import init_insurance_advisor

def route_node(state: InsuranceAgentState) -> Command[Intent]:
    # 获取上一轮的路由结果
    previous_workflow = state.get("active_workflow", "")
    # 获取用户本轮的提问消息
    messages = state["messages"]
    # 准备上下文
    previous_ai_message = find_previous_ai_message(messages)
    context = f"上一轮工作流：{previous_workflow} \n 上一轮ai回复消息：{previous_ai_message}"
    # 调用路由工具，完成意图识别
    result = router.route(messages[-1].text, context)

    if isinstance(result, str):
        return Command(
            update={
                "previous_workflow": previous_workflow,
                "active_workflow": "chitchat",
                "messages": [AIMessage(result)]
            },
            goto=END
    )

    return Command(
        update={"previous_workflow": previous_workflow, "active_workflow": result.intent},
        goto=result.intent
    )

def find_previous_ai_message(messages: list[BaseMessage]) -> str:
    ""
    for message in reversed(messages[:-1]):
        if not isinstance(message, AIMessage):
            continue
        if message.tool_calls:
            continue
        if message.text:
            return message.text
    return ""


# 保险方案推荐节点
# def recommendation_node(state: InsuranceAgentState):
    return {"messages": [AIMessage("保险方案推荐功能未完成")]}

# 理赔节点
def claim_node(state: InsuranceAgentState):
    return {"messages": [AIMessage("理赔功能未完成")]}

# 闲聊节点
# def chitchat_node(state: InsuranceAgentState):
    return {"messages": [AIMessage("闲聊什么啊")]}

# 人工节点
def human_handoff_node(state: InsuranceAgentState):
    return {"messages": [AIMessage("人工功能未完成")]}

# fallback
def fallback_node(state: InsuranceAgentState):
    return {"messages": [AIMessage("")]}

# 创建graph

async def init_insurance_agent(checkpointer: AsyncPostgresSaver):
    builder = StateGraph(state_schema=InsuranceAgentState)
    # 添加节点
    builder.add_node("route", route_node)
    builder.add_node("recommendation_plan", await init_insurance_advisor())
    builder.add_node("claim", claim_node)
    builder.add_node("chitchat", chitchat.build_chitchat_graph())
    builder.add_node("human_handoff", human_handoff_node)
    builder.add_node("fallback", fallback_node)
    # 添加边
    builder.add_edge(START, "route")
    builder.add_edge("recommendation_plan", END)
    builder.add_edge("claim", END)
    builder.add_edge("chitchat", END)
    builder.add_edge("human_handoff", END)
    builder.add_edge("fallback", END)
    # 编译图
    return builder.compile(checkpointer=checkpointer)