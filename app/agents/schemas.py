from dataclasses import dataclass
from typing import Literal, Annotated, Any
from dataclasses import dataclass
from langgraph.graph import MessagesState
from pydantic import BaseModel, Field

AdditionalInfo = dict[str, Any]

# 路由意图常量
Intent = Literal[
    "chitchat",
    "recommendation_plan",
    "claim",
    "human_handoff",
    "fallback",
]

def merge_additional_info(left: dict[str, AdditionalInfo], right: dict[str, AdditionalInfo]) -> dict[str, AdditionalInfo]:
    """按照AI消息id合并引用信息"""
    if not left:
        return right or {}
    if not right:
        return left
    res = dict(left)
    res.update(right)
    return res




class RouteResult(BaseModel):
    """意图识别结果"""

    intent: Intent = Field(description="本轮消息应该进入的工作流")
    reason: str = Field(description="判断该意图的理由")


class InsuranceAgentState(MessagesState):
    """保险顾问主Graph状态"""

    previous_workflow: Intent
    active_workflow: Intent
    additional_infos: Annotated[dict[str, AdditionalInfo], merge_additional_info]

@dataclass(frozen=True)
class InsuranceAgentContext:
    """保险顾问agent运行时的上下文"""
    user_id: int