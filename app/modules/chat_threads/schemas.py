from datetime import datetime
from typing import Literal, Any, Optional

from app.common.schemas import BaseSchema
from pydantic import Field, field_validator
from uuid import UUID


class ChatThreadCreate(BaseSchema):
    """创建会话请求"""
    title: str = Field(default="新会话", description="会话标题", max_length=200, min_length=1)

    @field_validator("title", mode="before")
    @classmethod
    def normalize_title(cls, value: str) -> str:
        """规范化标题"""
        return value.strip()


class ChatThreadResponse(BaseSchema):
    """会话响应"""
    id: UUID
    title: str
    created_at: datetime
    updated_at: datetime


class ChatMessageResponse(BaseSchema):
    """历史消息"""
    role: Literal["user", "assistant"]
    content: str
    additional_info: Optional[dict] = None

class ChatHistoryResponse(BaseSchema):
    """"""
    thread_id: UUID
    messages: list[ChatMessageResponse]
