from sqlalchemy.ext.asyncio import AsyncSession
from .models import ChatThread
from sqlalchemy import select

class ChatThreadRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def add(self, chat_thread: ChatThread):
        """添加新的客服对话"""
        self.session.add(chat_thread)

    async def list_by_user_id(self, user_id: int):
        """根据用户ID获取所有客服对话"""
        # 根据用户ID查询所有客服对话
        threads = await self.session.scalars(
            # select * from chat_thread where user_id = 1
            select(ChatThread)
            .where(ChatThread.user_id == user_id)
            .order_by(ChatThread.updated_at.desc(), ChatThread.created_at.desc())
        )
        return threads.all()


    async def required_owner(self, user_id: int, id: str) -> ChatThread:
        """检查当前用户是否是客服对话的所有者"""
        return await self.session.scalar(
            select(ChatThread).where(ChatThread.id == id, ChatThread.user_id == user_id)

        )

    async def delete(self, thread: ChatThread) -> None:

        await self.session.delete(thread)


