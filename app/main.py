import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn

from app.core.exceptions import ApplicationError
from app.core.logging import configure_logging, get_logger
from app.core.config import settings
from app.modules.chat_threads.exceptions import ChatThreadNotFound

# 日志配置
configure_logging(settings.logging.level)
# 获取日志记录器
logger = get_logger(__name__)

# 初始化生命周期钩子
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("项目启动中，正在初始化...")
    from app.infra.database import check_database, close_database
    from app.infra.checkpointer import init_checkpointer, close_checkpointer
    from app.agents.orchestrator import init_insurance_agent
    from app.rag import close_rag

    try:
        # 导入数据库管理函数，完成初始化
        # 初始化数据库链接池
        await check_database()
        # 初始化chekpointer
        checkpointer = await init_checkpointer()
        # 初始化Agent,并将其保存在全局state中，一切进入fastapi的请求都共享这个state
        app.state.agent = await init_insurance_agent(checkpointer)
        yield
    finally:
        logger.info("应用关闭中...")
        # 关闭rag
        close_rag()
        # 关闭数据库连接池
        await close_database()
        # 关闭checkpointer连接池
        await close_checkpointer()


# 初始化FastAPI
app = FastAPI(
    title=settings.app.name,
    debug=settings.app.debug,
    lifespan=lifespan
)
#
from app.modules.product.router import router as product_router
from app.modules.chat_threads.router import router as chat_threads_router
from app.modules.chat.router import router as chat_router

app.include_router(product_router)
app.include_router(chat_threads_router)
app.include_router(chat_router)



# 测试接口，健康检测
@app.get("/healthy", summary="健康检测接口")
async def healthy() -> dict[str, str]:
    logger.info("健康检测接口正常调用")
    return {"status": "ok"}


@app.exception_handler(ApplicationError)
def handler_exception(request: Request, exc: ApplicationError):
    logging.error(f"处理异常，请求路径：{request.url}，异常信息：{exc}")
    return JSONResponse(content={"code": exc.code, "message": exc.message}, status_code=exc.status_code)





if __name__ == "__main__":
    import sys
    uvicorn.run(
        "app.main:app",
        host=settings.app.host,
        port=settings.app.port,
        reload=False,
        loop= "asyncio:SelectorEventLoop" if sys.platform == "win32" else "auto",
    )