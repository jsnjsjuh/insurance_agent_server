from app.common.models import Base, CreateAtMixin, UpdateAtMixin
from sqlalchemy import BigInteger, String
from sqlalchemy.orm import Mapped, mapped_column


class User(Base, CreateAtMixin, UpdateAtMixin):

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    email: Mapped[str] = mapped_column(String(160), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    display_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    status: Mapped[str] = mapped_column(String(30), default="active")