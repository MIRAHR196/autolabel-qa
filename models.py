from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Integer, JSON, String
from database import Base


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=False)
    total_objects = Column(Integer, nullable=False)
    qa_status = Column(String, nullable=False, index=True)
    annotations = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))