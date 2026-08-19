"""SQLite logging for predictions + simple metrics."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import Boolean, DateTime, Float, Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from vdd.config import ROOT

DEFAULT_DB = ROOT / "app" / "data" / "predictions.db"


class Base(DeclarativeBase):
    pass


class PredictionLog(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    image_hash: Mapped[str] = mapped_column(String(64))
    product_id: Mapped[str] = mapped_column(String(64))
    decision: Mapped[str] = mapped_column(String(64))
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    anomaly_score: Mapped[float] = mapped_column(Float)
    needs_review: Mapped[bool] = mapped_column(Boolean, default=False)
    demo_mode: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    reasons: Mapped[str] = mapped_column(String(512), default="")


class PredictionStore:
    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or DEFAULT_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{self.db_path}", future=True)
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(self.engine, expire_on_commit=False)

    def log(
        self,
        *,
        image_bytes: bytes,
        product_id: str,
        decision: str,
        confidence: float | None,
        anomaly_score: float,
        needs_review: bool,
        demo_mode: bool,
        latency_ms: float,
        reasons: list[str] | None = None,
    ) -> int:
        row = PredictionLog(
            created_at=datetime.now(timezone.utc),
            image_hash=hashlib.sha256(image_bytes).hexdigest(),
            product_id=product_id,
            decision=decision,
            confidence=confidence,
            anomaly_score=anomaly_score,
            needs_review=needs_review,
            demo_mode=demo_mode,
            latency_ms=latency_ms,
            reasons=",".join(reasons or [])[:512],
        )
        with Session(self.engine) as session:
            session.add(row)
            session.commit()
            session.refresh(row)
            return int(row.id)

    def summary(self) -> dict:
        with Session(self.engine) as session:
            rows = session.scalars(select(PredictionLog)).all()

        total = len(rows)
        if total == 0:
            return {
                "total": 0,
                "defect_rate": 0.0,
                "review_rate": 0.0,
                "avg_latency_ms": 0.0,
                "by_product": {},
                "by_decision": {},
            }

        defects = sum(1 for r in rows if r.decision in {"defect", "unknown_anomaly"})
        reviews = sum(1 for r in rows if r.needs_review)
        by_product: dict[str, int] = {}
        by_decision: dict[str, int] = {}
        for r in rows:
            by_product[r.product_id] = by_product.get(r.product_id, 0) + 1
            by_decision[r.decision] = by_decision.get(r.decision, 0) + 1

        return {
            "total": total,
            "defect_rate": defects / total,
            "review_rate": reviews / total,
            "avg_latency_ms": sum(r.latency_ms for r in rows) / total,
            "by_product": by_product,
            "by_decision": by_decision,
        }
