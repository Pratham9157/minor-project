"""Database schema.

users ──< patients (created_by) ──< assessments ──< recordings
                                         └── report (JSON + arrays on disk)
audit_log records every create/update/delete/view of clinical data.
"""
from __future__ import annotations

from datetime import date, datetime, timezone

from sqlalchemy import JSON, Boolean, Date, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


def now():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(255))
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(32), default="technician")   # admin | clinician | technician
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    last_login: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Patient(Base):
    __tablename__ = "patients"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    external_id: Mapped[str | None] = mapped_column(String(64), unique=True, nullable=True, index=True)  # MRN
    full_name: Mapped[str] = mapped_column(String(255), index=True)
    date_of_birth: Mapped[date | None] = mapped_column(Date, nullable=True)
    sex: Mapped[str | None] = mapped_column(String(16), nullable=True)
    phone: Mapped[str | None] = mapped_column(String(32), nullable=True)
    address: Mapped[str | None] = mapped_column(Text, nullable=True)
    height_cm: Mapped[float | None] = mapped_column(Float, nullable=True)
    weight_kg: Mapped[float | None] = mapped_column(Float, nullable=True)
    shoe_size_eu: Mapped[float | None] = mapped_column(Float, nullable=True)
    # clinical history (drives IWGDF stratification)
    diabetes: Mapped[bool] = mapped_column(Boolean, default=False)
    diabetes_type: Mapped[str | None] = mapped_column(String(16), nullable=True)
    diabetes_years: Mapped[float | None] = mapped_column(Float, nullable=True)
    hba1c: Mapped[float | None] = mapped_column(Float, nullable=True)
    lops: Mapped[bool] = mapped_column(Boolean, default=False)
    pad: Mapped[bool] = mapped_column(Boolean, default=False)
    deformity: Mapped[bool] = mapped_column(Boolean, default=False)
    prior_ulcer: Mapped[bool] = mapped_column(Boolean, default=False)
    prior_amputation: Mapped[bool] = mapped_column(Boolean, default=False)
    esrd: Mapped[bool] = mapped_column(Boolean, default=False)
    other_conditions: Mapped[str | None] = mapped_column(Text, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)
    assessments: Mapped[list["Assessment"]] = relationship(back_populates="patient", cascade="all, delete-orphan",
                                                         order_by="Assessment.created_at.desc()")

    def age(self) -> float | None:
        if not self.date_of_birth:
            return None
        return round((date.today() - self.date_of_birth).days / 365.25, 1)

    def clinical_dict(self) -> dict:
        return dict(diabetes=self.diabetes, lops=self.lops, pad=self.pad, deformity=self.deformity,
                    prior_ulcer=self.prior_ulcer, prior_amputation=self.prior_amputation, esrd=self.esrd,
                    age=self.age(), weight_kg=self.weight_kg, height_cm=self.height_cm)


class Assessment(Base):
    """One measurement session: 1-2 foot recordings -> one report."""
    __tablename__ = "assessments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"), index=True)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    status: Mapped[str] = mapped_column(String(16), default="pending")   # pending | processing | done | failed
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    device: Mapped[dict] = mapped_column(JSON, default=dict)               # acquisition config used
    clinical_snapshot: Mapped[dict] = mapped_column(JSON, default=dict)    # clinical inputs at analysis time
    report: Mapped[dict | None] = mapped_column(JSON, nullable=True)       # report without figures
    report_dir: Mapped[str | None] = mapped_column(String(512), nullable=True)
    overall_level: Mapped[str | None] = mapped_column(String(16), nullable=True)
    iwgdf_category: Mapped[int | None] = mapped_column(Integer, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    review_comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    patient: Mapped[Patient] = relationship(back_populates="assessments")
    recordings: Mapped[list["Recording"]] = relationship(back_populates="assessment", cascade="all, delete-orphan")


class Recording(Base):
    __tablename__ = "recordings"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    assessment_id: Mapped[int] = mapped_column(ForeignKey("assessments.id", ondelete="CASCADE"), index=True)
    side: Mapped[str | None] = mapped_column(String(1), nullable=True)
    original_filename: Mapped[str] = mapped_column(String(255))
    stored_path: Mapped[str] = mapped_column(String(512))
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(Integer)
    uploaded_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    assessment: Mapped[Assessment] = relationship(back_populates="recordings")


class AuditLog(Base):
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    action: Mapped[str] = mapped_column(String(64))
    entity: Mapped[str] = mapped_column(String(32))
    entity_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    detail: Mapped[dict | None] = mapped_column(JSON, nullable=True)
