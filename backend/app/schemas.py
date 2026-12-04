from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: "UserOut"


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    email: str
    full_name: str
    role: str
    is_active: bool
    created_at: datetime
    last_login: datetime | None = None


class UserCreate(BaseModel):
    email: str
    full_name: str
    password: str = Field(min_length=8)
    role: str = "technician"


class UserUpdate(BaseModel):
    full_name: str | None = None
    role: str | None = None
    is_active: bool | None = None
    password: str | None = Field(default=None, min_length=8)


class PasswordChange(BaseModel):
    old_password: str
    new_password: str = Field(min_length=8)


class PatientBase(BaseModel):
    external_id: str | None = None
    full_name: str
    date_of_birth: date | None = None
    sex: str | None = None
    phone: str | None = None
    address: str | None = None
    height_cm: float | None = Field(default=None, ge=30, le=250)
    weight_kg: float | None = Field(default=None, ge=2, le=400)
    shoe_size_eu: float | None = None
    diabetes: bool = False
    diabetes_type: str | None = None
    diabetes_years: float | None = Field(default=None, ge=0, le=100)
    hba1c: float | None = Field(default=None, ge=3, le=20)
    lops: bool = False
    pad: bool = False
    deformity: bool = False
    prior_ulcer: bool = False
    prior_amputation: bool = False
    esrd: bool = False
    other_conditions: str | None = None
    notes: str | None = None

    @field_validator("full_name")
    @classmethod
    def _name(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("full_name is required")
        return v


class PatientCreate(PatientBase):
    pass


class PatientUpdate(PatientBase):
    full_name: str | None = None  # type: ignore[assignment]

    @field_validator("full_name")
    @classmethod
    def _name(cls, v):
        return v.strip() if v else v


class PatientOut(PatientBase):
    model_config = ConfigDict(from_attributes=True)
    id: int
    created_at: datetime
    updated_at: datetime
    n_assessments: int = 0
    last_risk: str | None = None


class RecordingOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    side: str | None
    original_filename: str
    sha256: str
    size_bytes: int
    uploaded_at: datetime


class AssessmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    patient_id: int
    created_at: datetime
    status: str
    error: str | None = None
    device: dict
    overall_level: str | None = None
    iwgdf_category: int | None = None
    notes: str | None = None
    reviewed_by: int | None = None
    reviewed_at: datetime | None = None
    review_comment: str | None = None
    recordings: list[RecordingOut] = []


class ReviewIn(BaseModel):
    comment: str | None = None


Token.model_rebuild()
