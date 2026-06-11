"""Modelos de Prontuário Odontológico.

SQLAlchemy ORM models + Pydantic v2 schemas para validação e serialização.
"""

import re
from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, Field, field_validator
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import relationship

from src.database import Base


# ── Utilitário de CPF ───────────────────────────────────────────

def validar_cpf(cpf: str) -> bool:
    cpf = re.sub(r"\D", "", cpf)
    if len(cpf) != 11 or cpf == cpf[0] * 11:
        return False
    for i in range(9, 11):
        soma = sum(int(cpf[j]) * (i + 1 - j) for j in range(i))
        digito = 11 - soma % 11
        if digito > 9:
            digito = 0
        if int(cpf[i]) != digito:
            return False
    return True


def formatar_cpf(cpf: str) -> str:
    cpf = re.sub(r"\D", "", cpf)
    return f"{cpf[:3]}.{cpf[3:6]}.{cpf[6:9]}-{cpf[9:]}"


# ── SQLAlchemy ORM Models ───────────────────────────────────────

class PatientModel(Base):
    __tablename__ = "patients"

    id = Column(Integer, primary_key=True, autoincrement=True)
    nome = Column(String(200), nullable=False, index=True)
    cpf = Column(String(14), unique=True, nullable=False, index=True)
    data_nascimento = Column(String(10), nullable=False)
    telefone = Column(String(20))
    email = Column(String(200))
    endereco = Column(Text)
    convenio = Column(String(100))
    observacoes = Column(Text)
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())

    records = relationship("DentalRecordModel", back_populates="patient", cascade="all, delete-orphan")
    treatment_plans = relationship("TreatmentPlanModel", back_populates="patient", cascade="all, delete-orphan")
    prescriptions = relationship("PrescriptionModel", back_populates="patient", cascade="all, delete-orphan")


class DentalRecordModel(Base):
    __tablename__ = "dental_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False, index=True)
    data_consulta = Column(String(10), nullable=False)
    dentist_id = Column(String(100), nullable=False)
    procedimento = Column(String(200))
    descricao = Column(Text)
    dentes_envolvidos = Column(Text)
    materiais_usados = Column(Text)
    valor = Column(Float)
    status = Column(String(20), default="agendado")
    anotacoes = Column(Text)
    created_at = Column(DateTime, server_default=func.now())

    patient = relationship("PatientModel", back_populates="records")


class TreatmentPlanModel(Base):
    __tablename__ = "treatment_plans"

    id = Column(Integer, primary_key=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False, index=True)
    dentist_id = Column(String(100), nullable=False)
    data_criacao = Column(String(10), nullable=False)
    procedimentos_previstos = Column(Text)
    valor_total = Column(Float)
    status = Column(String(20), default="ativo")
    etapas = Column(Text)
    created_at = Column(DateTime, server_default=func.now())

    patient = relationship("PatientModel", back_populates="treatment_plans")


class PrescriptionModel(Base):
    __tablename__ = "prescriptions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False, index=True)
    dentist_id = Column(String(100), nullable=False)
    data = Column(String(10), nullable=False)
    medicamentos = Column(Text)
    posologia = Column(Text)
    observacoes = Column(Text)
    created_at = Column(DateTime, server_default=func.now())

    patient = relationship("PatientModel", back_populates="prescriptions")


# ── Pydantic Schemas ────────────────────────────────────────────

class PatientBase(BaseModel):
    nome: str = Field(..., min_length=2, max_length=200, description="Nome completo do paciente")
    cpf: str = Field(..., description="CPF (com ou sem pontuação)")
    data_nascimento: str = Field(..., description="Data de nascimento (YYYY-MM-DD)")
    telefone: Optional[str] = Field(None, max_length=20)
    email: Optional[str] = Field(None, max_length=200)
    endereco: Optional[str] = None
    convenio: Optional[str] = Field(None, max_length=100)
    observacoes: Optional[str] = None

    @field_validator("cpf")
    @classmethod
    def validate_cpf(cls, v: str) -> str:
        if not validar_cpf(v):
            raise ValueError("CPF inválido")
        return formatar_cpf(v)

    @field_validator("data_nascimento")
    @classmethod
    def validate_data(cls, v: str) -> str:
        try:
            datetime.strptime(v, "%Y-%m-%d")
        except ValueError:
            raise ValueError("Data deve estar no formato YYYY-MM-DD")
        return v


class PatientCreate(PatientBase):
    pass


class PatientUpdate(BaseModel):
    nome: Optional[str] = Field(None, min_length=2, max_length=200)
    telefone: Optional[str] = Field(None, max_length=20)
    email: Optional[str] = Field(None, max_length=200)
    endereco: Optional[str] = None
    convenio: Optional[str] = Field(None, max_length=100)
    observacoes: Optional[str] = None


class PatientResponse(PatientBase):
    id: int
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class DentalRecordBase(BaseModel):
    patient_id: int
    data_consulta: str = Field(..., description="Data da consulta (YYYY-MM-DD)")
    dentist_id: str = Field(..., description="ID ou nome do dentista")
    procedimento: Optional[str] = None
    descricao: Optional[str] = None
    dentes_envolvidos: Optional[list[str]] = None
    materiais_usados: Optional[list[str]] = None
    valor: Optional[float] = None
    status: str = Field("agendado", pattern=r"^(agendado|em_andamento|concluido|cancelado)$")
    anotacoes: Optional[str] = None

    @field_validator("data_consulta")
    @classmethod
    def validate_data(cls, v: str) -> str:
        try:
            datetime.strptime(v, "%Y-%m-%d")
        except ValueError:
            raise ValueError("Data deve estar no formato YYYY-MM-DD")
        return v


class DentalRecordCreate(DentalRecordBase):
    pass


class DentalRecordUpdate(BaseModel):
    data_consulta: Optional[str] = None
    dentist_id: Optional[str] = None
    procedimento: Optional[str] = None
    descricao: Optional[str] = None
    dentes_envolvidos: Optional[list[str]] = None
    materiais_usados: Optional[list[str]] = None
    valor: Optional[float] = None
    status: Optional[str] = None
    anotacoes: Optional[str] = None


class DentalRecordResponse(DentalRecordBase):
    id: int
    created_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class TreatmentPlanBase(BaseModel):
    patient_id: int
    dentist_id: str
    data_criacao: str = Field(..., description="Data de criação (YYYY-MM-DD)")
    procedimentos_previstos: Optional[list[str]] = None
    valor_total: Optional[float] = None
    status: str = Field("ativo", pattern=r"^(ativo|concluido|cancelado)$")
    etapas: Optional[list[dict]] = None

    @field_validator("data_criacao")
    @classmethod
    def validate_data(cls, v: str) -> str:
        try:
            datetime.strptime(v, "%Y-%m-%d")
        except ValueError:
            raise ValueError("Data deve estar no formato YYYY-MM-DD")
        return v


class TreatmentPlanCreate(TreatmentPlanBase):
    pass


class TreatmentPlanResponse(TreatmentPlanBase):
    id: int
    created_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class PrescriptionBase(BaseModel):
    patient_id: int
    dentist_id: str
    data: str = Field(..., description="Data da prescrição (YYYY-MM-DD)")
    medicamentos: Optional[list[str]] = None
    posologia: Optional[str] = None
    observacoes: Optional[str] = None

    @field_validator("data")
    @classmethod
    def validate_data(cls, v: str) -> str:
        try:
            datetime.strptime(v, "%Y-%m-%d")
        except ValueError:
            raise ValueError("Data deve estar no formato YYYY-MM-DD")
        return v


class PrescriptionCreate(PrescriptionBase):
    pass


class PrescriptionResponse(PrescriptionBase):
    id: int
    created_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class PatientHistory(BaseModel):
    patient: PatientResponse
    records: list[DentalRecordResponse]
    treatment_plans: list[TreatmentPlanResponse]
    prescriptions: list[PrescriptionResponse]
