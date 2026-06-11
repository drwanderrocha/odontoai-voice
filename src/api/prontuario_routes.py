"""Rotas REST do Prontuário Odontológico."""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from src.database import get_session
from src.models.prontuario import (
    DentalRecordCreate,
    DentalRecordUpdate,
    PatientCreate,
    PatientUpdate,
    PrescriptionCreate,
    TreatmentPlanCreate,
)
from src.services import prontuario_service as svc

router = APIRouter(prefix="/api", tags=["Prontuário"])


# ── Patients ────────────────────────────────────────────────────

@router.get("/patients")
async def list_patients(
    nome: Optional[str] = Query(None, description="Filtrar por nome"),
    cpf: Optional[str] = Query(None, description="Filtrar por CPF"),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    session: AsyncSession = Depends(get_session),
):
    return await svc.list_patients(session, nome=nome, cpf=cpf, skip=skip, limit=limit)


@router.post("/patients", status_code=201)
async def create_patient(data: PatientCreate, session: AsyncSession = Depends(get_session)):
    existing = await svc.get_patient_by_cpf(session, data.cpf)
    if existing:
        raise HTTPException(status_code=409, detail="Paciente com este CPF já existe")
    return await svc.create_patient(session, data)


@router.get("/patients/{patient_id}")
async def get_patient(patient_id: int, session: AsyncSession = Depends(get_session)):
    patient = await svc.get_patient(session, patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Paciente não encontrado")
    return patient


@router.put("/patients/{patient_id}")
async def update_patient(
    patient_id: int, data: PatientUpdate, session: AsyncSession = Depends(get_session)
):
    patient = await svc.update_patient(session, patient_id, data)
    if not patient:
        raise HTTPException(status_code=404, detail="Paciente não encontrado")
    return patient


@router.delete("/patients/{patient_id}", status_code=204)
async def delete_patient(patient_id: int, session: AsyncSession = Depends(get_session)):
    if not await svc.delete_patient(session, patient_id):
        raise HTTPException(status_code=404, detail="Paciente não encontrado")


# ── Dental Records ──────────────────────────────────────────────

@router.get("/records")
async def list_records(
    patient_id: Optional[int] = Query(None, description="Filtrar por paciente"),
    status: Optional[str] = Query(None, description="Filtrar por status"),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    session: AsyncSession = Depends(get_session),
):
    return await svc.list_records(session, patient_id=patient_id, status=status, skip=skip, limit=limit)


@router.post("/records", status_code=201)
async def create_record(data: DentalRecordCreate, session: AsyncSession = Depends(get_session)):
    patient = await svc.get_patient(session, data.patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Paciente não encontrado")
    return await svc.create_record(session, data)


@router.get("/records/{record_id}")
async def get_record(record_id: int, session: AsyncSession = Depends(get_session)):
    record = await svc.get_record(session, record_id)
    if not record:
        raise HTTPException(status_code=404, detail="Registro não encontrado")
    return record


@router.put("/records/{record_id}")
async def update_record(
    record_id: int, data: DentalRecordUpdate, session: AsyncSession = Depends(get_session)
):
    record = await svc.update_record(session, record_id, data)
    if not record:
        raise HTTPException(status_code=404, detail="Registro não encontrado")
    return record


@router.delete("/records/{record_id}", status_code=204)
async def delete_record(record_id: int, session: AsyncSession = Depends(get_session)):
    if not await svc.delete_record(session, record_id):
        raise HTTPException(status_code=404, detail="Registro não encontrado")


# ── Treatment Plans ─────────────────────────────────────────────

@router.get("/treatment-plans")
async def list_treatment_plans(
    patient_id: Optional[int] = Query(None, description="Filtrar por paciente"),
    status: Optional[str] = Query(None, description="Filtrar por status"),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    session: AsyncSession = Depends(get_session),
):
    return await svc.list_treatment_plans(session, patient_id=patient_id, status=status, skip=skip, limit=limit)


@router.post("/treatment-plans", status_code=201)
async def create_treatment_plan(data: TreatmentPlanCreate, session: AsyncSession = Depends(get_session)):
    patient = await svc.get_patient(session, data.patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Paciente não encontrado")
    return await svc.create_treatment_plan(session, data)


@router.get("/treatment-plans/{plan_id}")
async def get_treatment_plan(plan_id: int, session: AsyncSession = Depends(get_session)):
    plan = await svc.get_treatment_plan(session, plan_id)
    if not plan:
        raise HTTPException(status_code=404, detail="Plano não encontrado")
    return plan


# ── Prescriptions ───────────────────────────────────────────────

@router.get("/prescriptions")
async def list_prescriptions(
    patient_id: Optional[int] = Query(None, description="Filtrar por paciente"),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    session: AsyncSession = Depends(get_session),
):
    return await svc.list_prescriptions(session, patient_id=patient_id, skip=skip, limit=limit)


@router.post("/prescriptions", status_code=201)
async def create_prescription(data: PrescriptionCreate, session: AsyncSession = Depends(get_session)):
    patient = await svc.get_patient(session, data.patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Paciente não encontrado")
    return await svc.create_prescription(session, data)


@router.get("/prescriptions/{prescription_id}")
async def get_prescription(prescription_id: int, session: AsyncSession = Depends(get_session)):
    prescription = await svc.get_prescription(session, prescription_id)
    if not prescription:
        raise HTTPException(status_code=404, detail="Prescrição não encontrada")
    return prescription


# ── Patient History ─────────────────────────────────────────────

@router.get("/patients/{patient_id}/history")
async def get_patient_history(patient_id: int, session: AsyncSession = Depends(get_session)):
    history = await svc.get_patient_history(session, patient_id)
    if not history:
        raise HTTPException(status_code=404, detail="Paciente não encontrado")
    return history
