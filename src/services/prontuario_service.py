"""Serviço de Prontuário Odontológico.

CRUD completo para Patient, DentalRecord, TreatmentPlan, Prescription.
Operações assíncronas (SQLAlchemy async) + wrappers síncronos para uso no agente.
"""

import json
from datetime import date
from typing import Any, Optional

from loguru import logger
from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession

from src.database import async_session
from src.models.prontuario import (
    DentalRecordCreate,
    DentalRecordModel,
    DentalRecordResponse,
    DentalRecordUpdate,
    PatientCreate,
    PatientHistory,
    PatientModel,
    PatientResponse,
    PatientUpdate,
    PrescriptionCreate,
    PrescriptionModel,
    PrescriptionResponse,
    TreatmentPlanCreate,
    TreatmentPlanModel,
    TreatmentPlanResponse,
)


def _serialize_list(val: Optional[list[str]]) -> Optional[str]:
    return json.dumps(val, ensure_ascii=False) if val is not None else None


def _deserialize_list(val: Optional[str]) -> Optional[list[str]]:
    return json.loads(val) if val else None


# ── Patient ─────────────────────────────────────────────────────

async def list_patients(
    session: AsyncSession,
    nome: Optional[str] = None,
    cpf: Optional[str] = None,
    skip: int = 0,
    limit: int = 100,
) -> list[PatientResponse]:
    query = select(PatientModel)
    if nome:
        query = query.where(PatientModel.nome.ilike(f"%{nome}%"))
    if cpf:
        query = query.where(PatientModel.cpf.ilike(f"%{cpf}%"))
    query = query.offset(skip).limit(limit).order_by(PatientModel.nome)
    result = await session.execute(query)
    return [PatientResponse.model_validate(p) for p in result.scalars().all()]


async def get_patient(session: AsyncSession, patient_id: int) -> Optional[PatientResponse]:
    result = await session.execute(select(PatientModel).where(PatientModel.id == patient_id))
    patient = result.scalar_one_or_none()
    return PatientResponse.model_validate(patient) if patient else None


async def get_patient_by_cpf(session: AsyncSession, cpf: str) -> Optional[PatientResponse]:
    from src.models.prontuario import formatar_cpf
    cpf_fmt = formatar_cpf(cpf)
    result = await session.execute(select(PatientModel).where(PatientModel.cpf == cpf_fmt))
    patient = result.scalar_one_or_none()
    return PatientResponse.model_validate(patient) if patient else None


async def create_patient(session: AsyncSession, data: PatientCreate) -> PatientResponse:
    patient = PatientModel(
        nome=data.nome,
        cpf=data.cpf,
        data_nascimento=data.data_nascimento,
        telefone=data.telefone,
        email=data.email,
        endereco=data.endereco,
        convenio=data.convenio,
        observacoes=data.observacoes,
    )
    session.add(patient)
    await session.commit()
    await session.refresh(patient)
    logger.info(f"Paciente criado: {patient.id} - {patient.nome}")
    return PatientResponse.model_validate(patient)


async def update_patient(
    session: AsyncSession, patient_id: int, data: PatientUpdate
) -> Optional[PatientResponse]:
    result = await session.execute(select(PatientModel).where(PatientModel.id == patient_id))
    patient = result.scalar_one_or_none()
    if not patient:
        return None
    update_data = data.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(patient, key, value)
    await session.commit()
    await session.refresh(patient)
    logger.info(f"Paciente atualizado: {patient.id}")
    return PatientResponse.model_validate(patient)


async def delete_patient(session: AsyncSession, patient_id: int) -> bool:
    result = await session.execute(select(PatientModel).where(PatientModel.id == patient_id))
    patient = result.scalar_one_or_none()
    if not patient:
        return False
    await session.delete(patient)
    await session.commit()
    logger.info(f"Paciente removido: {patient_id}")
    return True


# ── DentalRecord ────────────────────────────────────────────────

async def list_records(
    session: AsyncSession,
    patient_id: Optional[int] = None,
    status: Optional[str] = None,
    skip: int = 0,
    limit: int = 100,
) -> list[DentalRecordResponse]:
    query = select(DentalRecordModel)
    if patient_id is not None:
        query = query.where(DentalRecordModel.patient_id == patient_id)
    if status:
        query = query.where(DentalRecordModel.status == status)
    query = query.offset(skip).limit(limit).order_by(DentalRecordModel.data_consulta.desc())
    result = await session.execute(query)
    return [_record_to_response(r) for r in result.scalars().all()]


async def get_record(session: AsyncSession, record_id: int) -> Optional[DentalRecordResponse]:
    result = await session.execute(select(DentalRecordModel).where(DentalRecordModel.id == record_id))
    record = result.scalar_one_or_none()
    return _record_to_response(record) if record else None


async def create_record(session: AsyncSession, data: DentalRecordCreate) -> DentalRecordResponse:
    record = DentalRecordModel(
        patient_id=data.patient_id,
        data_consulta=data.data_consulta,
        dentist_id=data.dentist_id,
        procedimento=data.procedimento,
        descricao=data.descricao,
        dentes_envolvidos=_serialize_list(data.dentes_envolvidos),
        materiais_usados=_serialize_list(data.materiais_usados),
        valor=data.valor,
        status=data.status,
        anotacoes=data.anotacoes,
    )
    session.add(record)
    await session.commit()
    await session.refresh(record)
    logger.info(f"Registro criado: {record.id} (paciente {record.patient_id})")
    return _record_to_response(record)


async def update_record(
    session: AsyncSession, record_id: int, data: DentalRecordUpdate
) -> Optional[DentalRecordResponse]:
    result = await session.execute(select(DentalRecordModel).where(DentalRecordModel.id == record_id))
    record = result.scalar_one_or_none()
    if not record:
        return None
    update_data = data.model_dump(exclude_unset=True)
    if "dentes_envolvidos" in update_data:
        update_data["dentes_envolvidos"] = _serialize_list(update_data["dentes_envolvidos"])
    if "materiais_usados" in update_data:
        update_data["materiais_usados"] = _serialize_list(update_data["materiais_usados"])
    for key, value in update_data.items():
        setattr(record, key, value)
    await session.commit()
    await session.refresh(record)
    return _record_to_response(record)


async def delete_record(session: AsyncSession, record_id: int) -> bool:
    result = await session.execute(select(DentalRecordModel).where(DentalRecordModel.id == record_id))
    record = result.scalar_one_or_none()
    if not record:
        return False
    await session.delete(record)
    await session.commit()
    return True


def _record_to_response(r: DentalRecordModel) -> DentalRecordResponse:
    return DentalRecordResponse(
        id=r.id,
        patient_id=r.patient_id,
        data_consulta=r.data_consulta,
        dentist_id=r.dentist_id,
        procedimento=r.procedimento,
        descricao=r.descricao,
        dentes_envolvidos=_deserialize_list(r.dentes_envolvidos),
        materiais_usados=_deserialize_list(r.materiais_usados),
        valor=r.valor,
        status=r.status,
        anotacoes=r.anotacoes,
        created_at=r.created_at,
    )


# ── TreatmentPlan ───────────────────────────────────────────────

async def list_treatment_plans(
    session: AsyncSession,
    patient_id: Optional[int] = None,
    status: Optional[str] = None,
    skip: int = 0,
    limit: int = 100,
) -> list[TreatmentPlanResponse]:
    query = select(TreatmentPlanModel)
    if patient_id is not None:
        query = query.where(TreatmentPlanModel.patient_id == patient_id)
    if status:
        query = query.where(TreatmentPlanModel.status == status)
    query = query.offset(skip).limit(limit).order_by(TreatmentPlanModel.data_criacao.desc())
    result = await session.execute(query)
    return [_plan_to_response(p) for p in result.scalars().all()]


async def get_treatment_plan(session: AsyncSession, plan_id: int) -> Optional[TreatmentPlanResponse]:
    result = await session.execute(select(TreatmentPlanModel).where(TreatmentPlanModel.id == plan_id))
    plan = result.scalar_one_or_none()
    return _plan_to_response(plan) if plan else None


async def create_treatment_plan(session: AsyncSession, data: TreatmentPlanCreate) -> TreatmentPlanResponse:
    plan = TreatmentPlanModel(
        patient_id=data.patient_id,
        dentist_id=data.dentist_id,
        data_criacao=data.data_criacao,
        procedimentos_previstos=_serialize_list(data.procedimentos_previstos),
        valor_total=data.valor_total,
        status=data.status,
        etapas=json.dumps(data.etapas, ensure_ascii=False) if data.etapas else None,
    )
    session.add(plan)
    await session.commit()
    await session.refresh(plan)
    logger.info(f"Plano criado: {plan.id} (paciente {plan.patient_id})")
    return _plan_to_response(plan)


def _plan_to_response(p: TreatmentPlanModel) -> TreatmentPlanResponse:
    return TreatmentPlanResponse(
        id=p.id,
        patient_id=p.patient_id,
        dentist_id=p.dentist_id,
        data_criacao=p.data_criacao,
        procedimentos_previstos=_deserialize_list(p.procedimentos_previstos),
        valor_total=p.valor_total,
        status=p.status,
        etapas=json.loads(p.etapas) if p.etapas else None,
        created_at=p.created_at,
    )


# ── Prescription ────────────────────────────────────────────────

async def list_prescriptions(
    session: AsyncSession,
    patient_id: Optional[int] = None,
    skip: int = 0,
    limit: int = 100,
) -> list[PrescriptionResponse]:
    query = select(PrescriptionModel)
    if patient_id is not None:
        query = query.where(PrescriptionModel.patient_id == patient_id)
    query = query.offset(skip).limit(limit).order_by(PrescriptionModel.data.desc())
    result = await session.execute(query)
    return [_prescription_to_response(p) for p in result.scalars().all()]


async def get_prescription(session: AsyncSession, prescription_id: int) -> Optional[PrescriptionResponse]:
    result = await session.execute(select(PrescriptionModel).where(PrescriptionModel.id == prescription_id))
    p = result.scalar_one_or_none()
    return _prescription_to_response(p) if p else None


async def create_prescription(session: AsyncSession, data: PrescriptionCreate) -> PrescriptionResponse:
    prescription = PrescriptionModel(
        patient_id=data.patient_id,
        dentist_id=data.dentist_id,
        data=data.data,
        medicamentos=_serialize_list(data.medicamentos),
        posologia=data.posologia,
        observacoes=data.observacoes,
    )
    session.add(prescription)
    await session.commit()
    await session.refresh(prescription)
    logger.info(f"Prescrição criada: {prescription.id} (paciente {prescription.patient_id})")
    return _prescription_to_response(prescription)


def _prescription_to_response(p: PrescriptionModel) -> PrescriptionResponse:
    return PrescriptionResponse(
        id=p.id,
        patient_id=p.patient_id,
        dentist_id=p.dentist_id,
        data=p.data,
        medicamentos=_deserialize_list(p.medicamentos),
        posologia=p.posologia,
        observacoes=p.observacoes,
        created_at=p.created_at,
    )


# ── History ─────────────────────────────────────────────────────

async def get_patient_history(session: AsyncSession, patient_id: int) -> Optional[PatientHistory]:
    patient = await get_patient(session, patient_id)
    if not patient:
        return None
    records = await list_records(session, patient_id=patient_id)
    plans = await list_treatment_plans(session, patient_id=patient_id)
    prescriptions = await list_prescriptions(session, patient_id=patient_id)
    return PatientHistory(
        patient=patient,
        records=records,
        treatment_plans=plans,
        prescriptions=prescriptions,
    )


# ── Sync wrappers (para uso no agente síncrono) ─────────────────

def _run(coro):
    import asyncio
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor() as pool:
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        return future.result()


def find_patient_by_name(name: str) -> Optional[dict]:
    async def _find():
        async with async_session() as session:
            patients = await list_patients(session, nome=name)
            if patients:
                return patients[0].model_dump()
            return None
    return _run(_find())


def find_patient_by_cpf(cpf: str) -> Optional[dict]:
    async def _find():
        async with async_session() as session:
            patient = await get_patient_by_cpf(session, cpf)
            return patient.model_dump() if patient else None
    return _run(_find())


def create_patient_sync(nome: str, cpf: str, data_nascimento: str, **kwargs) -> Optional[dict]:
    from src.models.prontuario import PatientCreate
    async def _create():
        async with async_session() as session:
            data = PatientCreate(nome=nome, cpf=cpf, data_nascimento=data_nascimento, **kwargs)
            patient = await create_patient(session, data)
            return patient.model_dump()
    try:
        return _run(_create())
    except Exception as e:
        logger.error(f"Erro ao criar paciente sync: {e}")
        return None


def schedule_appointment_sync(
    patient_id: int, data_consulta: str, dentist_id: str, **kwargs
) -> Optional[dict]:
    from src.models.prontuario import DentalRecordCreate
    async def _schedule():
        async with async_session() as session:
            data = DentalRecordCreate(
                patient_id=patient_id,
                data_consulta=data_consulta,
                dentist_id=dentist_id,
                **kwargs,
            )
            record = await create_record(session, data)
            return record.model_dump()
    try:
        return _run(_schedule())
    except Exception as e:
        logger.error(f"Erro ao agendar sync: {e}")
        return None


def get_patient_history_sync(patient_id: int) -> Optional[dict]:
    async def _get():
        async with async_session() as session:
            history = await get_patient_history(session, patient_id)
            return history.model_dump() if history else None
    return _run(_get())


def create_prescription_sync(
    patient_id: int, dentist_id: str, data: str, **kwargs
) -> Optional[dict]:
    from src.models.prontuario import PrescriptionCreate
    async def _create():
        async with async_session() as session:
            data_obj = PrescriptionCreate(
                patient_id=patient_id,
                dentist_id=dentist_id,
                data=data,
                **kwargs,
            )
            prescription = await create_prescription(session, data_obj)
            return prescription.model_dump()
    try:
        return _run(_create())
    except Exception as e:
        logger.error(f"Erro ao criar prescrição sync: {e}")
        return None
