"""LLM Service wrapper que chama o Hermes Agent via CLI com integração ao prontuário.

Compatível com a interface LLMService do Pipecat 0.0.75.
Usa o comando 'hermes chat -q' para obter respostas do agente.
Mantém contexto do paciente e preenche prontuário automaticamente.
"""

import asyncio
import json
import os
import re
import subprocess
from typing import AsyncGenerator, Optional

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    StartFrame,
    EndFrame,
    CancelFrame,
    LLMFullResponseStartFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    LLMMessagesFrame,
)
from pipecat.services.llm_service import LLMService

# Importar prontuário (sync wrappers)
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from services import prontuario_service as pront


class HermesAgentLLMService(LLMService):
    """LLM que chama o Hermes Agent via CLI com preenchimento de prontuário."""

    def __init__(self, agent_url: str = None, **kwargs):
        super().__init__(**kwargs)
        self._agent_url = agent_url or os.getenv("AGENT_URL", "")
        self._model = os.getenv("LLM_MODEL", "openrouter/owl-alpha")

        # Contexto do paciente atual (preenchido durante a conversa)
        self._current_patient: Optional[dict] = None
        self._session_id: Optional[str] = None
        self._dentist_id: str = os.getenv("DENTIST_ID", "Dr. Wander")

        # Histórico de mensagens para contexto
        self._conversation_history: list[dict] = []

        # Session ID fixo para manter contexto entre chamadas
        self._hermes_session_id: Optional[str] = None

        logger.info(f"HermesAgentLLM: model={self._model}, dentist={self._dentist_id}")

    def can_generate_metrics(self) -> bool:
        return False

    async def start(self, frame: StartFrame):
        self._current_patient = None
        self._conversation_history = []
        logger.info("HermesAgentLLM: sessão iniciada")

    async def stop(self, frame: EndFrame):
        logger.info("HermesAgentLLM: sessão encerrada")

    async def cancel(self, frame: CancelFrame):
        pass

    async def process_frame(self, frame: Frame, direction):
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            await self.start(frame)
        elif isinstance(frame, EndFrame):
            await self.stop(frame)
        elif isinstance(frame, CancelFrame):
            await self.cancel(frame)
        elif isinstance(frame, LLMMessagesFrame):
            await self._handle_messages(frame)

    async def _handle_messages(self, frame: LLMMessagesFrame):
        """Envia mensagens acumuladas pro Hermes Agent com contexto do prontuário."""
        messages = frame.messages if hasattr(frame, "messages") else []
        if not messages:
            return

        # Pegar última mensagem do usuário
        user_msg = None
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, list):
                    texts = [
                        p.get("text", "")
                        for p in content
                        if isinstance(p, dict) and p.get("type") == "text"
                    ]
                    user_msg = " ".join(texts)
                elif isinstance(content, str):
                    user_msg = content
                break

        if not user_msg:
            logger.warning("HermesAgentLLM: sem mensagem de usuário")
            return

        logger.info(f"HermesAgentLLM: processando: {user_msg[:80]}...")

        # 1. Identificar paciente se mencionado
        await self._try_identify_patient(user_msg)

        # 2. Montar prompt com contexto do prontuário
        prompt = self._build_prompt(user_msg)

        # 3. Chamar o agente
        try:
            response = await self._call_agent(prompt)
            if response:
                # 4. Extrair dados clínicos da resposta e salvar no prontuário
                await self._extract_and_save_clinical_data(user_msg, response)

                # 5. Atualizar histórico
                self._conversation_history.append({
                    "role": "user",
                    "content": user_msg,
                })
                self._conversation_history.append({
                    "role": "assistant",
                    "content": response,
                })

                # 6. Enviar resposta
                await self.push_frame(LLMFullResponseStartFrame())
                await self.push_frame(LLMTextFrame(response))
                await self.push_frame(LLMFullResponseEndFrame())
        except Exception as e:
            logger.error(f"HermesAgentLLM erro: {e}")

    def _build_prompt(self, user_msg: str) -> str:
        """Monta o prompt com contexto do prontuário."""
        parts = []

        # System prompt base
        parts.append(
            "Você é o OdontoAi, assistente odontológico por voz. "
            "Responda em português brasileiro, de forma breve e amigável. "
            "Sempre recomende consulta com dentista para diagnósticos."
        )

        # Contexto do paciente atual
        if self._current_patient:
            p = self._current_patient
            parts.append(
                f"\n--- PACIENTE ATUAL ---\n"
                f"Nome: {p.get('nome', 'N/A')}\n"
                f"CPF: {p.get('cpf', 'N/A')}\n"
                f"Convênio: {p.get('convenio', 'N/A')}\n"
                f"ID: {p.get('id', 'N/A')}\n"
            )

            # Histórico recente
            history = pront.get_patient_history_sync(p["id"])
            if history and history.get("records"):
                parts.append("Últimos procedimentos:")
                for rec in history["records"][:5]:
                    parts.append(
                        f"  - {rec.get('data_consulta', '?')}: "
                        f"{rec.get('procedimento', '?')} "
                        f"({rec.get('status', '?')})"
                    )
                parts.append("--- FIM PACIENTE ---\n")

        # Instruções de preenchimento de prontuário
        parts.append(
            "\n--- INSTRUÇÕES ---\n"
            "Quando o paciente mencionar procedimentos, tratamentos, medicamentos "
            "ou dados clínicos, você DEVE usar as ferramentas disponíveis para:\n"
            "1. Criar/atualizar registros odontológicos (records)\n"
            "2. Criar planos de tratamento quando indicado\n"
            "3. Criar prescreções quando indicado\n"
            "4. Buscar histórico do paciente quando relevante\n"
            "Use as ferramentas de prontuário disponíveis.\n"
        )

        # Mensagem do usuário
        parts.append(f"\nMensagem do paciente: {user_msg}")

        return "\n".join(parts)

    async def _try_identify_patient(self, user_msg: str):
        """Tenta identificar o paciente pela mensagem."""
        import re

        # Procurar CPF na mensagem (11 dígitos)
        cpf_match = re.search(r'\b(\d{11})\b', user_msg)
        if cpf_match:
            cpf = cpf_match.group(1)
            patient = pront.find_patient_by_cpf(cpf)
            if patient:
                self._current_patient = patient
                logger.info(f"Paciente identificado por CPF: {patient['nome']}")
                return

        # Procurar nome (se mencionar "meu nome é" ou "sou o/a")
        name_match = re.search(
            r'(?:meu nome é|sou o|sou a|nome é|eu sou)\s+([A-ZÀ-Ú][a-zà-ú]+(?:\s+[A-ZÀ-Ú][a-zà-ú]+){1,4})',
            user_msg,
            re.IGNORECASE,
        )
        if name_match:
            name = name_match.group(1).strip()
            patient = pront.find_patient_by_name(name)
            if patient:
                self._current_patient = patient
                logger.info(f"Paciente identificado por nome: {patient['nome']}")
                return

    async def _extract_and_save_clinical_data(self, user_msg: str, response: str):
        """Extrai dados clínicos da conversa e salva no prontuário."""
        if not self._current_patient:
            return

        patient_id = self._current_patient.get("id")
        if not patient_id:
            return

        # Detectar menção a procedimentos
        procedimentos_keywords = [
            "limpeza", "restauração", "extração", "canal", "coroa",
            "facetas", "clareamento", "alinhador", "aparelho",
            "implante", "prótese", "ponte", "selante", "flúor",
        ]

        msg_lower = (user_msg + " " + response).lower()
        procedimentos_encontrados = [
            p for p in procedimentos_keywords if p in msg_lower
        ]

        if procedimentos_encontrados:
            logger.info(f"Procedimentos detectados: {procedimentos_encontrados}")

            # Criar registro odontológico
            try:
                record = pront.schedule_appointment_sync(
                    patient_id=patient_id,
                    data_consulta="2026-06-11",
                    dentist_id=self._dentist_id,
                    procedimento=", ".join(procedimentos_encontrados),
                    descricao=f"Procedimentos mencionados: {', '.join(procedimentos_encontrados)}",
                    status="em_andamento",
                )
                if record:
                    logger.info(f"Registro criado: {record.get('id')}")
            except Exception as e:
                logger.error(f"Erro ao criar registro: {e}")

        # Detectar menção a medicamentos
        medicamentos_keywords = [
            "amoxicilina", "ibuprofeno", "paracetamol", "dipirona",
            "clindamicina", "azitromicina", "nimesulida", "diclofenaco",
            "omeprazol", "ranitidina", "loratadina", "dexclorfeniramina",
        ]

        medicamentos_encontrados = [
            m for m in medicamentos_keywords if m in msg_lower
        ]

        if medicamentos_encontrados:
            logger.info(f"Medicamentos detectados: {medicamentos_encontrados}")

            try:
                prescription = pront.create_prescription_sync(
                    patient_id=patient_id,
                    dentist_id=self._dentist_id,
                    data="2026-06-11",
                    medicamentos=medicamentos_encontrados,
                    posologia="Conforme orientação do dentista",
                )
                if prescription:
                    logger.info(f"Prescrição criada: {prescription.get('id')}")
            except Exception as e:
                logger.error(f"Erro ao criar prescrição: {e}")

    async def _call_agent(self, message: str) -> str:
        """Chama o Hermes Agent via CLI com retry e readline em tempo real."""
        max_retries = 2
        for attempt in range(1, max_retries + 1):
            try:
                env = os.environ.copy()
                env.setdefault("OPENROUTER_API_KEY", "")

                # Montar comando
                cmd = ["hermes", "chat", "-q", message, "-m", self._model]

                # Se já temos uma sessão, usar --resume para manter contexto
                if self._hermes_session_id:
                    cmd_resume = ["hermes", "--resume", self._hermes_session_id, "chat", "-q", message, "-m", self._model]
                    # Testar se --resume funciona
                    cmd = cmd_resume
                    logger.info(f"HermesAgentLLM: usando --resume {self._hermes_session_id}")

                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    env=env,
                )

                if proc.stdout is None:
                    logger.error("HermesAgentLLM: stdout é None")
                    if attempt < max_retries:
                        await asyncio.sleep(2)
                        continue
                    return "Erro ao processar."

                # Ler output em tempo real (evita travar no buffer)
                output_lines = []
                while True:
                    try:
                        line = await asyncio.wait_for(
                            proc.stdout.readline(), timeout=180
                        )
                    except asyncio.TimeoutError:
                        break
                    if not line:
                        break
                    decoded = line.decode("utf-8", errors="replace")
                    output_lines.append(decoded)
                    logger.debug(f"hermes stdout: {decoded.strip()[:100]}")

                await proc.wait()

                output = "".join(output_lines)
                response = self._extract_response(output)

                # Extrair session ID do output para próxima chamada
                self._extract_session_id(output)

                if response:
                    return response

                logger.warning(
                    f"HermesAgentLLM: resposta vazia (tentativa {attempt})"
                )
                if attempt < max_retries:
                    await asyncio.sleep(2)

            except asyncio.TimeoutError:
                logger.error(
                    f"HermesAgentLLM: timeout (tentativa {attempt})"
                )
                try:
                    proc.kill()
                except Exception:
                    pass
                if attempt < max_retries:
                    await asyncio.sleep(3)
            except FileNotFoundError:
                logger.error("HermesAgentLLM: comando 'hermes' não encontrado")
                return "Sistema indisponível."
            except Exception as e:
                logger.error(f"HermesAgentLLM erro (tentativa {attempt}): {e}")
                if attempt < max_retries:
                    await asyncio.sleep(2)

        return "O sistema demorou para responder. Tente novamente."

    def _extract_session_id(self, output: str):
        """Extrai o session ID do output do hermes para usar --resume."""
        import re
        match = re.search(r"Resume this session with:\s*\n\s*hermes --resume (\S+)", output)
        if match:
            self._hermes_session_id = match.group(1)
            logger.info(f"HermesAgentLLM: session ID = {self._hermes_session_id}")

    def _extract_response(self, output: str) -> str:
        """Extrai a resposta limpa do output do hermes CLI."""
        if not output:
            return ""

        lines = output.strip().split("\n")
        response_lines = []
        in_response = False

        for line in lines:
            if "─" in line and "Hermes" in line:
                in_response = True
                continue
            if in_response and line.strip():
                clean = re.sub(r'\x1b\[[0-9;]*m', '', line).strip()
                if clean and not clean.startswith("Query:"):
                    response_lines.append(clean)

        if response_lines:
            return "\n".join(response_lines).strip()

        if "Query:" in output:
            after = output.split("Query:")[-1].strip()
            return re.sub(r'\x1b\[[0-9;]*m', '', after).strip()

        return output.strip()
