"""OdontoAi Voice Agent — LiveKit Implementation.

Agente de voz odontologico usando LiveKit Agents SDK.
Suporta WebRTC nativo, turn detection, STT/LLM/TTS pipeline.

Stack:
  - STT: faster-whisper (local, CPU)
  - LLM: OpenRouter (owl-alpha)
  - TTS: edge-tts (pt-BR-FranciscaNeural)
  - Tools: SQLite prontuario (real)

Uso:
    python src/livekit_agent.py dev    # desenvolvimento com hot-reload
    python src/livekit_agent.py start  # producao
    python src/livekit_agent.py console # teste no terminal
"""

import asyncio
import io
import logging
import os
import subprocess
import sys
import wave
from typing import Optional

from dotenv import load_dotenv

load_dotenv()
load_dotenv(".env.livekit")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("odontoai-livekit")

# ── Verificar dependencias ────────────────────────────────
try:
    import numpy as np
    from livekit.agents import (
        Agent,
        AgentSession,
        JobContext,
        RunContext,
        cli,
        function_tool,
        stt,
        tts,
    )
    from livekit.agents.language import LanguageCode
    from livekit.plugins import silero
except ImportError as e:
    logger.error(f"Dependencia faltando: {e}")
    logger.error("Instale com: pip install 'livekit-agents[silero,openai]'")
    sys.exit(1)

# ── Configuracao ──────────────────────────────────────────
LIVEKIT_URL = os.getenv("LIVEKIT_URL", "ws://localhost:7880")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY", "devkey")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET", "devsecret")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "openrouter/owl-alpha")
LLM_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
TTS_VOICE = os.getenv("TTS_VOICE", "pt-BR-FranciscaNeural")

logger.info(f"LiveKit URL: {LIVEKIT_URL}")
logger.info(f"LLM: {LLM_MODEL} via {LLM_BASE_URL}")
logger.info(f"STT: faster-whisper ({WHISPER_MODEL})")
logger.info(f"TTS: edge-tts ({TTS_VOICE})")

# ── Importar servicos do prontuario ───────────────────────
try:
    from src.services.prontuario_service import (
        find_patient_by_name,
        find_patient_by_cpf,
        create_patient_sync,
        schedule_appointment_sync,
        get_patient_history_sync,
    )
    PRONTUARIO_AVAILABLE = True
    logger.info("Prontuario: SQLite integrado")
except ImportError as e:
    PRONTUARIO_AVAILABLE = False
    logger.warning(f"Prontuario nao disponivel: {e}")


# ── STT Plugin: faster-whisper ────────────────────────────
class FasterWhisperSTT(stt.STT):
    """STT plugin usando faster-whisper (local, sem API key).

    Herda de livekit.agents.stt.STT para integracao nativa.
    """

    def __init__(self, model_size: str = "small"):
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=False,
                interim_results=False,
                offline_recognize=True,
            ),
        )
        self._model_size = model_size
        self._model = None

    @property
    def model(self) -> str:
        return f"faster-whisper-{self._model_size}"

    @property
    def provider(self) -> str:
        return "faster-whisper"

    def _load_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            logger.info(f"Carregando Whisper model: {self._model_size}")
            self._model = WhisperModel(
                self._model_size,
                device="cpu",
                compute_type="int8",
            )
            logger.info("Whisper model carregado!")
        return self._model

    async def _recognize_impl(self, buffer, *, language=None, conn_options=None):
        from livekit.agents.stt import SpeechEvent, SpeechEventType

        model = self._load_model()

        # AudioBuffer do LiveKit: iterable de AudioFrame (16-bit PCM, mono)
        raw_chunks = []
        for frame in buffer.chunks:
            arr = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32) / 32768.0
            raw_chunks.append(arr)

        if not raw_chunks:
            return SpeechEvent(
                type=SpeechEventType.FINAL_TRANSCRIPT,
                request_id="",
                alternatives=[],
            )

        audio = np.concatenate(raw_chunks)

        segments, info = model.transcribe(
            audio,
            language=language or "pt",
            vad_filter=True,
        )

        text = " ".join(seg.text for seg in segments).strip()
        logger.info(f"STT ({info.language}, {info.language_probability:.0%}): {text}")

        return SpeechEvent(
            type=SpeechEventType.FINAL_TRANSCRIPT,
            request_id="",
            alternatives=[
                stt.SpeechData(
                    language=LanguageCode(info.language or "pt"),
                    text=text,
                    start_time=0.0,
                    end_time=float(info.duration or 0.0),
                    confidence=float(info.language_probability or 0.0),
                )
            ],
        )


# ── TTS Plugin: edge-tts ─────────────────────────────────
def _mp3_to_pcm_16k(mp3_data: bytes) -> bytes:
    """Converte MP3 para PCM 16-bit mono 24kHz usando ffmpeg."""
    proc = subprocess.run(
        [
            "ffmpeg", "-i", "pipe:0",
            "-f", "s16le",
            "-acodec", "pcm_s16le",
            "-ar", "24000",
            "-ac", "1",
            "pipe:1",
        ],
        input=mp3_data,
        capture_output=True,
    )
    return proc.stdout


async def _edge_tts_to_wav(text: str, voice: str) -> bytes:
    """Sintetiza texto com edge-tts e retorna WAV PCM."""
    import edge_tts

    mp3_chunks = []
    communicate = edge_tts.Communicate(text, voice)
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3_chunks.append(chunk["data"])

    mp3_data = b"".join(mp3_chunks)
    if not mp3_data:
        return b""

    pcm_data = _mp3_to_pcm_16k(mp3_data)

    # Criar WAV
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(pcm_data)

    return wav_buffer.getvalue()


class EdgeTTSPlugin(tts.TTS):
    """TTS plugin usando edge-tts (local, gratis, sem API key).

    Herda de livekit.agents.tts.TTS para integracao nativa.
    """

    def __init__(self, voice: str = "pt-BR-FranciscaNeural"):
        super().__init__(
            capabilities=tts.TTSCapabilities(
                streaming=False,
                aligned_transcript=False,
            ),
            sample_rate=24000,
            num_channels=1,
        )
        self._voice = voice

    @property
    def model(self) -> str:
        return f"edge-tts-{self._voice}"

    @property
    def provider(self) -> str:
        return "edge-tts"

    def synthesize(self, text: str, *, conn_options=None):
        from livekit import rtc
        from livekit.agents.tts import ChunkedStream

        wav_data = asyncio.run(_edge_tts_to_wav(text, self._voice))
        if not wav_data:
            raise RuntimeError("edge-tts retornou audio vazio")

        # Criar AudioFrame a partir do WAV
        # WAV header = 44 bytes, depois PCM 16-bit LE mono
        pcm_data = wav_data[44:]  # skip WAV header
        frame = rtc.AudioFrame(
            data=pcm_data,
            sample_rate=24000,
            num_channels=1,
            samples_per_channel=len(pcm_data) // 2,
        )

        # Criar ChunkedStream com um unico segmento
        stream = ChunkedStream(
            tts=self,
            input_text=text,
            conn_options=conn_options or tts.DEFAULT_API_CONNECT_OPTIONS,
        )

        # Push do frame como resultado
        import asyncio

        async def _push():
            await stream._event_ch.send(
                tts.SynthesizedAudio(
                    frame=frame,
                    request_id="",
                    is_final=True,
                )
            )
            stream._event_ch.close()

        try:
            loop = asyncio.get_running_loop()
            asyncio.create_task(_push())
        except RuntimeError:
            loop = asyncio.new_event_loop()
            loop.run_until_complete(_push())
            loop.close()

        return stream


# ── Tools do Prontuario (SQLite real) ────────────────────

@function_tool
async def agendar_consulta(
    context: RunContext,
    paciente_nome: str,
    data: str,
    procedimento: str,
):
    """Agenda uma consulta odontologica para um paciente."""
    logger.info(f"Agendando: {paciente_nome} em {data} — {procedimento}")

    if not PRONTUARIO_AVAILABLE:
        return f"Consulta agendada para {paciente_nome} em {data}: {procedimento} (modo demo)"

    patient = find_patient_by_name(paciente_nome)
    if not patient:
        return f"Paciente '{paciente_nome}' nao encontrado. Deseja cadastra-lo primeiro?"

    record = schedule_appointment_sync(
        patient_id=patient["id"],
        data_consulta=data,
        dentist_id="dentista-padrao",
        procedimento=procedimento,
        status="agendado",
    )
    if record:
        return f"Consulta agendada! {paciente_nome} — {procedimento} em {data} (registro #{record['id']})"
    return "Erro ao agendar. Tente novamente."


@function_tool
async def buscar_paciente(
    context: RunContext,
    nome: str,
):
    """Busca informacoes de um paciente pelo nome."""
    logger.info(f"Buscando paciente: {nome}")

    if not PRONTUARIO_AVAILABLE:
        return f"Paciente '{nome}' nao encontrado. Deseja cadastrar?"

    patient = find_patient_by_name(nome)
    if patient:
        info = f"Paciente: {patient['nome']}"
        if patient.get("cpf"):
            info += f" | CPF: {patient['cpf']}"
        if patient.get("convenio"):
            info += f" | Convenio: {patient['convenio']}"
        if patient.get("telefone"):
            info += f" | Tel: {patient['telefone']}"

        history = get_patient_history_sync(patient["id"])
        if history:
            records_count = len(history.get("records", []))
            plans_count = len(history.get("treatment_plans", []))
            info += f" | Registros: {records_count} | Planos: {plans_count}"

        return info
    return f"Paciente '{nome}' nao encontrado no sistema. Deseja cadastra-lo?"


@function_tool
async def criar_paciente(
    context: RunContext,
    nome: str,
    cpf: str,
    data_nascimento: str = "",
    telefone: str = "",
    convenio: str = "Particular",
):
    """Cadastra um novo paciente no sistema."""
    logger.info(f"Criando paciente: {nome}, CPF: {cpf}")

    if not PRONTUARIO_AVAILABLE:
        return f"Paciente {nome} cadastrado! Convenio: {convenio} (modo demo)"

    result = create_patient_sync(
        nome=nome,
        cpf=cpf,
        data_nascimento=data_nascimento,
        telefone=telefone,
        convenio=convenio,
    )
    if result:
        return f"Paciente {nome} cadastrado com sucesso! ID: {result['id']}, Convenio: {convenio}"
    return "Erro ao cadastrar paciente. Verifique os dados e tente novamente."


@function_tool
async def anotar_procedimento(
    context: RunContext,
    procedimento: str,
    dente: str = "",
    observacoes: str = "",
):
    """Registra um procedimento odontologico na ficha do paciente atual."""
    logger.info(f"Anotando: {procedimento}, dente: {dente}")

    if not PRONTUARIO_AVAILABLE:
        return f"Registrado: {procedimento} (dente: {dente or 'N/A'}) — {observacoes} (modo demo)"

    return (
        f"Procedimento '{procedimento}' anotado (dente: {dente or 'N/A'}). "
        f"Observacoes: {observacoes}. "
        f"Para salvar no prontuario, informe o nome ou CPF do paciente."
    )


# ── System Prompt ─────────────────────────────────────────

INSTRUCTIONS = (
    "Voce e o OdontoAi, um assistente odontologico por voz. "
    "Seja breve, amigavel e prestativo. "
    "Responda sempre em portugues brasileiro.\n\n"
    "Suas responsabilidades:\n"
    "1. Orientar pacientes sobre cuidados bucais\n"
    "2. Agendar consultas usando a ferramenta agendar_consulta\n"
    "3. Cadastrar pacientes usando criar_paciente\n"
    "4. Anotar procedimentos usando anotar_procedimento\n"
    "5. Buscar pacientes usando buscar_paciente\n\n"
    "IMPORTANTE: Voce e um assistente virtual, nao um dentista real. "
    "Sempre recomende consulta presencial para diagnosticos definitivos. "
    "Em caso de dor intensa ou emergencia, oriente procurar um dentista imediatamente.\n\n"
    "Seja breve em respostas de voz, use frases curtas e diretas. "
    "Evite textos longos em respostas faladas.\n\n"
    "Quando usar ferramentas, confirme o resultado ao paciente de forma natural."
)


# ── Entrypoint ────────────────────────────────────────────

async def entrypoint(ctx: JobContext):
    """Entrypoint chamado pelo LiveKit Agent Server."""

    await ctx.connect()
    logger.info(f"Nova conexao — room: {ctx.room.name if ctx.room else 'N/A'}")

    agent = Agent(
        instructions=INSTRUCTIONS,
        tools=[
            agendar_consulta,
            buscar_paciente,
            criar_paciente,
            anotar_procedimento,
        ],
    )

    # STT: faster-whisper (local, sem API key)
    stt_engine = FasterWhisperSTT(model_size=WHISPER_MODEL)

    # TTS: edge-tts (local, sem API key)
    tts_engine = EdgeTTSPlugin(voice=TTS_VOICE)

    # LLM: OpenRouter (funciona com owl-alpha)
    from livekit.plugins import openai
    llm = openai.LLM(
        model=LLM_MODEL,
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
    )

    session = AgentSession(
        vad=silero.VAD.load(),
        llm=llm,
        stt=stt_engine,
        tts=tts_engine,
    )

    await session.start(agent=agent, room=ctx.room)
    logger.info("Agente iniciado e conectado a sala!")


if __name__ == "__main__":
    import sys

    # Garantir que o diretorio raiz do projeto esta no path
    # (necessario para imports como src.services.prontuario_service)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # LiveKit Agents SDK v1.6.0+ usa WorkerOptions em vez de AgentApp
    try:
        from livekit.agents import WorkerOptions

        opts = WorkerOptions(
            entrypoint_fnc=entrypoint,
        )

        cli.run_app(opts)
    except (ImportError, TypeError):
        # Versões antigas: usar cli.AgentApp
        try:
            cli.run_app(
                cli.AgentApp(
                    entrypoint_f=entrypoint,
                ),
            )
        except Exception as e:
            logger.error(f"Falha ao iniciar agente: {e}")
            sys.exit(1)
