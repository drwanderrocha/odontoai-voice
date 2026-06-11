"""OdontoAi Voice - Pipecat Pipeline.

Pipeline: Fast Whisper (STT) → Hermes Agent (LLM via REST) → edge-tts (TTS)
Otimizado para CPU (sem GPU). Sem dependências pagas.
"""

import os
import sys

import httpx
from dotenv import load_dotenv
from loguru import logger

from pipecat.frames.frames import EndFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.whisper.stt import WhisperSTTService, Model
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.daily.transport import DailyParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.workers.runner import WorkerRunner

# Adicionar src/ ao path para imports locais
sys.path.insert(0, os.path.dirname(__file__))
from services.hermes_agent_llm import HermesAgentLLMService
from services.edge_tts_service import EdgeTTSService

load_dotenv()

AGENT_URL = os.getenv("AGENT_URL", "http://localhost:8090")


def _load_system_prompt() -> str:
    prompt_path = os.path.join(os.path.dirname(__file__), "prompts", "system.txt")
    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        return (
            "Voce e o OdontoAi, um assistente odontologico por voz. "
            "Seja breve, amigavel e sempre recomende consulta com dentista."
        )


def _get_model_enum(model_name: str) -> Model:
    mapping = {
        "tiny": Model.TINY,
        "base": Model.BASE,
        "small": Model.SMALL,
        "medium": Model.MEDIUM,
        "large": Model.LARGE,
        "large-v3": Model.LARGE,
        "large-v3-turbo": Model.LARGE_V3_TURBO,
        "distil-large-v2": Model.DISTIL_LARGE_V2,
        "distil-medium-en": Model.DISTIL_MEDIUM_EN,
    }
    model = mapping.get(model_name.lower())
    if not model:
        logger.warning(f"Modelo '{model_name}' nao reconhecido, usando 'small'.")
        return Model.SMALL
    return model


async def call_agent(message: str, session_id: str = None) -> str:
    """Chama o OdontoAi Agent via REST API."""
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                f"{AGENT_URL}/chat",
                json={"message": message, "session_id": session_id},
            )
            data = resp.json()
            return data.get("response", "Desculpe, nao consegui processar sua mensagem.")
    except httpx.ConnectError:
        logger.error(f"Agent nao disponivel em {AGENT_URL}")
        return "Desculpe, o sistema esta temporariamente indisponivel. Tente novamente em alguns instantes."
    except Exception as e:
        logger.error(f"Erro ao chamar agent: {e}")
        return "Desculpe, ocorreu um erro. Por favor, tente novamente."


# Pipecat transport params
transport_params = {
    "daily": lambda: DailyParams(audio_in_enabled=True, audio_out_enabled=True),
    "twilio": lambda: FastAPIWebsocketParams(audio_in_enabled=True, audio_out_enabled=True),
    "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    "web": lambda: FastAPIWebsocketParams(audio_in_enabled=True, audio_out_enabled=True),
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Iniciando OdontoAi Voice Bot...")

    # ── STT: Fast Whisper (local, CPU) ──────────────────────
    whisper_model = _get_model_enum(os.getenv("WHISPER_MODEL", "small"))
    stt = WhisperSTTService(
        model=whisper_model,
        device=os.getenv("WHISPER_DEVICE", "cpu"),
        compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
        language=os.getenv("WHISPER_LANGUAGE", "pt"),
    )
    logger.info(f"Whisper: model={whisper_model.value}, device=cpu, compute=int8")

    # ── LLM: Hermes Agent (via REST) ────────────────────────
    system_prompt = _load_system_prompt()
    llm = HermesAgentLLMService(
        agent_url=AGENT_URL,
        model=os.getenv("LLM_MODEL", "hermes"),
    )
    logger.info(f"LLM: Hermes Agent via {AGENT_URL}")

    # ── TTS: edge-tts (gratuito, local, PT-BR) ──────────────
    tts = EdgeTTSService(
        voice=os.getenv("TTS_VOICE", "pt-BR-FranciscaNeural"),
        language=os.getenv("TTS_LANGUAGE", "pt-BR"),
    )
    logger.info(f"TTS: edge-tts voice={os.getenv('TTS_VOICE', 'pt-BR-FranciscaNeural')}")

    # ── Pipeline ─────────────────────────────────────────────
    pipeline = Pipeline([stt, llm, tts, transport.output()])

    worker = PipelineWorker(
        pipeline,
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Cliente conectado")

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_worker(worker)
    await runner.run()


async def bot(runner_args: RunnerArguments):
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main
    main()
