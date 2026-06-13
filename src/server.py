"""OdontoAi Voice - Servidor FastAPI.

Serve o cliente HTML e expõe:
- /         → client de teste
- /ws       → WebSocket para streaming de voz (Pipecat)
- /agent/*  → proxy para o OdontoAi Agent
- /api/*    → Prontuário Odontológico (REST)
- /health   → health check
"""

import os
from contextlib import asynccontextmanager

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from src.database import init_db as init_prontuario_db
from src.api.prontuario_routes import router as prontuario_router

load_dotenv()

AGENT_URL = os.getenv("AGENT_URL", "http://localhost:8090")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("OdontoAi Voice Server iniciando...")
    logger.info(f"   Whisper: {os.getenv('WHISPER_MODEL', 'small')} (CPU)")
    logger.info(f"   LLM: Hermes Agent ({AGENT_URL})")
    logger.info(f"   TTS: edge-tts {os.getenv('TTS_VOICE', 'pt-BR-FranciscaNeural')}")
    await init_prontuario_db()
    logger.info("   Prontuário DB: inicializado")
    yield
    logger.info("OdontoAi Voice Server encerrado.")


app = FastAPI(
    title="OdontoAi Voice",
    description="Assistente odontologico por voz com Pipecat + Hermes Agent",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if os.path.exists("client"):
    app.mount("/static", StaticFiles(directory="client"), name="static")

app.include_router(prontuario_router)


@app.get("/health")
async def health_check():
    agent_ok = False
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{AGENT_URL}/health")
            agent_ok = resp.status_code == 200
    except Exception:
        pass

    return JSONResponse(
        status_code=200,
        content={
            "status": "ok",
            "service": "odontoai-voice",
            "agent_connected": agent_ok,
        },
    )


@app.get("/")
async def root():
    # Redirecionar para o cliente LiveKit
    livekit_path = os.path.join("client", "livekit.html")
    if os.path.exists(livekit_path):
        with open(livekit_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    index_path = os.path.join("client", "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return JSONResponse(content={
        "service": "OdontoAi Voice",
        "version": "2.0.0",
        "endpoints": {
            "health": "/health",
            "livekit_client": "/",
            "agent_chat": "/agent/chat",
            "prontuario": "/api/patients",
        },
    })


# ── Proxy para o Agent ─────────────────────────────────────────

@app.post("/agent/chat")
async def agent_chat_proxy(request: dict):
    """Chat direto com o Hermes Agent (sem Pipecat)."""
    from src.services.hermes_agent_llm import HermesAgentLLMService

    message = request.get("message", "")
    if not message:
        return JSONResponse(
            status_code=422,
            content={"error": "Campo 'message' é obrigatório"},
        )

    try:
        llm = HermesAgentLLMService()
        response = await llm._call_agent(message)
        return JSONResponse(content={"response": response})
    except Exception as e:
        logger.error(f"Erro no agent chat: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e)},
        )


@app.post("/agent/triagem")
async def agent_triagem_proxy(request: dict):
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(f"{AGENT_URL}/triagem", json=request)
            return JSONResponse(content=resp.json())
    except httpx.ConnectError:
        return JSONResponse(
            status_code=503,
            content={"error": "Agent nao disponivel"},
        )


# ── LiveKit Token Endpoint ────────────────────────────────────

@app.get("/api/livekit/token")
async def livekit_token(room: str = "odontoai", username: str = None):
    """Gera um token JWT para conectar ao LiveKit Server."""
    try:
        from livekit import api
    except ImportError:
        return JSONResponse(
            status_code=500,
            content={"error": "livekit SDK nao instalado"},
        )

    api_key = os.getenv("LIVEKIT_API_KEY", "dev_1611204dc11fd2e1d8064eef7ef18415")
    api_secret = os.getenv("LIVEKIT_API_SECRET", "326044b2d14e31a84db6388f61ee701586fc7e58f606ecc11b09c3269e601c34")

    if not username:
        import uuid
        username = f"user_{uuid.uuid4().hex[:8]}"

    token = (
        api.AccessToken(api_key, api_secret)
        .with_identity(username)
        .with_name(username)
        .with_grants(api.VideoGrants(
            room_join=True,
            room=room,
            can_publish=True,
            can_subscribe=True,
        ))
        .to_jwt()
    )

    return JSONResponse(content={
        "token": token,
        "url": os.getenv("LIVEKIT_URL", "ws://localhost:7880"),
        "room": room,
        "username": username,
    })


# ── WebSocket para Pipecat ─────────────────────────────────────

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    client_id = f"{websocket.client.host}:{websocket.client.port}"
    logger.info(f"WebSocket conectado: {client_id}")

    try:
        from pipecat.runner.utils import create_transport
        from pipecat.transports.websocket.fastapi import (
            FastAPIWebsocketTransport,
            FastAPIWebsocketParams,
        )
        from pipecat.runner.types import RunnerArguments
        from src.bot import run_bot

        transport = FastAPIWebsocketTransport(
            websocket=websocket,
            params=FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                audio_in_sample_rate=16000,
                audio_out_sample_rate=24000,
            ),
        )

        runner_args = RunnerArguments(
            pipeline_idle_timeout_secs=300,
            handle_sigint=False,
        )

        await run_bot(transport, runner_args)

    except WebSocketDisconnect:
        logger.info(f"WebSocket desconectado: {client_id}")
    except Exception as e:
        logger.error(f"Erro no WebSocket ({client_id}): {e}")
        try:
            await websocket.close()
        except Exception:
            pass
