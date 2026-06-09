"""OdontoAi Voice - Servidor FastAPI.

Serve o client HTML e expõe:
- /         → client de teste
- /ws       → WebSocket para streaming de voz (Pipecat)
- /agent/*  → proxy para o OdontoAi Agent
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

load_dotenv()

AGENT_URL = os.getenv("AGENT_URL", "http://localhost:8090")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("OdontoAi Voice Server iniciando...")
    logger.info(f"   Whisper: {os.getenv('WHISPER_MODEL', 'small')} (CPU)")
    logger.info(f"   Kokoro: {os.getenv('KOKORO_VOICE', 'af_bella')}")
    logger.info(f"   Agent: {AGENT_URL}")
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


@app.get("/health")
async def health_check():
    # Verificar agent tambem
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
    index_path = os.path.join("client", "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return JSONResponse(content={
        "service": "OdontoAi Voice",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "websocket": "/ws",
            "client": "/static/index.html",
            "agent_chat": "/agent/chat",
        },
    })


# ── Proxy para o Agent ─────────────────────────────────────────

@app.post("/agent/chat")
async def agent_chat_proxy(request: dict):
    """Proxy para o OdontoAi Agent."""
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(f"{AGENT_URL}/chat", json=request)
            return JSONResponse(content=resp.json())
    except httpx.ConnectError:
        return JSONResponse(
            status_code=503,
            content={"error": "Agent nao disponivel"},
        )
    except Exception as e:
        logger.error(f"Erro no proxy do agent: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e)},
        )


@app.post("/agent/triagem")
async def agent_triagem_proxy(request: dict):
    """Proxy para triagem odontologica."""
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(f"{AGENT_URL}/triagem", json=request)
            return JSONResponse(content=resp.json())
    except httpx.ConnectError:
        return JSONResponse(
            status_code=503,
            content={"error": "Agent nao disponivel"},
        )


# ── WebSocket para Pipecat ─────────────────────────────────────

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket para streaming de voz em tempo real via Pipecat."""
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


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8080"))

    uvicorn.run(
        "server:app",
        host=host,
        port=port,
        reload=True,
        log_level="info",
    )
