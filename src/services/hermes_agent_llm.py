"""LLM Service wrapper que chama o Hermes Agent via REST.

Compatível com a interface LLMService do Pipecat 0.0.75.
"""

import os
from typing import AsyncGenerator

import httpx
from loguru import logger
from pipecat.frames.frames import Frame, StartFrame, EndFrame, CancelFrame, LLMFullResponseStartFrame, LLMFullResponseEndFrame, LLMTextFrame, FunctionCallFromLLM
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.services.llm_service import LLMService


class HermesAgentLLMService(LLMService):
    """LLM que chama o Hermes Agent via REST nos endpoints /chat ou /ws."""

    def __init__(self, agent_url: str = None, **kwargs):
        super().__init__(**kwargs)
        self._agent_url = agent_url or os.getenv("AGENT_URL", "http://localhost:8090")
        logger.info(f"HermesAgentLLM: url={self._agent_url}")

    def can_generate_metrics(self) -> bool:
        return False

    async def start(self, frame: StartFrame):
        pass

    async def stop(self, frame: EndFrame):
        pass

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
        elif isinstance(frame, LLMFullResponseStartFrame):
            # Processar mensagens acumuladas
            context = frame.context if hasattr(frame, "context") else None
            if context:
                await self._process_context(context)

    async def _process_context(self, context: OpenAILLMContext):
        """Envia mensagens do contexto pro Hermes Agent."""
        messages = context.get_messages()
        if not messages:
            return

        # Pegar última mensagem do usuário
        user_msg = None
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_msg = msg.get("content", "")
                if isinstance(user_msg, list):
                    # Extrair texto de mensagens com múltiplas partes
                    texts = [p.get("text", "") for p in user_msg if isinstance(p, dict) and p.get("type") == "text"]
                    user_msg = " ".join(texts)
                break

        if not user_msg:
            logger.warning("HermesAgentLLM: sem mensagem de usuário")
            return

        logger.debug(f"HermesAgentLLM: {user_msg[:100]}")

        try:
            response = await self._call_agent(user_msg)
            if response:
                await self.push_frame(LLMFullResponseStartFrame())
                await self.push_frame(LLMTextFrame(response))
                await self.push_frame(LLMFullResponseEndFrame())
        except Exception as e:
            logger.error(f"HermesAgentLLM erro: {e}")

    async def _call_agent(self, message: str) -> str:
        """Chama o Agent via REST."""
        try:
            async with httpx.AsyncClient(timeout=60) as client:
                resp = await client.post(
                    f"{self._agent_url}/chat",
                    json={"message": message},
                    headers={"Content-Type": "application/json"},
                )
                data = resp.json()
                return data.get("response", data.get("reply", ""))
        except httpx.ConnectError:
            logger.error(f"Agent indisponível em {self._agent_url}")
            return "Sistema indisponível. Tente novamente em instantes."
        except Exception as e:
            logger.error(f"Erro Agent: {e}")
            return "Erro ao processar. Tente novamente."
