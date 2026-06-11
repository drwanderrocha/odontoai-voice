"""TTS Service wrapper usando edge-tts (gratuito, local, PT-BR).

Implementa a interface TTSService do Pipecat para funcionar no pipeline.
"""

import asyncio
import io
import os
import tempfile
from typing import AsyncGenerator

import edge_tts
from loguru import logger
from pipecat.frames.frames import (
    Frame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.services.tts_service import TTSService


class EdgeTTSService(TTSService):
    """TTS usando edge-tts (Microsoft Edge Text-to-Speech).

    Vantagens:
    - Gratuito (sem API key)
    - Local (sem latência de rede)
    - Vozes PT-BR nativas (FranciscaNeural, AntonioNeural, etc.)
    - Leve em CPU
    """

    def __init__(
        self,
        voice: str = "pt-BR-FranciscaNeural",
        language: str = "pt-BR",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._voice = voice
        self._language = language
        logger.info(f"EdgeTTS: voice={voice}, language={language}")

    def can_generate_metrics(self) -> bool:
        return True

    async def start_tts(self, text: str) -> None:
        """Não precisa de setup prévio — edge-tts é stateless."""
        pass

    async def run_tts(self, text: str) -> AsyncGenerator[Frame, None]:
        """Gera áudio a partir do texto usando edge-tts."""
        if not text.strip():
            yield TTSStoppedFrame()
            return

        yield TTSStartedFrame()

        try:
            # Gerar áudio com edge-tts
            communicate = edge_tts.Communicate(text.strip(), self._voice)

            # Coletar chunks de áudio
            audio_chunks = []
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_chunks.append(chunk["data"])

            if audio_chunks:
                # Combinar todos os chunks em bytes
                audio_data = b"".join(audio_chunks)

                # Converter para PCM 16-bit mono 24kHz (esperado pelo Pipecat)
                # edge-tts gera MP3, precisamos converter
                try:
                    import av

                    # Decodificar MP3 para PCM
                    container = av.open(io.BytesIO(audio_data))
                    resampler = av.AudioResampler(
                        format="s16", layout="mono", rate=24000
                    )

                    all_samples = []
                    for frame in container.decode(audio=0):
                        resampled = resampler.resample(frame)
                        for r in resampled:
                            arr = r.to_ndarray()
                            all_samples.append(arr.tobytes())

                    pcm_data = b"".join(all_samples)

                except ImportError:
                    # Se av não estiver disponível, enviar MP3 direto
                    # (Pipecat pode lidar com MP3 em alguns transportes)
                    logger.warning(
                        "av não disponível, enviando MP3 direto (pode não funcionar)"
                    )
                    pcm_data = audio_data

                # Enviar em chunks menores para streaming
                chunk_size = 32000  # ~1.3s de áudio a 24kHz mono 16-bit
                for i in range(0, len(pcm_data), chunk_size):
                    chunk = pcm_data[i : i + chunk_size]
                    yield TTSAudioRawFrame(
                        audio=chunk, sample_rate=24000, num_channels=1
                    )

        except Exception as e:
            logger.error(f"Erro no EdgeTTS: {e}")

        yield TTSStoppedFrame()
