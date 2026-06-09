# 🦷 OdontoAi Voice

Assistente odontológico por voz com IA. Converse por voz com um agente inteligente especializado em odontologia.

## Arquitetura

```
🎤 Paciente fala
    ↓
🔊 Pipecat (Fast Whisper STT) → texto
    ↓
🧠 OdontoAi Agent (REST API)
    ├── RAG (base de conhecimento odontológico)
    ├── Tools (triagem, agendamento, FAQ, higiene)
    └── LLM (OpenAI - raciocínio)
    ↓
🔊 Pipecat (Kokoro TTS) → áudio
    ↓
🎤 Paciente ouve a resposta
```

## Stack

| Camada | Tecnologia | Custo |
|---|---|---|
| **STT** (fala→texto) | Fast Whisper (local, CPU) | Gratuito |
| **TTS** (texto→fala) | Kokoro ONNX (local, CPU) | Gratuito |
| **Pipeline de voz** | Pipecat | Gratuito |
| **LLM** | OpenAI GPT-4o-mini | ~$0.001/msg |
| **RAG** | Busca por palavras-chave | Gratuito |
| **Tools** | Python (triagem, orientações) | Gratuito |

## Serviços

| Serviço | Porta | Descrição |
|---|---|---|
| **Voice Server** | 8080 | WebSocket + client HTML |
| **Agent API** | 8090 | RAG + Tools + chat |

## Quick Start

### 1. Configurar

```bash
cp .env.example .env
# Editar .env com sua OPENAI_API_KEY
```

### 2. Rodar com Docker (recomendado)

```bash
docker compose up --build
```

### 3. Acessar

- **Client de voz**: http://localhost:8080
- **Agent API docs**: http://localhost:8090/docs
- **Health check**: http://localhost:8080/health

### 4. Testar

Clique no microfone e fale algo como:
- "Estou com dor de dente há 3 dias"
- "Como escovar os dentes corretamente?"
- "Quais os cuidados após extração?"

## Desenvolvimento local (sem Docker)

```bash
# Instalar dependências
pip install -r requirements.txt

# Terminal 1: Iniciar o Agent
cd src/agent && python -c "from agent import app; import uvicorn; uvicorn.run(app, host='0.0.0.0', port=8090)"

# Terminal 2: Iniciar o Voice Server
cd src && python server.py
```

## API do Agent

### POST /chat
```json
{
  "message": "Estou com dor de dente",
  "session_id": "abc123"
}
```

Resposta:
```json
{
  "response": "Baseado nos seus sintomas, o nivel de urgencia e alto...",
  "tool_used": "triagem",
  "confidence": 0.9,
  "should_escalate": true
}
```

### POST /triagem
```json
{
  "sintomas": "Dor intensa, inchaço",
  "duracao": "2 dias",
  "intensidade": "forte"
}
```

## Base de Conhecimento (RAG)

Os arquivos em `data/rag/knowledge/` formam a base de conhecimento:

- `odontologia_geral.md` — procedimentos, cuidados, emergências, higiene

Para adicionar mais conhecimento, crie arquivos `.md` nesse diretório.

## Tools Disponíveis

| Tool | Desção | Exemplo |
|---|---|---|
| `triagem` | Classifica urgência de sintomas | "dor de dente há 3 dias" |
| `orientacoes_pos_procedimento` | Cuidados pós-procedimento | "cuidados após extração" |
| `higiene_bucal` | Orientações de higiene | "como usar fio dental" |

## Configuração

Variáveis de ambiente (`.env`):

```env
# OpenAI
OPENAI_API_KEY=***

# Whisper STT
WHISPER_MODEL=small        # tiny, base, small, medium, large-v3-turbo
WHISPER_DEVICE=cpu         # cpu (sem GPU)
WHISPER_COMPUTE_TYPE=int8  # int8 para CPU (mais rápido)
WHISPER_LANGUAGE=pt

# Kokoro TTS
KOKORO_VOICE=af_bella      # voz em português
KOKORO_LANGUAGE=pt

# Server
HOST=0.0.0.0
PORT=8080
AGENT_PORT=8090
```

## Modelos Whisper para CPU

| Modelo | RAM | Velocidade | Qualidade |
|---|---|---|---|
| tiny | ~500MB | ⚡⚡⚡ | ⭐⭐ |
| base | ~700MB | ⚡⚡ | ⭐⭐⭐ |
| small | ~1GB | ⚡ | ⭐⭐⭐⭐ |
| medium | ~2GB | 🐌 | ⭐⭐⭐⭐⭐ |

Recomendado para VPS sem GPU: **small** com **int8**

## Próximos Passos

- [ ] Integrar Pipecat ↔ Agent via function calling
- [ ] Adicionar embeddings reais (OpenAI Embeddings + Chroma)
- [ ] Adicionar mais tools (agendamento, FAQ dinâmico)
- [ ] Suporte a telefone (Twilio)
- [ ] Multi-idioma (EN, ES)
- [ ] Dashboard de monitoramento

## Licença

MIT
