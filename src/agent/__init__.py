"""OdontoAi Agent - O cérebro do assistente odontológico.

Este módulo implementa o agente inteligente que:
1. Usa RAG para buscar na base de conhecimento odontológico
2. Usa tools para ações (triagem, agendamento, FAQ)
3. Expõe uma REST API que o Pipecat chama via function calling

Arquitetura:
    Pipecat (voz) → HTTP → OdontoAi Agent (RAG + Tools) → resposta
"""

import os
import json
import re
from typing import Optional
from datetime import datetime
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from loguru import logger

from src.database import init_db, close_db
from src.services import prontuario_service as prontuario

load_dotenv()

# ── Models ──────────────────────────────────────────────────────

class AgentRequest(BaseModel):
    """Requisição do Pipecat para o agente."""
    message: str = Field(..., description="Mensagem do paciente (texto transcrito)")
    session_id: Optional[str] = Field(None, description="ID da sessão para contexto")
    context: Optional[dict] = Field(None, description="Contexto adicional")


class AgentResponse(BaseModel):
    """Resposta do agente para o Pipecat."""
    response: str = Field(..., description="Resposta em texto (será convertida em voz)")
    tool_used: Optional[str] = Field(None, description="Tool que foi usada, se houver")
    confidence: float = Field(1.0, description="Confiança da resposta (0-1)")
    should_escalate: bool = Field(False, description="Se deve encaminhar para humano")


class TriagemRequest(BaseModel):
    """Requisição de triagem."""
    sintomas: str
    duracao: Optional[str] = None
    intensidade: Optional[str] = None  # leve, moderada, forte


class TriagemResponse(BaseModel):
    """Resultado da triagem."""
    nivel_urgencia: str  # baixo, medio, alto, emergencia
    recomendacao: str
    orientacoes: list[str]
    deve_procurar_dentista: bool


# ── RAG Engine (simples, baseado em embeddings) ────────────────

class RAGEngine:
    """Motor de Retrieval-Augmented Generation.
    
    Usa busca por similaridade simples na base de conhecimento.
    Para produção, substituir por vetor DB (Chroma, Pinecone, etc.)
    """

    def __init__(self, knowledge_dir: str = "data/rag/knowledge"):
        self.knowledge_dir = knowledge_dir
        self.documents: list[dict] = []
        self._load_knowledge()

    def _load_knowledge(self):
        """Carrega documentos de conhecimento do diretório."""
        if not os.path.exists(self.knowledge_dir):
            logger.warning(f"Diretório de conhecimento não encontrado: {self.knowledge_dir}")
            return

        for filename in os.listdir(self.knowledge_dir):
            if filename.endswith(".txt") or filename.endswith(".md"):
                filepath = os.path.join(self.knowledge_dir, filename)
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                    self.documents.append({
                        "source": filename,
                        "content": content,
                    })
        
        logger.info(f"RAG: {len(self.documents)} documentos carregados.")

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Busca documentos relevantes (busca por palavras-chave simples).
        
        TODO: substituir por embeddings reais (OpenAI Embeddings + Chroma)
        """
        if not self.documents:
            return []

        # Busca simples por palavras-chave (para protótipo)
        query_words = set(query.lower().split())
        scored = []
        for doc in self.documents:
            content_words = set(doc["content"].lower().split())
            score = len(query_words & content_words) / max(len(query_words), 1)
            if score > 0:
                scored.append((score, doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored[:top_k]]

    def get_context(self, query: str) -> str:
        """Retorna contexto formatado para o LLM."""
        docs = self.search(query)
        if not docs:
            return ""
        
        context_parts = []
        for doc in docs:
            context_parts.append(f"[{doc['source']}]\n{doc['content'][:500]}")
        
        return "\n\n".join(context_parts)


# ── Tools ───────────────────────────────────────────────────────

class OdontoTools:
    """Tools que o agente pode usar."""

    @staticmethod
    def triagem(sintomas: str, duracao: str = None, intensidade: str = None) -> dict:
        """Realiza triagem odontológica básica."""
        logger.info(f"Tool triagem: sintomas={sintomas}, duracao={duracao}, intensidade={intensidade}")
        
        sintomas_lower = sintomas.lower()
        
        # Palavras-chave de emergencia
        emergencia = ["sangramento", "trauma", "quebrado", "avulsão", "inchaço forte", "febre"]
        urgente = ["dor forte", "dor intensa", "abscesso", "pus", "inchaço"]
        moderado = ["dor", "sensibilidade", "sangramento gengiva", "mau hálito"]
        
        if any(p in sintomas_lower for p in emergencia):
            return {
                "nivel_urgencia": "emergencia",
                "recomendacao": "Procure atendimento odontológico de urgência IMEDIATAMENTE.",
                "orientacoes": [
                    "Vá a um pronto-socorro odontológico ou hospital",
                    "Em caso de trauma, preserve o dente em leite ou soro fisiológico",
                    "Não toque na raiz do dente"
                ],
                "deve_procurar_dentista": True
            }
        
        if any(p in sintomas_lower for p in urgente):
            return {
                "nivel_urgencia": "alto",
                "recomendacao": "Agende uma consulta odontológica o mais rápido possível (até 24-48h).",
                "orientacoes": [
                    "Evite alimentos muito quentes ou frios",
                    "Não tome antibióticos sem prescrição",
                    "Faça bochechos com água morna e sal"
                ],
                "deve_procurar_dentista": True
            }
        
        if any(p in sintomas_lower for p in moderado):
            return {
                "nivel_urgencia": "moderado",
                "recomendacao": "Agende uma consulta odontológica em breve.",
                "orientacoes": [
                    "Mantenha higiene bucal adequada",
                    "Use fio dental diariamente",
                    "Evite alimentos açucarados"
                ],
                "deve_procurar_dentista": True
            }
        
        return {
            "nivel_urgencia": "baixo",
            "recomendacao": "Continue mantendo bons hábitos de higiene bucal.",
            "orientacoes": [
                "Escove os dentes 3x ao dia",
                "Use fio dental diariamente",
                "Faça check-ups regulares a cada 6 meses"
            ],
            "deve_procurar_dentista": False
        }

    @staticmethod
    def orientacoes_pos_procedimento(procedimento: str) -> dict:
        """Retorna orientações pós-procedimento."""
        procedimento_lower = procedimento.lower()
        
        orientacoes = {
            "extração": {
                "titulo": "Cuidados após extração dentária",
                "orientacoes": [
                    "Morda uma gaze por 30-40 minutos",
                    "Não faça bochechos nas primeiras 24h",
                    "Evite alimentos quentes por 48h",
                    "Não use canudo (pressão negativa)",
                    "Tome a medicação prescrita conforme orientação",
                    "Aplique gelo na região externa (20min on/20min off)"
                ],
                "quando_procurar": "Sangramento persistente após 24h, dor que não melhora com medicação, febre"
            },
            "limpeza": {
                "titulo": "Cuidados após limpeza/profilaxia",
                "orientacoes": [
                    "Sensibilidade é normal por 2-3 dias",
                    "Evite alimentos muito pigmentados por 24h",
                    "Continue escovando normalmente",
                    "Use fio dental normalmente"
                ],
                "quando_procurar": "Sensibilidade que não melhora após 1 semana"
            },
            "restauração": {
                "titulo": "Cuidados após restauração",
                "orientacoes": [
                    "Evite mastigar no lado restaurado por 24h",
                    "Sensibilidade é normal nos primeiros dias",
                    "Evite alimentos muito duros"
                ],
                "quando_procurar": "Dor ao mordida que persiste, restauração que caiu"
            },
            "canal": {
                "titulo": "Cuidados após tratamento de canal",
                "orientacoes": [
                    "Não mastigue no lado tratado até a restauração definitiva",
                    "Dor leve é normal por alguns dias",
                    "Tome a medicação prescrita",
                    "Retorne para a restauração definitiva no prazo indicado"
                ],
                "quando_procurar": "Dor intensa, inchaço, gosto de remédio"
            }
        }
        
        for key, value in orientacoes.items():
            if key in procedimento_lower:
                return value
        
        return {
            "titulo": "Orientações gerais pós-procedimento",
            "orientacoes": [
                "Siga todas as orientações dadas pelo seu dentista",
                "Tome as medicações prescritas",
                "Em caso de dúvida, entre em contato com a clínica"
            ],
            "quando_procurar": "Qualquer sintoma fora do esperado"
        }

    @staticmethod
    def higiene_bucal(topico: str = "geral") -> dict:
        """Retorna orientações de higiene bucal."""
        topicos = {
            "geral": {
                "titulo": "Higiene bucal geral",
                "orientacoes": [
                    "Escove os dentes pelo menos 3x ao dia (após as refeições)",
                    "Use fio dental pelo menos 1x ao dia",
                    "Troque a escova a cada 3 meses",
                    "Use creme dental com flúor",
                    "Escove a língua também"
                ]
            },
            "escovação": {
                "titulo": "Técnica de escovação",
                "orientacoes": [
                    "Use escova de cerdas macias",
                    "Faça movimentos circulares e suaves",
                    "Escove por pelo menos 2 minutos",
                    "Não escove com força excessiva",
                    "Incline a escova a 45° em relação à gengiva"
                ]
            },
            "fio dental": {
                "titulo": "Uso do fio dental",
                "orientacoes": [
                    "Use cerca de 40cm de fio dental",
                    "Enrole nos dedos médios",
                    "Deslize suavemente entre os dentes",
                    "Faça movimento de 'C' ao redor de cada dente",
                    "Não force contra a gengiva"
                ]
            },
            "crianças": {
                "titulo": "Higiene bucal infantil",
                "orientacoes": [
                    "Comece a limpar a gengiva do bebê antes dos dentes nascerem",
                    "Use escova infantil com cabeça pequena",
                    "Crianças até 3 anos: quantidade de creme dental de um grão de arroz",
                    "Crianças de 3-6 anos: quantidade de uma ervilha",
                    "Supervise a escovação até os 8-10 anos"
                ]
            }
        }
        
        return topicos.get(topico.lower(), topicos["geral"])


# ── Agent ───────────────────────────────────────────────────────

class OdontoAgent:
    """Agente principal do OdontoAi."""

    def __init__(self):
        self.rag = RAGEngine()
        self.tools = OdontoTools()
        self._current_patient: Optional[dict] = None
        logger.info("OdontoAgent inicializado.")

    async def process(self, message: str, context: dict = None) -> AgentResponse:
        """Processa uma mensagem do paciente e retorna resposta."""
        logger.info(f"Processando: '{message}'")
        
        # 1. Tentar usar tools primeiro
        tool_result = await self._try_tools(message)
        if tool_result:
            return tool_result
        
        # 2. Buscar contexto no RAG
        rag_context = self.rag.get_context(message)
        
        # 3. Gerar resposta (aqui o LLM seria chamado)
        # Por enquanto, respostas baseadas em regras
        response = self._generate_response(message, rag_context, context)
        
        return AgentResponse(
            response=response,
            tool_used=None,
            confidence=0.8,
            should_escalate=False
        )

    async def _try_tools(self, message: str) -> Optional[AgentResponse]:
        """Tenta usar uma tool baseada na mensagem."""
        msg_lower = message.lower()
        
        # Triagem
        if any(p in msg_lower for p in ["dor", "sangramento", "inchaço", "quebrado", "trauma", "sintoma"]):
            result = self.tools.triagem(sintomas=message)
            response_text = (
                f"Baseado nos seus sintomas, o nivel de urgencia e {result['nivel_urgencia']}. "
                f"{result['recomendacao']} "
                f"Orientacoes: {' '.join(result['orientacoes'][:2])}"
            )
            return AgentResponse(
                response=response_text,
                tool_used="triagem",
                confidence=0.9,
                should_escalate=result["nivel_urgencia"] in ["emergencia", "alto"]
            )
        
        # Pós-procedimento
        if any(p in msg_lower for p in ["pós", "depois", "após", "extração", "limpeza", "restauração", "canal"]):
            result = self.tools.orientacoes_pos_procedimento(message)
            titulo = result['titulo']
            orientacoes = ' '.join(result['orientacoes'][:3])
            response_text = f"{titulo}. {orientacoes}"
            return AgentResponse(
                response=response_text,
                tool_used="orientacoes_pos_procedimento",
                confidence=0.9,
                should_escalate=False
            )
        
        # Higiene
        if any(p in msg_lower for p in ["escovar", "fio dental", "higiene", "limpeza boca", "escova"]):
            topico = "geral"
            if "fio" in msg_lower:
                topico = "fio dental"
            elif "criança" in msg_lower or "filho" in msg_lower:
                topico = "crianças"
            elif "escova" in msg_lower:
                topico = "escovação"
            
            result = self.tools.higiene_bucal(topico)
            titulo = result['titulo']
            orientacoes = ' '.join(result['orientacoes'][:3])
            response_text = f"{titulo}. {orientacoes}"
            return AgentResponse(
                response=response_text,
                tool_used="higiene_bucal",
                confidence=0.95,
                should_escalate=False
            )
        
        # ── Prontuário Tools ─────────────────────────────────
        # Buscar paciente por CPF
        cpf_match = re.search(r"(\d{3}\.?\d{3}\.?\d{3}-?\d{2})", message)
        if cpf_match:
            cpf = cpf_match.group(1)
            patient = prontuario.find_patient_by_cpf(cpf)
            if patient:
                self._current_patient = patient
                return AgentResponse(
                    response=(
                        f"Encontrei seu cadastro, {patient['nome']}! "
                        f"Seu CPF termina em {cpf[-2:]}. "
                        "Como posso ajudar hoje?"
                    ),
                    tool_used="buscar_paciente_cpf",
                    confidence=1.0,
                    should_escalate=False,
                )
            else:
                return AgentResponse(
                    response=(
                        "Não encontrei seu cadastro com esse CPF. "
                        "Gostaria de se cadastrar? Me diga seu nome completo e data de nascimento."
                    ),
                    tool_used="buscar_paciente_cpf",
                    confidence=0.9,
                    should_escalate=False,
                )
        
        # Registro de novo paciente (nome + data nascimento)
        if any(p in msg_lower for p in ["quero me cadastrar", "meu nome é", "me chamo", "cadastrar"]):
            # Tentar extrair nome e data
            name = None
            dob = None
            for prefix in ["meu nome é ", "me chamo "]:
                if prefix in msg_lower:
                    rest = message[message.lower().index(prefix) + len(prefix):]
                    name = rest.split(",")[0].split(" e ")[0].strip()
                    break
            
            date_match = re.search(r"(\d{2}/\d{2}/\d{4})", message)
            if date_match:
                parts = date_match.group(1).split("/")
                dob = f"{parts[2]}-{parts[1]}-{parts[0]}"
            
            if name and dob and "cpf" in msg_lower and cpf_match:
                cpf = cpf_match.group(1)
                email_match = re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", message)
                email = email_match.group(0) if email_match else None
                result = prontuario.create_patient_sync(
                    nome=name, cpf=cpf, data_nascimento=dob, email=email
                )
                if result:
                    self._current_patient = result
                    return AgentResponse(
                        response=(
                            f"Cadastro realizado com sucesso, {result['nome']}! "
                            "Seu prontuário foi criado. Como posso ajudar?"
                        ),
                        tool_used="criar_paciente",
                        confidence=1.0,
                        should_escalate=False,
                    )
                else:
                    return AgentResponse(
                        response="Desculpe, houve um erro ao criar seu cadastro. Tente novamente.",
                        tool_used="criar_paciente",
                        confidence=0.7,
                        should_escalate=True,
                    )
        
        # Agendamento de consulta
        if any(p in msg_lower for p in ["agendar", "marcar consulta", "quero uma consulta"]):
            patient = getattr(self, "_current_patient", None)
            if not patient:
                # Tentar buscar por identificação na mensagem
                name_match = re.search(r"(?:para|pro|pra)\s+(\w+(?:\s+\w+){1,3})", msg_lower)
                if name_match:
                    found = prontuario.find_patient_by_name(name_match.group(1))
                    if found:
                        patient = found
                        self._current_patient = patient
            
            if patient:
                date_match = re.search(r"(\d{2}/\d{2}/\d{4})", message)
                if date_match:
                    parts = date_match.group(1).split("/")
                    data = f"{parts[2]}-{parts[1]}-{parts[0]}"
                    record = prontuario.schedule_appointment_sync(
                        patient_id=patient["id"],
                        data_consulta=data,
                        dentist_id="OdontoAi",
                        status="agendado",
                    )
                    if record:
                        return AgentResponse(
                            response=(
                                f"Perfeito! Sua consulta foi agendada para {date_match.group(1)}. "
                                "Enviaremos um lembrete. Posso ajudar com mais algo?"
                            ),
                            tool_used="agendar_consulta",
                            confidence=1.0,
                            should_escalate=False,
                        )
                else:
                    return AgentResponse(
                        response=(
                            f"Claro, {patient['nome']}! Para qual data gostaria de agendar? "
                            "Por favor, me informe a data no formato dia/mês/ano."
                        ),
                        tool_used="agendar_consulta",
                        confidence=0.9,
                        should_escalate=False,
                    )
            else:
                return AgentResponse(
                    response=(
                        "Para agendar, preciso primeiro identificar você. "
                        "Por favor, me informe seu CPF ou nome completo."
                    ),
                    tool_used="agendar_consulta",
                    confidence=0.8,
                    should_escalate=False,
                )
        
        # Histórico do paciente
        if any(p in msg_lower for p in ["meu histórico", "meus registros", "minhas consultas", "meu prontuário"]):
            patient = getattr(self, "_current_patient", None)
            if patient:
                history = prontuario.get_patient_history_sync(patient["id"])
                if history:
                    n_consultas = len(history.get("records", []))
                    n_planos = len(history.get("treatment_plans", []))
                    return AgentResponse(
                        response=(
                            f"{patient['nome']}, você tem {n_consultas} consultas registradas "
                            f"e {n_planos} planos de tratamento. "
                            "Deseja detalhes de alguma consulta específica?"
                        ),
                        tool_used="historico_paciente",
                        confidence=1.0,
                        should_escalate=False,
                    )
            return AgentResponse(
                response=(
                    "Para consultar seu histórico, preciso primeiro identificar você. "
                    "Por favor, informe seu CPF."
                ),
                tool_used="historico_paciente",
                confidence=0.8,
                should_escalate=False,
            )
        
        return None

    def _generate_response(self, message: str, rag_context: str, context: dict = None) -> str:
        """Gera resposta usando RAG context + regras.
        
        TODO: integrar com LLM (OpenAI/Anthropic) para respostas mais naturais.
        """
        msg_lower = message.lower()
        
        # Saudação
        if any(p in msg_lower for p in ["olá", "oi", "bom dia", "boa tarde", "boa noite", "hey"]):
            return (
                "Olá! Eu sou o OdontoAi, seu assistente odontológico. "
                "Como posso te ajudar hoje? Posso fazer uma triagem, dar orientações de higiene "
                "ou explicar cuidados após procedimentos."
            )
        
        # Despedida
        if any(p in msg_lower for p in ["tchau", "obrigado", "valeu", "até mais"]):
            return "De nada! Cuide bem do seu sorriso e não esqueça de agendar seu check-up. Até mais!"
        
        # Agendamento
        if any(p in msg_lower for p in ["agendar", "marcar", "consulta", "horário"]):
            return (
                "Para agendar uma consulta, entre em contato com a clínica pelo telefone ou WhatsApp. "
                "Posso te ajudar com mais alguma coisa?"
            )
        
        # Se tem contexto RAG, usar
        if rag_context:
            return f"Com base nas informações que tenho: {rag_context[:300]}"
        
        # Fallback
        return (
            "Entendi sua dúvida. Para te dar a melhor orientação, "
            "poderia me dar mais detalhes? Posso ajudar com triagem de sintomas, "
            "orientações de higiene bucal ou cuidados após procedimentos."
        )


# ── FastAPI App ─────────────────────────────────────────────────

agent = OdontoAgent()


@asynccontextmanager
async def agent_lifespan(app: FastAPI):
    logger.info("OdontoAi Agent iniciando...")
    await init_db()
    yield
    await close_db()
    logger.info("OdontoAi Agent encerrado.")


app = FastAPI(
    title="OdontoAi Agent API",
    description="Cérebro do assistente odontológico - RAG + Tools",
    version="1.0.0",
    lifespan=agent_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok", "service": "odontoai-agent", "rag_docs": len(agent.rag.documents)}


@app.post("/chat", response_model=AgentResponse)
async def chat(request: AgentRequest):
    """Endpoint principal de chat."""
    try:
        return await agent.process(request.message, request.context)
    except Exception as e:
        logger.error(f"Erro no chat: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/triagem", response_model=TriagemResponse)
async def triagem(request: TriagemRequest):
    """Endpoint de triagem odontológica."""
    try:
        result = agent.tools.triagem(
            sintomas=request.sintomas,
            duracao=request.duracao,
            intensidade=request.intensidade
        )
        return TriagemResponse(**result)
    except Exception as e:
        logger.error(f"Erro na triagem: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/knowledge")
async def list_knowledge():
    """Lista documentos na base de conhecimento."""
    return {
        "documents": [
            {"source": doc["source"], "preview": doc["content"][:100]}
            for doc in agent.rag.documents
        ]
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("AGENT_PORT", "8090"))
    uvicorn.run("agent:app", host="0.0.0.0", port=port, reload=True)
