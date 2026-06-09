#!/bin/bash
# OdontoAi Voice - Start Script
# Inicia o Agent (porta 8090) e o Voice Server (porta 8080)

echo "🦷 Iniciando OdontoAi..."
echo ""

# Iniciar o Agent em background
echo "🧠 Iniciando OdontoAi Agent (porta 8090)..."
cd /app/src/agent
python -c "
import sys
sys.path.insert(0, '/app/src/agent')
from agent import app
import uvicorn
uvicorn.run(app, host='0.0.0.0', port=8090, log_level='info')
" &
AGENT_PID=$!
echo "   Agent PID: $AGENT_PID"

# Aguardar agent iniciar
sleep 3

# Iniciar o Voice Server
echo "🎙️ Iniciando OdontoAi Voice Server (porta 8080)..."
cd /app/src
uvicorn server:app --host 0.0.0.0 --port 8080 --log-level info

# Cleanup
kill $AGENT_PID 2>/dev/null
