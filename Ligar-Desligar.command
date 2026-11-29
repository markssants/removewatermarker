#!/bin/bash
# Duplo clique: liga o app se estiver desligado, desliga se estiver ligado.
cd "$(dirname "$0")" || exit 1
PORT=5050
URL="http://localhost:$PORT"

PID=$(lsof -nP -tiTCP:$PORT -sTCP:LISTEN | head -1)
if [ -n "$PID" ]; then
  # só encerra se for este app
  if ps -p "$PID" -o command= | grep -q "app\.py"; then
    kill "$PID" && echo "🔴 Servidor DESLIGADO."
  else
    echo "A porta $PORT está sendo usada por outro programa (PID $PID). Nada foi feito."
  fi
  exit
fi

if [ ! -x .venv/bin/python ]; then
  echo "Ambiente .venv não encontrado. Veja o README.md."
  exit 1
fi
nohup .venv/bin/python app.py > server.log 2>&1 &
for _ in $(seq 40); do
  if curl -s -o /dev/null "$URL"; then
    echo "🟢 Servidor LIGADO em $URL"
    [ -z "$NO_OPEN" ] && open "$URL"
    exit
  fi
  sleep 0.5
done
echo "Não consegui ligar. Últimas linhas do server.log:"
tail -20 server.log
exit 1
