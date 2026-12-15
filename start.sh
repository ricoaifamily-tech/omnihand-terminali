#!/bin/bash
set -e

echo "[OmniHand] Installing dependencies..."
pip install -q -r requirements.txt

if [ ! -f "./cloudflared" ]; then
  echo "[OmniHand] Downloading Cloudflare Tunnel..."
  wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared
  chmod +x cloudflared
fi

pkill -f omnihand_server.py || true
pkill -f cloudflared || true
sleep 1

echo "[OmniHand] Launching OmniHand Terminal v2.2..."
nohup python3 omnihand_server.py > server.log 2>&1 &
sleep 3

nohup ./cloudflared tunnel --url http://localhost:8000 > tunnel.log 2>&1 &
sleep 6

LIVE_URL=$(grep -oE "https://[a-zA-Z0-9-]+\.trycloudflare\.com" tunnel.log | head -n 1)
echo "=========================================="
echo "OMNIHAND STATUS: ONLINE"
echo "LIVE PUBLIC URL: $LIVE_URL"
echo "=========================================="
