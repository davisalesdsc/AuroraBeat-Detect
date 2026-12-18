#!/bin/bash
# Gera o .pkg num Mac (dois cliques). O resultado fica em build/
cd "$(dirname "$0")/.."
./scripts/build_pkg.sh && open build || { echo "Falhou."; }
read -n 1 -s -r -p "Tecle algo para fechar..."
