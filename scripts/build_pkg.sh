#!/bin/bash
# Monta o instalador "AuroraBeat Detect <versão>.pkg". Precisa de macOS (pkgbuild/productbuild).
# Uso: scripts/build_pkg.sh [saida_dir]
set -e
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
LUA="$(ls reaper/AuroraBeat_Detect_v*.lua | sort -V | tail -1)"
VER="$(basename "$LUA" .lua | sed 's/.*_v//')"
OUTDIR="${1:-$ROOT/build}"
ST="$(mktemp -d)"
PY_FILES="engine.py server.py beatnet.py stems.py lyrics.py stems_helper.py whisper_helper.py cli.py"
APP="$ST/root/Applications/AuroraBeat Detect.app"
SUP="$ST/root/Library/Application Support/AuroraBeat"
mkdir -p "$ST/root/Applications" "$SUP/motor/modelos" "$OUTDIR"

# 1) app
cp -R "mac/AuroraBeat Detect.app" "$APP"
for f in app.py $PY_FILES; do cp "src/$f" "$APP/Contents/Resources/"; done
cp -R src/static "$APP/Contents/Resources/static"
mkdir -p "$APP/Contents/Resources/modelos" && cp models/beat_this_final0.onnx "$APP/Contents/Resources/modelos/"
chmod +x "$APP/Contents/MacOS/AuroraBeat"

# 2) script do REAPER + motor (o postinstall copia para a pasta do REAPER do usuário)
for f in $PY_FILES; do cp "src/$f" "$SUP/motor/"; done
cp models/beat_this_final0.onnx "$SUP/motor/modelos/"
cp "$LUA" "$SUP/"

chmod +x mac/pkg_scripts/postinstall
pkgbuild --root "$ST/root" --scripts "$ROOT/mac/pkg_scripts" --identifier com.aurorabeat.detect --version "$VER" \
  --install-location / "$ST/componente.pkg"
cat > "$ST/dist.xml" <<XML
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="1">
  <title>AuroraBeat Detect</title>
  <welcome language="pt-BR" mime-type="text/plain"><![CDATA[Instala o aplicativo AuroraBeat Detect (em Aplicativos) e o script do REAPER (BPM fixo, seguir andamentos, GPS e Click) direto na pasta de scripts do REAPER. Feche o REAPER antes. Na primeira instalação o Python do AuroraBeat é baixado (1 a 3 minutos, precisa de internet).]]></welcome>
  <options customize="never" require-scripts="false" hostArchitectures="arm64,x86_64"/>
  <domains enable_anywhere="false" enable_currentUserHome="false" enable_localSystem="true"/>
  <choices-outline><line choice="default"/></choices-outline>
  <choice id="default" title="AuroraBeat Detect"><pkg-ref id="com.aurorabeat.detect"/></choice>
  <pkg-ref id="com.aurorabeat.detect" version="$VER" onConclusion="none">componente.pkg</pkg-ref>
</installer-gui-script>
XML
productbuild --distribution "$ST/dist.xml" --package-path "$ST" "$OUTDIR/AuroraBeat Detect $VER.pkg"
rm -rf "$ST"
echo "Pronto: $OUTDIR/AuroraBeat Detect $VER.pkg"
