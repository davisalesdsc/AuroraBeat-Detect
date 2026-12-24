# AuroraBeat Detect

Detecta o BPM e as mudanças de andamento de uma música (rede neural Beat This!, via ONNX), reconhece as seções
(letra sincronizada + stems + Whisper) e prepara o áudio para ensaio/palco: BPM fixo ou grade quantizada,
mapa de tempo em MIDI, click e guia de voz (GPS).

Duas formas de usar:

- **Script do REAPER** (`reaper/AuroraBeat_Detect_vX.Y.lua`): ajusta o áudio com stretch markers, cria marcadores de
  tempo e de seção e as faixas de GPS e Click, direto no projeto. Ctrl+Z desfaz tudo.
- **Aplicativo** (`src/` + `mac/AuroraBeat Detect.app`): janela própria com detecção, edição das seções e exportação
  (áudio, MIDI, GPS, click).

## Instalador do Mac (.pkg)

O `.pkg` instala o app em Aplicativos e o script do REAPER em
`~/Library/Application Support/REAPER/Scripts/AuroraBeat`, e prepara o Python próprio (precisa de internet na
primeira vez). Para gerar:

- **No GitHub:** Actions > "Gerar instalador .pkg" > Run workflow (o arquivo sai em *Artifacts*), ou crie uma tag
  `v2.3` e ele vai para *Releases*.
- **Num Mac:** `mac/Criar instalador PKG.command` (dois cliques) ou `./scripts/build_pkg.sh`.

Sem assinatura da Apple, na primeira abertura: botão direito no `.pkg` > Abrir.

No REAPER, uma vez: Actions > Show action list > New action > Load ReaScript e escolha
`AuroraBeat/AuroraBeat_Detect_vX.Y.lua`.

## Estrutura

```
src/        código Python (motor, servidor, janela) e interface web
reaper/     script Lua do REAPER
mac/        app-modelo (.app), scripts do instalador (pkg_scripts), gerador local
windows/    inicializador (não testado)
scripts/    build_pkg.sh (usado pelo GitHub Actions)
models/     beat_this_final0.onnx (rede de batidas)
```

Registros de problemas: `~/AuroraBeat/log.txt`, `~/AuroraBeat/guias/ultimo_log_guias.txt`,
`/tmp/aurorabeat_instalacao.log`.
