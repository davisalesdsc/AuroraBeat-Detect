"""Roda no Python do Separador de Stems (tem torch) com o Whisper instalado em ~/AuroraBeat/pylib.
Uso: python whisper_helper.py <voz_16k.wav> <saida.json> [modelo]
Lê o WAV sem ffmpeg e grava [{start,end,text}]. Imprime 'PROG <0-100>'."""
import json
import sys
import wave

import numpy as np


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw != 2 or sr != 16000:
        raise SystemExit("WAV precisa ser 16 kHz / 16 bits")
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x


def main():
    src, out = sys.argv[1], sys.argv[2]
    name = sys.argv[3] if len(sys.argv) > 3 else "base"
    import torch
    import whisper
    try:
        import os
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    except Exception:
        pass
    print("PROG 2", flush=True)
    audio = read_wav(src)
    model = whisper.load_model(name, device="cpu")
    print("PROG 10", flush=True)
    total = len(audio) / 16000.0
    # só os trechos onde há voz (lista vinda do app); sem lista, a música toda
    rngs = [[0.0, total]]
    if len(sys.argv) > 4:
        try:
            with open(sys.argv[4]) as f:
                r_ = [[max(0.0, float(a)), min(total, float(b))] for a, b in json.load(f)]
            if r_:
                rngs = r_
        except Exception:
            pass
    pieces = []
    for a, b in rngs:          # pedaços de até 30 s (o Whisper trabalha em 30 s)
        t = a
        while t < b - 0.5:
            pieces.append((t, min(b, t + 30.0)))
            t += 30.0
    todo = sum(b - a for a, b in pieces) or 1.0
    done = 0.0
    segs = []
    for a, b in pieces:
        piece = audio[int(a * 16000):int(b * 16000)]
        if len(piece) > 16000:
            r = model.transcribe(piece, language="pt", fp16=False, temperature=0.0,
                                 condition_on_previous_text=False, no_speech_threshold=0.6, verbose=None)
            for s in r.get("segments", []):
                if s.get("no_speech_prob", 0) > 0.7:
                    continue
                segs.append({"start": a + float(s["start"]), "end": a + float(s["end"]), "text": s["text"].strip()})
        done += b - a
        print("PROG %.1f" % (10 + 89 * min(1.0, done / todo)), flush=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(segs, f, ensure_ascii=False)
    print("PROG 100", flush=True)


if __name__ == "__main__":
    main()
