"""Roda DENTRO do Python do Separador de Stems (~/SeparadorStems/.runtime/venv), que já tem torch + Demucs.
Uso: python stems_helper.py <audio> <saida.npz>
Grava os 6 stems em mono 22050 Hz (float16) e imprime 'PROG <0-100>' para a barra de progresso."""
import math
import subprocess
import sys

import numpy as np


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def decode(path, sr):
    cmd = [ffmpeg_exe(), "-v", "error", "-nostdin", "-i", path, "-vn", "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise SystemExit("ffmpeg: " + p.stderr.decode("utf-8", "ignore")[-300:])
    return np.frombuffer(p.stdout, dtype=np.float32).reshape(-1, 2).T.copy()


def main():
    src, out = sys.argv[1], sys.argv[2]
    import os
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    try:
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    except Exception:
        pass
    print("PROG 1", flush=True)
    model = get_model("htdemucs_6s")
    model.eval()
    sr = int(model.samplerate)
    audio = decode(src, sr)
    wav = torch.from_numpy(audio)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std
    total = 0
    for sub in getattr(model, "models", [model]):
        seg = int(sub.samplerate * float(sub.segment))
        total += math.ceil((wav.shape[-1] + int(0.5 * sub.samplerate)) / int(0.75 * seg))
    total = max(1, total)
    done = [0]

    def cb(d):
        if d.get("state") == "end":
            done[0] += 1
            print("PROG %.1f" % min(99.0, 2 + 97.0 * done[0] / total), flush=True)

    with torch.no_grad():
        res = apply_model(model, wav[None], shifts=1, split=True, overlap=0.1,
                          progress=False, device="cpu", num_workers=0, callback=cb)[0]
    res = (res * std + mean).numpy()
    data = {"sr": np.array(22050)}
    for i, name in enumerate(model.sources):
        m = res[i].mean(axis=0)
        if sr == 44100:
            m = 0.5 * (m[0::2][: len(m) // 2] + m[1::2][: len(m) // 2])     # 44,1k -> 22,05k (média de 2)
        data[name] = m.astype(np.float16)
    np.savez(out, **data)
    print("PROG 100", flush=True)


if __name__ == "__main__":
    main()
