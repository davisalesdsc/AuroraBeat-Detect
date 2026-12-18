"""Stems (voz e instrumentos separados) para reconhecer as seções.
Usa o Separador de Stems que já está instalado no Mac (~/SeparadorStems): lê as pastas prontas em
~/Music/Repertório ou separa com o Python/Demucs dele. Não instala nada."""
import json
import os
import re
import subprocess
import unicodedata

import numpy as np

import engine as E

STEMS = ["vocals", "guitar", "bass", "piano", "drums", "other"]
# nomes dos arquivos do Separador ("01 Voz.mp3", "02 Guitarra e Violão.mp3", ...)
FILE_KEYS = {"vocals": "voz", "guitar": "guitarra", "bass": "baixo", "piano": "teclado",
             "drums": "bateria", "other": "outros"}
ENV_FPS = 20
SEP_HOME = os.path.join(os.path.expanduser("~"), "SeparadorStems")


def separator_python():
    p = os.path.join(SEP_HOME, ".runtime", "venv", "bin", "python")
    return p if os.path.isfile(p) else None


def repertorio_dirs():
    out = []
    try:
        with open(os.path.join(SEP_HOME, "config.json"), encoding="utf-8") as f:
            out.append(os.path.expanduser(json.load(f).get("pasta_saida", "")))
    except Exception:
        pass
    out.append(os.path.join(os.path.expanduser("~"), "Music", "Repertório"))
    out.append(os.path.join(os.path.expanduser("~"), "Music", "Repertorio"))
    seen, res = set(), []
    for d in out:
        if d and os.path.isdir(d) and d not in seen:
            seen.add(d)
            res.append(d)
    return res


def _norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)
    s = re.sub(r"bpm original|quantizado|\d+ bpm|ao vivo|official|oficial|video|clipe|audio|lyric", " ", s)
    return [w for w in re.findall(r"[a-z0-9]+", s) if len(w) > 1]


def _stem_files(folder):
    files = {}
    for f in os.listdir(folder):
        low = unicodedata.normalize("NFKD", f).encode("ascii", "ignore").decode().lower()
        if not low.endswith((".mp3", ".wav", ".flac", ".m4a")):
            continue
        for k, key in FILE_KEYS.items():
            if key in low and k not in files:
                files[k] = os.path.join(folder, f)
    return files


def find_existing(name):
    """pasta do Repertório com os stems desta música (pelo nome), ou None"""
    want = set(_norm(name))
    if not want:
        return None
    best = (0.0, None)
    for root in repertorio_dirs():
        for d in os.listdir(root):
            p = os.path.join(root, d)
            if not os.path.isdir(p):
                continue
            have = set(_norm(d))
            if not have:
                continue
            sc = len(want & have) / float(min(len(want), len(have)))
            if sc > best[0] and "vocals" in _stem_files(p):
                best = (sc, p)
    return best[1] if best[0] >= 0.6 else None


def _env(y, fps=ENV_FPS):
    hop = int(E.SR / fps)
    n = len(y) // hop
    if n < 1:
        return np.zeros(1, np.float32)
    x = np.asarray(y[:n * hop], np.float32).reshape(n, hop)
    return np.sqrt((x * x).mean(axis=1) + 1e-12).astype(np.float32)


def features(stems):
    """stems: {nome: mono 22050}. devolve {"env": {nome: rms por quadro (20/s)}, "vchroma": chroma da voz}"""
    env = {k: _env(v) for k, v in stems.items()}
    vc = E.compute_chroma(np.asarray(stems["vocals"], np.float32)) if "vocals" in stems else None
    return {"env": env, "vchroma": vc, "lag": 0}


def from_folder(folder, progress=None):
    files = _stem_files(folder)
    stems = {}
    for i, (k, p) in enumerate(files.items()):
        if progress:
            progress(0.1 + 0.6 * i / max(1, len(files)), "Lendo os stems prontos...")
        stems[k] = E.decode_mono(p)
    return stems


def separate(src, out_npz, progress=None):
    py = separator_python()
    if not py:
        raise RuntimeError("O Separador de Stems não está instalado (~/SeparadorStems).")
    helper = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stems_helper.py")
    env = dict(os.environ)
    rt = os.path.join(SEP_HOME, ".runtime")
    env.update(HF_HOME=os.path.join(rt, "hf"), HF_HUB_DISABLE_TELEMETRY="1", PYTHONUNBUFFERED="1",
               PYTHONWARNINGS="ignore")
    def low():
        try:
            os.nice(10)
        except Exception:
            pass
    p = subprocess.Popen([py, helper, src, out_npz], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, env=env, preexec_fn=low if os.name == "posix" else None)
    tail = []
    for line in p.stdout:
        line = line.strip()
        m = re.match(r"PROG ([\d.]+)", line)
        if m:
            if progress:
                progress(0.05 + 0.8 * float(m.group(1)) / 100, "Separando voz e instrumentos... %d%%" % float(m.group(1)))
        elif line:
            tail = (tail + [line])[-4:]
    p.wait()
    if p.returncode != 0 or not os.path.exists(out_npz):
        raise RuntimeError("A separação falhou: " + " | ".join(tail)[-400:])
    d = np.load(out_npz)
    return {k: d[k].astype(np.float32) for k in STEMS if k in d.files}


def align_lag(y_mix, feat):
    """os stems prontos vieram de outro download: acha o deslocamento (em quadros) pela energia"""
    a = _env(y_mix)
    b = sum(feat["env"][k][:len(a)] for k in feat["env"])
    n = min(len(a), len(b))
    if n < ENV_FPS * 20:
        return 0
    a, b = np.log1p(30 * a[:n]), np.log1p(30 * b[:n])
    a, b = a - a.mean(), b - b.mean()
    best, lag = -1e9, 0
    for L in range(-ENV_FPS * 10, ENV_FPS * 10 + 1):
        if L >= 0:
            s = float(a[L:] @ b[:n - L])
        else:
            s = float(a[:n + L] @ b[-L:])
        if s > best:
            best, lag = s, L
    return lag
