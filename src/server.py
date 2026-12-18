"""AuroraBeat - servidor local (roda no seu computador, abre no navegador).

    python3 server.py            (abre http://127.0.0.1:8765)
"""
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlparse

import numpy as np

import engine as E

VERSION = "3.4"   # o app novo encerra um servidor antigo que ficou rodando
import beatnet as BN
import stems as ST
import lyrics as LY

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.join(os.path.expanduser("~"), "AuroraBeat")
CACHE = os.path.join(HOME, ".cache")
EXPORTS = os.path.join(HOME, "Exportados")
PORT = int(os.environ.get("AURORABEAT_PORT", "8765"))
for d in (CACHE, EXPORTS):
    os.makedirs(d, exist_ok=True)

JOBS = {}
TRACKS = {}
LOCK = threading.Lock()


def safe_name(s):
    s = re.sub(r"[\\/:*?\"<>|]+", " ", s).strip()
    return s[:120] or "musica"


# ------------------------------------------------------------------ jobs
def start_job(fn, *a):
    jid = uuid.uuid4().hex[:10]
    JOBS[jid] = {"status": "running", "progress": 0.0, "message": "Começando...", "result": None}

    def progress(p, msg=None):
        JOBS[jid]["progress"] = min(max(p, 0.0), 1.0)
        if msg:
            JOBS[jid]["message"] = msg

    def run():
        try:
            JOBS[jid]["result"] = fn(progress, *a)
            JOBS[jid]["status"] = "done"
            JOBS[jid]["progress"] = 1.0
        except Exception as e:  # noqa
            traceback.print_exc()
            JOBS[jid]["status"] = "error"
            JOBS[jid]["message"] = str(e)

    threading.Thread(target=run, daemon=True).start()
    return jid


# ------------------------------------------------------------------ faixa
def track_json(tr):
    return {
        "id": tr["id"], "name": tr["name"], "duration": tr["duration"], "peaks": tr["peaks"],
        "segments": tr["segments"], "beats": tr["beats"], "bpb": tr["bpb"], "downbeat": tr["downbeat"],
        "segfirst": E.seg_first_idx(tr["beats"], tr["segments"]), "downs": tr.get("downs"), "engine": tr.get("engine", "classico"),
        "stems": tr.get("stemsrc") if tr.get("stemfeat") else None, "sechow": tr.get("sechow"), "autojob": tr.get("autojob"), "separador": bool(ST.separator_python()),
        "mode": tr["mode"], "conf": tr["conf"], "sections": tr.get("sections", []), "grid_offset": tr.get("grid_offset", 0.0),
    }


def do_analyze(progress, tr, mode, bpb):
    progress(0.1, "Lendo o áudio...")
    if "y" not in tr:
        tr["y"] = E.decode_mono(tr["src"])
        tr["logmel"], tr["on"], tr["bass"] = E.compute_features(tr["y"])
        tr["onm"] = E.tempo_signal(tr["on"], tr["bass"])
        tr["chroma"] = E.compute_chroma(tr["y"])
        tr["hr"] = E.hires_onset(tr["y"])
        tr["duration"] = len(tr["y"]) / E.SR
        tr["peaks"] = E.peaks(tr["y"], 6000)
        if not os.path.exists(tr["preview"]):
            progress(0.12, "Preparando para tocar...")
            E.preview_file(tr["src"], tr["preview"])
    total = tr["duration"]
    tr["downs"] = None
    tr["engine"] = "classico"
    nn = None
    if mode != "constant" and BN.available(HOME):
        try:
            progress(0.2, "Rede neural lendo as batidas...")
            if "net" not in tr:
                tr["net"] = BN.track(tr["y"], HOME)
            nn = E.beats_from_net(*tr["net"])
            if len(nn[0]) < 16:
                nn = None
        except Exception:
            traceback.print_exc()
            nn = None
    if nn:
        beats, downs = nn
        # tropeços curtos da rede (batida dobrada/perdida) estragam o mapa: conserta e reencaixa os "1"
        segs = E.segments_from_beats(beats)
        conf = 1.0
        if downs and len(downs) > 3:
            g = np.diff(downs)
            vals, cnt = np.unique(g, return_counts=True)
            bpb = int(min(12, max(2, vals[int(np.argmax(cnt))])))
        downs = E.regularize_downs(downs, len(beats), bpb) if downs else []
        tr["rawbeats"] = list(beats)       # batidas da rede como vieram (o Quantizar usa)
        tr["nnbeats"], tr["nndowns"] = list(beats), list(downs or [])    # o script do Reaper usa
        dg = E.dominant_grid(beats, downs, segs, bpb, total)
        if dg:       # um andamento domina a música: grade única nesse BPM do começo ao fim
            beats, downs, bpm_ = dg
            segs = [{"t": 0.0, "bpm": float(bpm_)}]
            tr["rawbeats"] = None
        else:        # andamento muda de verdade: clique FIXO em cada trecho (não segue a oscilação do ao vivo)
            dts = [beats[d] for d in downs if 0 <= d < len(beats)]
            beats, segs = E.sectional_grid(beats, segs, total)
            bt_a = np.array(beats)
            nd = sorted(set(int(np.argmin(np.abs(bt_a - t))) for t in dts))
            downs = E.uniform_downs(beats, nd, [s_["t"] for s_ in segs], bpb)
        tr["downs"] = downs or None
        tr["engine"] = "rede"
        down0 = downs[0] if downs and downs[0] < bpb else 0
    else:
        segs, conf = E.analyze_tempo(tr["onm"], total, mode, progress)
        if not segs:
            raise RuntimeError("Não consegui medir o andamento desta música (pouca batida detectável).")
        progress(0.9, "Montando a grade de batidas...")
        beats, down0 = E.build_grid(tr["onm"], segs, total, tr["bass"], tr["on"], bpb)
    # calibração fina: encaixa a grade nos ataques reais (corrige o "alguns centésimos à frente/atrás")
    progress(0.93, "Calibrando a grade...")
    off = E.fine_offset(tr["y"], beats, onset=tr["hr"])
    if tr["engine"] == "rede" and abs(off) > 0.05:
        off = 0.0       # a rede já posiciona bem; só aceita ajuste pequeno
    if abs(off) > 1e-6:
        beats = [b + off for b in beats]
        for sg in segs[1:]:
            sg["t"] = sg["t"] + off
    tr.update(segments=segs, beats=beats, mode=mode, bpb=bpb, conf=conf, grid_offset=off)
    tr["downbeat"] = down0
    if "stemfeat" not in tr:
        tr["stemfeat"] = None
        try:
            if ST.find_existing(tr["name"]):
                progress(0.95, "Usando os stems do Repertório...")
                get_stemfeat(tr, progress, allow_separate=False)
        except Exception:
            traceback.print_exc()
    progress(0.96, "Reconhecendo as seções da música...")
    tr["sections"] = compute_sections(tr, beats, bpb, tr["downbeat"], tr.get("downs"))
    tr["sechow"] = "stems" if tr.get("stemfeat") else None
    # letra sincronizada (rápido, pela internet); o Whisper só no botão
    try:
        progress(0.97, "Procurando a letra...")
        mk, how = lyric_markers(tr, progress, allow_whisper=False)
        if mk:
            dts = [beats[i] for i in get_downs(tr.get("downs"), beats, segs, tr["downbeat"], bpb)]
            st_secs = tr["sections"] if tr.get("stemfeat") else []
            tr["sections"] = E.merge_lyric_sections(mk, st_secs, dts, total)
            tr["sechow"] = how
    except Exception:
        traceback.print_exc()
    # letra + voz em segundo plano (separa a voz, Whisper se preciso): a música já pode ser usada
    if not tr.get("autojob") and (ST.separator_python() or tr.get("stemfeat")):
        tr["autojob"] = start_job(job_stems, {"id": tr["id"], "beats": tr["beats"], "bpb": tr["bpb"],
                                              "downbeat": tr["downbeat"], "downs": tr.get("downs"), "auto": True})
    return track_json(tr)


def get_downs(downs, beats, segs, k0, bpb):
    if downs:
        return [int(i) for i in downs if 0 <= int(i) < len(beats)]
    sf = E.seg_first_idx(beats, segs or [{"t": 0.0}])
    return E.down_indices(len(beats), sf, k0, bpb)


def compute_sections(tr, beats, bpb, down, dn=None):
    try:
        downs = [beats[i] for i in get_downs(dn, beats, tr.get("segments"), down, bpb)]
        if tr.get("stemfeat"):
            # com a voz separada: verso/refrão pelo canto, solos pelos instrumentos
            secs = E.stem_sections(tr["stemfeat"], downs, tr["duration"])
            if secs:
                return secs
        secs = E.auto_sections(tr["logmel"], tr["chroma"], downs, tr["duration"])
        # seção que começa perto de uma troca de andamento começa EXATAMENTE nela
        segs = tr.get("segments") or []
        if dn:      # com as batidas da rede os compassos já são os certos: não puxa seção para trocas
            segs = []
        if len(segs) > 1 and len(beats) > 1:
            barlen = (beats[min(len(beats) - 1, 8)] - beats[0]) / min(len(beats) - 1, 8) * bpb
            used = set()
            for sg in segs[1:]:
                tc = float(sg["t"])
                best, bd = None, 1e9
                for i, sc in enumerate(secs):
                    d = abs(sc["t"] - tc)
                    if i > 0 and d < bd and d <= 4 * barlen and i not in used:
                        best, bd = i, d
                if best is not None:
                    secs[best]["t"] = tc
                    used.add(best)
            secs.sort(key=lambda x: x["t"])
        # seção muito curta (< 6 compassos) não vira marcação do GPS
        if len(downs) > 8:
            barlen = (downs[-1] - downs[0]) / max(1, len(downs) - 1)
            keep = []
            for sc in sorted(secs, key=lambda x: x["t"]):
                if keep and sc["t"] - keep[-1]["t"] < 6 * barlen:
                    continue
                keep.append(sc)
            secs = keep
        return secs
    except Exception:
        traceback.print_exc()
        return []


def job_open(progress, path, name):
    tid = uuid.uuid4().hex[:10]
    d = os.path.join(CACHE, tid)
    os.makedirs(d, exist_ok=True)
    ext = os.path.splitext(path)[1] or ".bin"
    src = os.path.join(d, "src" + ext)
    if os.path.abspath(path) != os.path.abspath(src):
        shutil.move(path, src)
    tr = {"id": tid, "name": name, "src": src, "preview": os.path.join(d, "preview.wav")}
    TRACKS[tid] = tr
    return do_analyze(progress, tr, "variable", 4)


def ensure_ytdlp(progress):
    """devolve o comando do yt-dlp. Se não houver, baixa o programa pronto (sem pip) do GitHub."""
    import ssl
    import urllib.request
    win = sys.platform.startswith("win")
    bindir = os.path.join(HOME, "bin")
    os.makedirs(bindir, exist_ok=True)
    local = os.path.join(bindir, "yt-dlp.exe" if win else "yt-dlp")
    if os.path.isfile(local):
        return [local]
    w = shutil.which("yt-dlp")
    if w:
        return [w]
    asset = {"darwin": "yt-dlp_macos"}.get(sys.platform, "yt-dlp.exe" if win else "yt-dlp")
    url = "https://github.com/yt-dlp/yt-dlp/releases/latest/download/" + asset
    progress(0.03, "Baixando o componente do YouTube (só na primeira vez)...")
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    tmp = local + ".part"
    try:
        with urllib.request.urlopen(url, context=ctx, timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        os.chmod(tmp, 0o755)
        os.replace(tmp, local)
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        if _has_module("yt_dlp"):
            return [sys.executable, "-m", "yt_dlp"]
        raise RuntimeError("Não consegui baixar o componente do YouTube (%s). Verifique a internet." % e)
    return [local]


def _dl(url, dest, progress=None, msg=None):
    import ssl
    import urllib.request
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    if progress and msg:
        progress(0.03, msg)
    tmp = dest + ".part"
    with urllib.request.urlopen(url, context=ctx, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    os.replace(tmp, dest)


def ensure_deno(progress):
    """O YouTube hoje exige um motor de JavaScript para o yt-dlp resolver os desafios do site.
    Baixa o Deno (programa pronto, oficial) uma vez para ~/AuroraBeat/bin. Devolve a pasta ou None."""
    import platform
    import zipfile
    bindir = os.path.join(HOME, "bin")
    os.makedirs(bindir, exist_ok=True)
    win = sys.platform.startswith("win")
    exe = os.path.join(bindir, "deno.exe" if win else "deno")

    def works():
        try:
            return subprocess.run([exe, "--version"], capture_output=True, timeout=30).returncode == 0
        except Exception:
            return False
    if os.path.isfile(exe) and works():
        return bindir
    if shutil.which("deno") or shutil.which("node") or shutil.which("bun"):
        return bindir
    arm = platform.machine().lower() in ("arm64", "aarch64")
    if sys.platform == "darwin":
        asset = "deno-aarch64-apple-darwin.zip" if arm else "deno-x86_64-apple-darwin.zip"
    elif win:
        asset = "deno-x86_64-pc-windows-msvc.zip"
    else:
        asset = "deno-aarch64-unknown-linux-gnu.zip" if arm else "deno-x86_64-unknown-linux-gnu.zip"
    z = os.path.join(bindir, asset)
    try:
        _dl("https://github.com/denoland/deno/releases/latest/download/" + asset, z, progress,
            "Baixando o motor JavaScript do YouTube (só na primeira vez)...")
        with zipfile.ZipFile(z) as zf:
            name = [n for n in zf.namelist() if os.path.basename(n).startswith("deno")][0]
            with zf.open(name) as src, open(exe, "wb") as dst:
                shutil.copyfileobj(src, dst)
        os.chmod(exe, 0o755)
    except Exception:
        traceback.print_exc()
    finally:
        if os.path.exists(z):
            os.remove(z)
    return bindir if works() else None


def job_youtube(progress, url):
    cmd_base = ensure_ytdlp(progress)
    env = dict(os.environ)
    jsdir = ensure_deno(progress)
    if jsdir:
        env["PATH"] = jsdir + os.pathsep + env.get("PATH", "")
    # atualiza o yt-dlp no máximo 1 vez por dia (o YouTube muda toda hora)
    mark = os.path.join(HOME, "bin", ".ytdlp-atualizado")
    try:
        if not os.path.exists(mark) or time.time() - os.path.getmtime(mark) > 86400:
            progress(0.04, "Atualizando o componente do YouTube...")
            subprocess.run(cmd_base + ["-U"], capture_output=True, timeout=120, env=env)
            open(mark, "w").close()
    except Exception:
        pass
    tmp = os.path.join(CACHE, "dl_" + uuid.uuid4().hex[:8])
    os.makedirs(tmp, exist_ok=True)
    progress(0.05, "Baixando o áudio do YouTube...")
    base = ["-x", "--audio-format", "wav", "--no-playlist", "--newline", "--ffmpeg-location",
            E.ffmpeg_path(), "-o", os.path.join(tmp, "%(title)s.%(ext)s")]
    # o YouTube muda sempre: tenta o jeito normal, depois atualiza o yt-dlp e tenta outros clientes
    tentativas = [[], ["__update__"], ["--extractor-args", "youtube:player_client=ios,tv"],
                  ["--extractor-args", "youtube:player_client=android,web_safari", "-f", "bestaudio/best"]]
    tail = []
    errs = []
    files = []
    ok = False
    for ti, extra in enumerate(tentativas):
        if extra == ["__update__"]:
            progress(0.06, "Atualizando o componente do YouTube...")
            try:
                subprocess.run(cmd_base + ["-U"], capture_output=True, timeout=120, env=env)
            except Exception:
                pass
            extra = []
        elif ti:
            progress(0.06, "Tentando outro jeito de baixar...")
        for f0 in os.listdir(tmp):
            os.remove(os.path.join(tmp, f0))
        cmd = cmd_base + base + extra + [url]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        tail = []
        for line in p.stdout:
            line = line.strip()
            if line:
                tail = (tail + [line])[-5:]
                if "ERROR" in line:
                    errs.append(line)
            m = re.search(r"(\d+(?:\.\d+)?)%", line)
            if m:
                progress(0.05 + 0.35 * float(m.group(1)) / 100, "Baixando o áudio do YouTube... %s%%" % m.group(1))
        p.wait()
        files = [f for f in os.listdir(tmp) if f.lower().endswith((".wav", ".m4a", ".mp3", ".opus", ".webm"))]
        if p.returncode == 0 and files:
            ok = True
            break
    if not ok:
        detail = " | ".join((errs[-2:] if errs else tail[-3:]))
        if not jsdir:
            detail += " | (motor JavaScript não instalado)"
        raise RuntimeError("Não consegui baixar o vídeo. Detalhe: " + detail[:600])
    f = files[0]
    name = os.path.splitext(f)[0]
    res = job_open(lambda pr, msg=None: progress(0.4 + 0.6 * pr, msg), os.path.join(tmp, f), name)
    shutil.rmtree(tmp, ignore_errors=True)
    return res


def get_stemfeat(tr, progress, allow_separate=True, force=False):
    """stems desta música: do Repertório (prontos) ou separados agora (Separador de Stems). Guarda a voz."""
    if tr.get("stemfeat") and not force:
        return tr["stemfeat"]
    folder = ST.find_existing(tr["name"])
    if folder and not force:
        st = ST.from_folder(folder, progress)
        f = ST.features(st)
        f["lag"] = ST.align_lag(tr["y"], f)
        tr["stemsrc"] = os.path.basename(folder)
    else:
        if not allow_separate:
            return None
        if not ST.separator_python():
            raise RuntimeError("Para separar a voz, instale o Separador de Stems (~/SeparadorStems).")
        npz = os.path.join(tdir(tr), "stems.npz")
        if os.path.exists(npz):
            d = np.load(npz)
            st = {k: d[k].astype(np.float32) for k in ST.STEMS if k in d.files}
        else:
            progress(0.03, "Separando voz e instrumentos (uns minutos)...")
            st = ST.separate(tr["src"], npz, progress)
        progress(0.6, "Medindo voz e instrumentos...")
        f = ST.features(st)
        tr["stemsrc"] = "separado agora"
    tr["stemvoc"] = st.get("vocals")
    tr["stemfeat"] = f
    return f


def tdir(tr):
    d = os.path.join(CACHE, tr["id"])
    os.makedirs(d, exist_ok=True)
    return d


def find_lyrics(tr):
    p = os.path.join(tdir(tr), "letra.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    try:
        r = LY.search(tr["name"], tr["duration"])
    except Exception:
        traceback.print_exc()
        return None            # sem internet agora: não guarda, tenta de novo da próxima vez
    try:
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(r, fh, ensure_ascii=False)
    except Exception:
        pass
    return r


def lyric_markers(tr, progress, allow_whisper):
    """[(segundos, rótulo)] dos trechos cantados + como foi feito"""
    f = tr.get("stemfeat")
    lag = int(f["lag"]) if f else 0
    lr = find_lyrics(tr)
    stz, names = [], []
    if lr and lr.get("syncedLyrics"):
        lines = LY.parse_lrc(lr["syncedLyrics"])
        stz, names = LY.sections_from_lines(lines)
        gaps = LY.gaps_from_lrc(lines)

        def mk(sc, off):
            ev = [(s["start"] * sc + off, nm) for s, nm in zip(stz, names)] + [(t * sc + off, nm) for t, nm in gaps]
            return sorted(ev)
        if stz and f:
            sc, off, q = LY.align_lrc(stz, LY.vocal_activity(f["env"]["vocals"]), lag_frames=-lag)
            if q >= 0.35:
                return mk(sc, off), "letra sincronizada (%s, encaixe %.0f%%)" % (lr.get("trackName", ""), 100 * q)
        elif stz:
            diff = tr["duration"] - float(lr.get("duration") or 0)
            if abs(diff) < 3:
                return mk(1.0, 0.0), "letra sincronizada (sem stems)"
            if 3 <= diff <= 30:     # vídeo com vinheta/contagem antes: a letra começa mais tarde
                return mk(1.0, diff), "letra sincronizada (sem stems, encaixe aproximado — confira)"
    elif lr and lr.get("plainLyrics"):
        stz, names = LY.sections_from_lines([(float(i), x.strip()) for i, x in enumerate(lr["plainLyrics"].splitlines())])
    if not allow_whisper:
        return None, None
    # Whisper ouve a voz (separada, se houver) e diz quando cada trecho é cantado
    libdir = os.path.join(HOME, "pylib")
    sep = ST.separator_python()
    uv = os.path.join(ST.SEP_HOME, ".runtime", "bin", "uv")
    LY.install_whisper(sep, uv, libdir, progress)
    jp = os.path.join(tdir(tr), "whisper.json")
    if os.path.exists(jp):
        with open(jp, encoding="utf-8") as fh:
            segs = json.load(fh)
    else:
        voc = tr.get("stemvoc")
        y = voc if voc is not None else tr["y"]
        n16 = int(len(y) * 16000 / E.SR)
        y16 = np.interp(np.arange(n16) * (E.SR / 16000.0), np.arange(len(y)), y).astype(np.float32)
        y16 = y16 / (np.abs(y16).max() + 1e-9) * 0.9
        wp = os.path.join(tdir(tr), "voz16k.wav")
        import wave
        with wave.open(wp, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes((y16 * 32767).astype(np.int16).tobytes())
        # só onde há voz (com 1 s de folga): bem menos áudio para o Whisper ouvir
        rngs = []
        if voc is not None:
            fps = float(ST.ENV_FPS)
            act = (LY.vocal_activity(ST._env(voc)) > 0.5).astype(float)
            act = np.convolve(act, np.ones(int(2 * fps) + 1), mode="same") > 0      # folga de 1 s
            edges = np.flatnonzero(np.diff(np.concatenate([[0], act.astype(int), [0]])))
            rngs = [[float(a_ / fps), float(b_ / fps)] for a_, b_ in zip(edges[0::2], edges[1::2])]
        rp = os.path.join(tdir(tr), "voz_trechos.json")
        with open(rp, "w") as fh:
            json.dump(rngs, fh)
        progress(0.62, "Whisper ouvindo a letra...")
        segs = LY.transcribe(sep, libdir, wp, jp, "base",
                             lambda p, m=None: progress(0.62 + 0.33 * p, "Whisper ouvindo a letra... %d%%" % (100 * p)))
    # tempos do Whisper estão no tempo da voz separada; voz do Repertório pode estar deslocada
    # voz do Repertório: tempo da voz = tempo do áudio - lag  ->  tempo do áudio = tempo da voz + lag
    shift = (lag / ST.ENV_FPS) if (f and voc_from_repertorio(tr)) else 0.0
    for s_ in segs:
        s_["start"] = s_["start"] + shift
    mk = LY.label_whisper(segs, stz or None, names or None)
    how = "Whisper + letra (%s)" % lr.get("trackName", "") if (lr and stz) else "Whisper (sem letra na internet)"
    return mk, how


def voc_from_repertorio(tr):
    return tr.get("stemvoc") is not None and tr.get("stemsrc") not in (None, "separado agora")


def job_stems(progress, body):
    tr = TRACKS[body["id"]]
    stem_err = None
    try:
        f = get_stemfeat(tr, progress, allow_separate=True, force=bool(body.get("force")))
    except Exception as e:  # sem stems ainda dá pra usar a letra
        traceback.print_exc()
        f, stem_err = None, str(e)[:120]
    beats = [float(b) for b in body["beats"]]
    bpb = int(body["bpb"])
    downs = [beats[i] for i in get_downs(body.get("downs"), beats, tr.get("segments"), int(body["downbeat"]), bpb)]
    stem_secs = E.stem_sections(f, downs, tr["duration"]) if f else []
    progress(0.6, "Procurando a letra...")
    how = "stems"
    try:
        mk, how2 = lyric_markers(tr, progress, allow_whisper=True)
    except Exception as e:
        traceback.print_exc()
        mk, how2 = None, None
        how = "stems (letra/Whisper falhou: %s)" % str(e)[:120]
    if mk:
        secs = E.merge_lyric_sections(mk, stem_secs, downs, tr["duration"])
        how = how2 + (" + stems" if f else "")
    else:
        secs = stem_secs
    if not secs and stem_err:
        raise RuntimeError("stems: " + stem_err)
    if stem_err:
        how += " (stems falharam)"
    if secs:
        tr["sections"] = secs
        tr["sechow"] = how
    return {"sections": secs, "how": how, "src": tr.get("stemsrc")}


def job_reanalyze(progress, tid, mode, bpb):
    return do_analyze(progress, TRACKS[tid], mode, bpb)


# ------------------------------------------------------------------ exportar
def job_export(progress, body):
    tr = TRACKS[body["id"]]
    beats = [float(b) for b in body["beats"]]
    segs = body["segments"]
    bpb = int(body["bpb"])
    dbo = int(body["downbeat"])
    sections = body.get("sections", [])
    fixed = body.get("mode") == "fixed"
    quant = body.get("mode") == "quantize"
    target = float(body.get("target_bpm") or 0) if fixed else 0.0
    want = body.get("want", {})
    marks_mode = body.get("marks", "none")  # bar | beat | none
    name = safe_name(tr["name"])
    odir = os.path.join(EXPORTS, name)
    os.makedirs(odir, exist_ok=True)
    suffix = (" - %g BPM" % round(target, 2)) if fixed else (" - quantizado" if quant else " - BPM original")
    files = []

    # mapa de tempo = os trechos de andamento (já limpos na análise); um marcador só quando o andamento muda
    qtargets = None
    if quant and body.get("downs"):
        # elástico: compassos regulares; cada compasso medido nas batidas ORIGINAIS da rede e puxado para a grade
        raw = tr.get("rawbeats")
        mb = raw if (raw and len(raw) == len(beats)) else beats
        body["downs"] = E.uniform_downs(beats, body["downs"], [float(s_["t"]) for s_ in sorted(body["segments"], key=lambda z: z["t"])], bpb)
        dn0 = get_downs(body["downs"], beats, body["segments"], 0, bpb)
        bt_ = E.bar_tempos(mb, dn0, bpb, smooth=False)    # andamento real de cada compasso: o elástico precisa dele
        beats = [float(x) for x in mb]
        segs = [{"t": (0.0 if i == 0 else beats[d]), "bpm": bpm} for i, (d, L, bpm) in enumerate(bt_)]
    if quant:
        # quantizar: cada trecho vai para o BPM redondo da sua média; cada compasso é esticado para cair na grade
        raw = sorted((float(s["t"]), float(s["bpm"])) for s in body["segments"])
        def _round_at(t):
            cur = raw[0][1]
            for t0_, b_ in raw:
                if t0_ <= t + 0.05:
                    cur = b_
            return float(E.round_bpm(cur))
        qtargets = [_round_at(0.0 if i == 0 else float(s["t"])) for i, s in enumerate(segs)]
    seg_bpm = [float(s["bpm"]) for s in segs]
    if quant:
        # compasso com andamento absurdo = batida errada da rede: não estica (evita estragar o áudio)
        seg_bpm = [qt if abs(bp / qt - 1) > 0.12 else bp for bp, qt in zip(seg_bpm, qtargets)]
    sr = 44100
    # cada trecho começa exatamente numa batida
    bt = np.array(beats)
    seg_first_beat = [int(np.argmin(np.abs(bt - float(s["t"])))) for s in segs]
    seg_t = [0.0] + [float(beats[k]) for k in seg_first_beat[1:]]

    # linha do tempo de saída
    if quant:
        tl, total_out, audio = E.export_audio(tr["src"], seg_t, seg_bpm, 0.0, None, progress, sr, targets=qtargets)
    elif fixed:
        tl, total_out, audio = E.export_audio(tr["src"], seg_t, seg_bpm, target, None, progress, sr)
    else:
        tl = E.Timeline([0.0, tr["duration"]], [0.0, tr["duration"]])
        total_out = tr["duration"]
        audio = None
    beat_out = [tl(b) for b in beats]

    # antes do primeiro compasso cheio: silêncio para a 1ª batida forte cair no início de um compasso
    _dn = get_downs(body.get("downs"), beats, segs, dbo % bpb, bpb)
    k0 = (_dn[0] if _dn else dbo) % bpb
    P1 = (beat_out[1] - beat_out[0]) if len(beat_out) > 1 else 60.0 / seg_bpm[0]
    B0 = 2 * bpb - k0          # pré-roll: 2 compassos (fala + contagem) antes da música
    while B0 * P1 < beat_out[0] - 1e-6:
        B0 += bpb
    lead = B0 * P1 - beat_out[0]
    if lead < 0:
        lead = 0.0
    total_out_l = total_out + lead

    # compassos: cada troca de andamento abre um compasso novo
    didx = get_downs(body.get("downs"), beats, segs, k0, bpb)
    bar_len = [(didx[i + 1] if i + 1 < len(didx) else len(beats)) - d for i, d in enumerate(didx)]
    down_of = {}
    for bi_, d in enumerate(didx):
        for j in range(d, d + bar_len[bi_]):
            down_of[j] = (bi_, d)
    # eventos de tempo (em batidas da DAW) e fórmulas de compasso
    timesigs = [(0.0, bpb)]
    last_n = bpb
    for bi_, d in enumerate(didx):
        if bar_len[bi_] != last_n:
            timesigs.append((float(B0 + d), bar_len[bi_]))
            last_n = bar_len[bi_]
    if quant:
        tempo_events = [(0.0, qtargets[0])]
        for si in range(1, len(segs)):
            if qtargets[si] != tempo_events[-1][1]:
                tempo_events.append((float(B0 + seg_first_beat[si]), qtargets[si]))
    elif fixed:
        tempo_events = [(0.0, target)]
    else:
        tempo_events = [(0.0, round(seg_bpm[0], 3))]
        for si in range(1, len(segs)):
            if abs(seg_bpm[si] - tempo_events[-1][1]) >= 0.005:
                tempo_events.append((float(B0 + seg_first_beat[si]), round(seg_bpm[si], 3)))

    # marcações
    marks = []
    bar0 = (B0 + (didx[0] if didx else 0)) // bpb
    if marks_mode in ("bar", "beat"):
        for j in range(len(beats)):
            if j not in down_of:
                continue
            bi_, d = down_of[j]
            n = j - d
            if marks_mode == "bar" and n != 0:
                continue
            bar_no = bi_ + 1 + bar0
            marks.append((float(B0 + j), str(bar_no) if marks_mode == "bar" else "%d.%d" % (bar_no, n + 1)))
    sec_beats = []
    for s in sections:
        j = int(np.argmin(np.abs(np.array(beats) - float(s["t"]))))
        sec_beats.append((j, s["name"]))
        marks.append((float(B0 + j), s["name"]))
    marks.sort(key=lambda m: m[0])

    if want.get("audio"):
        progress(0.75, "Gravando o áudio...")
        if audio is None:
            audio = E.decode_stereo(tr["src"], sr)
        pad = np.zeros((int(round(lead * sr)), 2), dtype=np.float32)
        p = os.path.join(odir, name + suffix + ".wav")
        E._write_wav24(p, np.concatenate([pad, audio]), sr)
        files.append(p)
    if want.get("midi"):
        progress(0.85, "Gravando o MIDI...")
        p = os.path.join(odir, name + suffix + " - mapa de tempo.mid")
        total_beats = B0 + len(beats) + 4
        E.write_midi(p, tempo_events, bpb, marks, total_beats=total_beats, timesigs=timesigs)
        files.append(p)
    beats_final = [b + lead for b in beat_out]
    # pré-roll: batidas "virtuais" antes da 1ª batida, no andamento do começo (2 compassos)
    pre_t = [beats_final[0] - m * P1 for m in range(B0, 0, -1)] if beats_final else []
    ext = pre_t + beats_final
    down_ext = list(range(B0 + (didx[0] if didx else 0) - bpb, -1, -bpb))[::-1] + [B0 + d for d in didx]
    dset = set(down_ext)
    is_down = [j in dset for j in range(len(ext))]
    if want.get("gps"):
        progress(0.9, "Gerando o guia de voz (GPS)...")
        p = os.path.join(odir, name + suffix + " - GPS guia.wav")
        secs = [(B0 + j, n) for j, n in sec_beats]
        # a música começa com a 1ª seção: o nome dela é falado no pré-roll
        if not secs or secs[0][0] > (down_ext[len(down_ext) - len(didx)] if didx else 0) + bpb:
            secs.insert(0, (B0 + (didx[0] if didx else 0), "Início"))
        first_music = B0 + (didx[0] if didx else 0)
        cj = {secs[0][0]} if secs and secs[0][0] <= first_music + bpb else set()
        E.make_gps(p, total_out_l, ext, down_ext, bpb, secs, sr, count_js=cj)
        gps_info = "GPS: %d seções com voz" % len(secs)
        if E.TTS_FAILED:
            gps_info += " — ATENÇÃO: a voz do sistema falhou (%s); saíram bipes" % ", ".join(sorted(E.TTS_FAILED)[:3])
        files.append(p)
    if want.get("click"):
        progress(0.95, "Gerando o click...")
        p = os.path.join(odir, name + suffix + " - click.wav")
        E.make_click(p, total_out_l, ext, is_down, sr)
        files.append(p)
    return {"gps": locals().get("gps_info"), "folder": odir, "files": [{"name": os.path.basename(f), "url": "/out/" + quote(name) + "/" + quote(os.path.basename(f))} for f in files],
            "lead": lead}


# ------------------------------------------------------------------ HTTP
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _file(self, path, ctype=None):
        if not os.path.isfile(path):
            return self._json({"error": "arquivo não encontrado"}, 404)
        size = os.path.getsize(path)
        ctype = ctype or mimetypes.guess_type(path)[0] or "application/octet-stream"
        rng = self.headers.get("Range")
        start, end, code = 0, size - 1, 200
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)", rng)
            if m:
                if m.group(1):
                    start = int(m.group(1))
                if m.group(2):
                    end = min(int(m.group(2)), size - 1)
                code = 206
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store, max-age=0")     # a janela do app nunca usa página velha
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if code == 206:
            self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 16, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except Exception:
                    break
                left -= len(chunk)

    def do_GET(self):
        u = urlparse(self.path)
        p = unquote(u.path)
        if p in ("/", "/index.html"):
            return self._file(os.path.join(HERE, "static", "index.html"), "text/html; charset=utf-8")
        if p.startswith("/api/job/"):
            j = JOBS.get(p.split("/")[-1])
            if not j:
                return self._json({"error": "job"}, 404)
            return self._json(j)
        if p.startswith("/api/audio/"):
            tr = TRACKS.get(p.split("/")[-1])
            if not tr:
                return self._json({"error": "faixa"}, 404)
            return self._file(tr["preview"], "audio/wav")
        if p.startswith("/out/"):
            parts = p.split("/")
            return self._file(os.path.join(EXPORTS, safe_name(parts[2]), os.path.basename(parts[3])))
        if p == "/api/tts":
            txt = (parse_qs(u.query).get("text", [""])[0])[:60]
            clip = E.tts_clip(txt)
            import io
            import wave as _w
            bio = io.BytesIO()
            with _w.open(bio, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(44100)
                w.writeframes((np.clip(clip, -1, 1) * 32767).astype("<i2").tobytes())
            b = bio.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return
        if p == "/api/ping":
            return self._json({"ok": True, "ffmpeg": _ffmpeg_ok(), "ytdlp": True, "version": VERSION})
        return self._json({"error": "não encontrado"}, 404)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def do_POST(self):
        u = urlparse(self.path)
        p = u.path
        q = parse_qs(u.query)
        try:
            if p == "/api/open":
                name = q.get("name", ["musica"])[0]
                tmp = os.path.join(CACHE, "up_" + uuid.uuid4().hex[:8] + (os.path.splitext(name)[1] or ".bin"))
                with open(tmp, "wb") as f:
                    f.write(self._body())
                return self._json({"job": start_job(job_open, tmp, os.path.splitext(name)[0])})
            body = json.loads(self._body() or b"{}")
            if p == "/api/youtube":
                return self._json({"job": start_job(job_youtube, body["url"])})
            if p == "/api/reanalyze":
                return self._json({"job": start_job(job_reanalyze, body["id"], body["mode"], int(body["bpb"]))})
            if p == "/api/stems":
                return self._json({"job": start_job(job_stems, body)})
            if p == "/api/export":
                return self._json({"job": start_job(job_export, body)})
            if p == "/api/downbeat":
                tr = TRACKS[body["id"]]
                bts = [float(b) for b in body["beats"]]
                end = float(body["segments"][1]["t"]) if len(body.get("segments") or []) > 1 else 1e9
                bts = [b for b in bts if b < end - 1e-6]
                return self._json({"downbeat": int(E.pick_downbeat(bts, E._max3(tr["bass"]), tr["on"], int(body["bpb"])))})
            if p == "/api/regrid":
                tr = TRACKS[body["id"]]
                bpb = int(body["bpb"])
                segs = sorted([{"t": float(x["t"]), "bpm": float(x["bpm"])} for x in body["segments"]], key=lambda x: x["t"])
                segs[0]["t"] = 0.0
                total = tr["duration"]
                beats, down0 = E.build_grid(tr["onm"], segs, total, tr["bass"], tr["on"], bpb)
                off = E.fine_offset(tr["y"], beats, onset=tr["hr"])
                if abs(off) > 1e-6:
                    beats = [b + off for b in beats]
                    for sg in segs[1:]:
                        sg["t"] += off
                tr.update(segments=segs, beats=beats, bpb=bpb, downbeat=down0, grid_offset=off, downs=None, engine="classico")
                tr["sections"] = compute_sections(tr, beats, bpb, down0)
                return self._json(track_json(tr))
            if p == "/api/sections":
                tr = TRACKS[body["id"]]
                bpb = int(body["bpb"])
                tr["segments"] = [{"t": float(x["t"]), "bpm": float(x["bpm"])} for x in body["segments"]] if body.get("segments") else tr.get("segments")
                return self._json({"sections": compute_sections(tr, [float(b) for b in body["beats"]], bpb, int(body["downbeat"]), body.get("downs"))})
            if p == "/api/reveal":
                folder = body.get("folder") or EXPORTS
                folder = os.path.abspath(folder)
                if not folder.startswith(os.path.abspath(HOME)):
                    return self._json({"error": "pasta inválida"}, 400)
                if sys.platform == "darwin":
                    subprocess.Popen(["open", folder])
                elif sys.platform.startswith("win"):
                    os.startfile(folder)  # noqa
                else:
                    subprocess.Popen(["xdg-open", folder])
                return self._json({"ok": True})
            if p == "/api/quit":
                self._json({"ok": True})
                threading.Timer(0.3, lambda: os._exit(0)).start()
                return
            if p == "/api/suggest":
                tr = TRACKS[body["id"]]
                beats = [float(b) for b in body["beats"]]
                bpb, dbo = int(body["bpb"]), int(body["downbeat"]) % int(body["bpb"])
                segl = [{"t": float(x["t"])} for x in body["segments"]] if body.get("segments") else [{"t": 0.0}]
                downs = [beats[i] for i in get_downs(body.get("downs"), beats, segl, dbo, bpb)]
                res = E.suggest_similar(tr["logmel"], downs, tr["duration"], float(body["anchor"]), int(body.get("bars", 4)), float(body.get("thr", 0.9)))
                return self._json({"times": res})
        except Exception as e:  # noqa
            traceback.print_exc()
            return self._json({"error": str(e)}, 500)
        return self._json({"error": "não encontrado"}, 404)


def _ffmpeg_ok():
    try:
        E.ffmpeg_path()
        return True
    except Exception:
        return False


def _has_module(m):
    try:
        __import__(m)
        return True
    except Exception:
        return False


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    url = "http://127.0.0.1:%d" % PORT
    print("AuroraBeat rodando em", url, "(Ctrl+C para sair)")
    if not os.environ.get("AURORABEAT_NOBROWSER"):
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
