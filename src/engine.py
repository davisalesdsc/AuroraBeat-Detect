"""AuroraBeat - motor de análise e exportação.

Só depende de numpy e do ffmpeg instalado no computador.
  1) decodifica o áudio
  2) mede o BPM em janelas e acha onde o andamento muda
  3) monta a grade de batidas (com compasso e tempo forte)
  4) exporta: áudio em BPM fixo, MIDI com mapa de tempo + marcações,
     guia de voz (GPS) e click
"""
import math
import os
import platform
import shutil
import subprocess
import tempfile
import wave

import numpy as np

SR = 22050          # taxa usada na análise
HOP = 256
NFFT = 1024
FPS = SR / HOP
FRAME_T0 = 0.0415   # o fluxo aparece quando a janela (1024 amostras) alcança o ataque
BPM_LO, BPM_HI = 70.0, 190.0
WIN, WHOP = 12.0, 3.0
MIN_DIFF = 0.012


def ffmpeg_path():
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:  # ffmpeg embutido (pip install imageio-ffmpeg): não precisa de Homebrew
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    raise RuntimeError("ffmpeg não encontrado. Rode: python3 -m pip install imageio-ffmpeg")


def _run_ffmpeg_pcm(args, sr, ch):
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin"] + args + ["-f", "f32le", "-ac", str(ch), "-ar", str(sr), "-"]
    out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if out.returncode != 0:
        raise RuntimeError("ffmpeg: " + out.stderr.decode("utf-8", "ignore")[-300:])
    a = np.frombuffer(out.stdout, dtype=np.float32)
    return a.reshape(-1, ch) if ch > 1 else a


def decode_mono(path, sr=SR):
    return _run_ffmpeg_pcm(["-i", path], sr, 1).copy()


def decode_stereo(path, sr=44100):
    return _run_ffmpeg_pcm(["-i", path], sr, 2).copy()


# ---------------------------------------------------------------- características
def _band_matrix(nbins, sr, nfft, nb=24, fmin=40.0, fmax=9000.0):
    edges = np.geomspace(fmin, fmax, nb + 1)
    freqs = np.arange(nbins) * sr / nfft
    m = np.zeros((nb, nbins), dtype=np.float32)
    for b in range(nb):
        sel = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if sel.any():
            m[b, sel] = 1.0 / sel.sum()
    return m, edges


def compute_features(y):
    """devolve (logmel[frames,24], onset[frames], bass_onset[frames])"""
    n = 1 + max(0, (len(y) - NFFT)) // HOP
    win = np.hanning(NFFT).astype(np.float32)
    bm, edges = _band_matrix(NFFT // 2 + 1, SR, NFFT)
    logmel = np.empty((n, 24), dtype=np.float32)
    CH = 2048
    for s in range(0, n, CH):
        e = min(n, s + CH)
        idx = (np.arange(s, e)[:, None] * HOP) + np.arange(NFFT)[None, :]
        fr = y[idx] * win
        mag = np.abs(np.fft.rfft(fr, axis=1)).astype(np.float32)
        logmel[s:e] = np.log1p(30.0 * (mag @ bm.T))
    d = np.diff(logmel, axis=0, prepend=logmel[:1])
    d[d < 0] = 0
    on = d.sum(axis=1)
    bass_bands = [b for b in range(24) if edges[b + 1] <= 160]
    bass = d[:, bass_bands].sum(axis=1) if bass_bands else on.copy()

    def norm(x):
        k = int(0.6 * FPS)
        ker = np.ones(k) / k
        loc = np.convolve(x, ker, mode="same")
        x = np.clip(x - loc, 0, None)
        s = x.std()
        return (x / s).astype(np.float32) if s > 1e-9 else x.astype(np.float32)

    return logmel, norm(on), norm(bass)


def _max3(x):
    a = np.maximum(x, np.roll(x, 1))
    return np.maximum(a, np.roll(x, -1))


# ---------------------------------------------------------------- pente de batidas
def comb(onm, a, b, P, nph=24):
    """melhor média de novidade numa grade de período P (s) em [a,b]; devolve (score, fase)"""
    n = len(onm)
    a = max(0.0, a)
    if b - a < 2 * P:
        return 0.0, a
    ks = np.arange(0, int((b - a) / P) + 1)
    ph = a + P * np.arange(nph) / nph
    t = ph[:, None] + P * ks[None, :]
    valid = t < b
    idx = np.clip(np.round((t - FRAME_T0) * FPS).astype(int), 0, n - 1)
    vals = onm[idx] * valid
    cnt = valid.sum(axis=1)
    sc = vals.sum(axis=1) / np.maximum(cnt, 1)
    k = int(np.argmax(sc))
    return float(sc[k]), float(ph[k])


def refine_bpm(onm, a, b, bpm, span=1.5, step=0.02):
    best, bb = -1.0, bpm
    for x in np.arange(bpm - span, bpm + span + 1e-9, step):
        if x <= 20:
            continue
        s, _ = comb(onm, a, b, 60.0 / x)
        if s > best:
            best, bb = s, float(x)
    return bb


def acf_bpm(on):
    """BPM aproximado (autocorrelação com preferência por tempos comuns) + confiança"""
    x = on - on.mean()
    n = len(x)
    if n < 200 or x.std() < 1e-9:
        return None, 0.0
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / (ac[0] + 1e-12)
    bpms = np.arange(BPM_LO, BPM_HI, 0.25)
    lags = FPS * 60.0 / bpms

    def at(l):
        l = np.asarray(l)
        i = np.clip(np.floor(l).astype(int), 0, n - 2)
        fr = l - i
        return ac[i] * (1 - fr) + ac[np.minimum(i + 1, n - 1)] * fr

    score = at(lags) + 0.5 * at(2 * lags) * (2 * lags < n - 2) + 0.25 * at(4 * lags) * (4 * lags < n - 2)
    prior = np.exp(-0.5 * (np.log2(bpms / 118.0) / 1.0) ** 2)
    s = score * (0.55 + 0.45 * prior)
    k = int(np.argmax(s))
    conf = float(max(0.0, min(1.0, at(lags[k]))))
    return float(bpms[k]), conf


_SCAN = np.arange(75.0, 165.01, 0.5)


def window_bpm(onm, a, b):
    """andamento de uma janela: pente de batidas (ataques + graves) em 75..165 BPM"""
    if b - a < 6:
        return None, 0.0
    sc = np.array([comb(onm, a, b, 60.0 / x, 16)[0] for x in _SCAN])
    k = int(np.argmax(sc))
    best = float(sc[k])
    med = float(np.median(sc)) + 1e-9
    if best <= 0:
        return None, 0.0
    bpm = refine_bpm(onm, a, b, float(_SCAN[k]), span=0.6, step=0.05)
    conf = float(max(0.0, min(1.0, (best / med - 1.0) / 1.5)))
    return bpm, conf


def tempo_signal(on, bass):
    """sinal usado para medir andamento e fase: ataques + graves, cada um normalizado"""
    o, b = _max3(on), _max3(bass)
    return o / (o.mean() + 1e-9) + b / (b.mean() + 1e-9)


# ---------------------------------------------------------------- andamentos
def _median(v):
    return float(np.median(v)) if len(v) else None


def refine_change(onm, total, lo, hi, bpm_old, bpm_new, old_from=0.0, new_to=None):
    """Onde o andamento troca. Ajusta a grade antiga (logo antes) e a nova (logo depois), a
    cada passo mais perto da troca, e escolhe a batida da grade nova em que ela passa a
    bater melhor que a antiga."""
    new_to = total if new_to is None else new_to
    c = min(max(0.5 * (lo + hi) + 4.0, lo), hi)
    mu = float(onm[int(lo * FPS):int(hi * FPS) + 1].mean()) if hi > lo else 1.0

    def val(t):
        i = int(round((t - FRAME_T0) * FPS))
        return float(onm[min(max(i, 0), len(onm) - 1)]) - mu

    for it in range(4):
        ao, bo = max(old_from, c - 16.0), c - 1.0
        an, bn = c + 1.0, min(new_to, c + 16.0)
        if bo - ao < 5.0 or bn - an < 5.0:
            break
        bo_ = refine_bpm(onm, ao, bo, bpm_old, span=0.4, step=0.02)
        bn_ = refine_bpm(onm, an, bn, bpm_new, span=0.4, step=0.02)
        Po, Pn = 60.0 / bo_, 60.0 / bn_
        _, pho = comb(onm, ao, bo, Po, 48)
        _, phn = comb(onm, an, bn, Pn, 48)
        w0, w1 = c - 9.0, c + 9.0
        old_t = np.arange(pho + math.ceil((w0 - pho) / Po) * Po, w1, Po)
        new_t = np.arange(phn + math.ceil((w0 - phn) / Pn) * Pn, w1 + Pn, Pn)
        ov = np.array([val(t) for t in old_t])
        nv = np.array([val(t) for t in new_t])
        best, bc = -1e18, c
        for j, t in enumerate(new_t):
            if t < c - 8.0 or t > c + 8.0:
                continue
            sc = float(ov[old_t < t - 0.3 * Po].sum() + nv[j:].sum())
            if sc > best:
                best, bc = sc, float(t)
        # trecho quase mudo logo antes do ponto achado (parada/respiro): a troca acontece logo
        # depois da última batida antiga com som, não no fim do silêncio
        strong = old_t[(old_t < bc) & (ov + mu >= 2.0 * mu)]
        if len(strong) and bc - strong[-1] > 1.5:
            after = new_t[new_t > strong[-1] + 0.1]
            if len(after):
                bc = float(after[0])
        if abs(bc - c) < 0.02:
            c = bc
            break
        c = bc
    return max(0.0, c)


def analyze_tempo(onm, total, mode="variable", progress=None):
    """devolve (segmentos[{t,bpm}], confiança)"""
    wins = []
    nwin = max(0, int((total - WIN) // WHOP) + 1)
    for w in range(nwin):
        s = w * WHOP
        bpm, conf = window_bpm(onm, s, s + WIN)
        wins.append({"s": s, "bpm": bpm, "conf": conf})
        if progress:
            progress(0.15 + 0.7 * (w + 1) / max(nwin, 1), "Medindo o andamento...")
    v = [w for w in wins if w["bpm"] and w["conf"] >= 0.08]
    if len(v) < 1:
        if total >= 8:
            bpm, conf = window_bpm(onm, 0, total)
            if bpm:
                return [{"t": 0.0, "bpm": refine_bpm(onm, 0, total, bpm)}], conf
        return None, 0.0
    # referência: mediana ponderada
    ws = sorted(v, key=lambda w: w["bpm"])
    wsum = sum(w["conf"] for w in ws)
    acc, ref = 0.0, ws[0]["bpm"]
    for w in ws:
        acc += w["conf"]
        if acc >= wsum / 2:
            ref = w["bpm"]
            break
    for w in v:  # erros de oitava
        best, bd = w["bpm"], abs(math.log(w["bpm"] / ref))
        for f in (2.0, 0.5):
            d = abs(math.log(w["bpm"] * f / ref))
            if d < bd - 0.05:
                best, bd = w["bpm"] * f, d
        while best > 165.0:      # acima de ~165 é quase sempre o dobro do pulso
            best /= 2.0
        w["bpm"] = best
    confs = [w["conf"] for w in v]
    conf = float(np.median(confs))

    if mode == "constant" or len(v) < 5:
        bpm = refine_bpm(onm, 0, total, ref, span=2.0, step=0.02)
        return [{"t": 0.0, "bpm": bpm}], conf

    def differ(x, y):
        return abs(x - y) / y >= MIN_DIFF

    def close(x, y):
        return abs(x - y) / y < 0.01

    starts = [0]
    i = 1
    while i <= len(v) - 3:
        recent = [v[k]["bpm"] for k in range(max(starts[-1], i - 8), i)]
        cb = _median(recent)
        a, b, c = v[i]["bpm"], v[i + 1]["bpm"], v[i + 2]["bpm"]
        if cb and differ(a, cb) and differ(b, cb) and differ(c, cb) and close(a, b) and close(b, c) and ((a > cb) == (c > cb)):
            starts.append(i)
            i += 3
        else:
            i += 1
    segs = []
    for si, first in enumerate(starts):
        last = (starts[si + 1] if si + 1 < len(starts) else len(v) + 3) - 3
        last = max(last, first)
        lst = [v[k]["bpm"] for k in range(first, min(last, len(v) - 1) + 1)]
        cf = [v[k]["conf"] for k in range(first, min(last, len(v) - 1) + 1)]
        segs.append({"bpm": _median(lst), "first": first, "conf": float(np.mean(cf)) if cf else 0.0})
    merged = [segs[0]]
    for sg in segs[1:]:
        if abs(sg["bpm"] - merged[-1]["bpm"]) / merged[-1]["bpm"] >= MIN_DIFF:
            merged.append(sg)
    segs = merged
    segs[0]["t"] = 0.0
    # abertura sem andamento firme (intro livre/rubato): a grade do primeiro trecho firme é estendida para trás
    lead_from = None
    while len(segs) > 1 and segs[0]["conf"] < 0.2 and segs[1]["conf"] >= 0.2:
        lead_from = v[segs[1]["first"]]["s"]
        segs.pop(0)
        segs[0]["t"] = 0.0
        segs[0]["merged_lead"] = True
    for si in range(1, len(segs)):
        fw = v[segs[si]["first"]]
        lo = max(0.0, fw["s"] - WIN - WHOP)
        hi = min(total, fw["s"] + WIN)
        nxt = None
        if si + 1 < len(segs):
            nxt = max(v[segs[si + 1]["first"]]["s"] - 2.0, lo + 8.0)
        segs[si]["t"] = refine_change(onm, total, lo, hi, segs[si - 1]["bpm"], segs[si]["bpm"],
                                      old_from=segs[si - 1]["t"] if si > 1 else 0.0, new_to=nxt)
    # BPM final de cada trecho com a janela inteira do trecho
    for si, sg in enumerate(segs):
        a = sg["t"] + (3.0 if si > 0 else 0.0)
        b = (segs[si + 1]["t"] - 3.0) if si + 1 < len(segs) else total
        if b - a > 8:
            sg["bpm"] = refine_bpm(onm, a, b, sg["bpm"], span=1.0, step=0.02)
    outsegs = [{"t": float(s["t"]), "bpm": float(s["bpm"])} for s in segs]
    if lead_from is not None:
        outsegs[0]["a0"] = float(lead_from)     # onde começa o trecho firme (fase da grade)
    return outsegs, conf


# ---------------------------------------------------------------- grade
def build_beats(onm, segs, total):
    """batidas contínuas; cada trecho usa a própria fase"""
    out = []
    bounds = []
    for si, sg in enumerate(segs):
        P = 60.0 / sg["bpm"]
        a = sg["t"] + (2.0 if si > 0 else 0.0)
        if si == 0 and sg.get("a0") is not None:
            a = sg["a0"] + 2.0
        b = (segs[si + 1]["t"] - 2.0) if si + 1 < len(segs) else total
        if b - a < 4 * P:
            a, b = sg["t"], (segs[si + 1]["t"] if si + 1 < len(segs) else total)
        _, ph = comb(onm, a, b, P, 32)
        bounds.append((sg, P, ph))
    start = None
    for si, (sg, P, ph) in enumerate(bounds):
        end = bounds[si + 1][0]["t"] if si + 1 < len(bounds) else total
        # primeira batida do trecho: a mais próxima do início do trecho na grade própria
        k0 = math.ceil((sg["t"] - ph) / P - 0.5) if si > 0 else math.ceil((0 - ph) / P - 1e-9)
        t = ph + k0 * P
        # na troca, o fim do trecho anterior é a primeira batida deste
        if si > 0 and out:
            while out and out[-1] >= t - 0.25 * P:
                out.pop()
        while t < end - 0.5 * P if si + 1 < len(bounds) else t < total:
            out.append(float(t))
            t += P
    return out


def seg_first_idx(beats, segs):
    """índice da batida onde cada trecho começa (o 1º trecho começa na batida 0)"""
    bt = np.asarray(beats, dtype=float)
    res = [0]
    for sg in segs[1:]:
        res.append(int(np.argmin(np.abs(bt - float(sg["t"])))) if len(bt) else 0)
    return res


def down_indices(nbeats, seg_first, k0, bpb):
    """batidas que abrem um compasso. Cada troca de andamento abre um compasso novo
    (o compasso anterior fica mais curto): a 1ª batida do novo andamento é tempo 1."""
    downs = []
    for s, a in enumerate(seg_first):
        start = (k0 % bpb) if s == 0 else a
        end = seg_first[s + 1] if s + 1 < len(seg_first) else nbeats
        downs.extend(range(start, end, bpb))
    return downs


def build_grid(onm, segs, total, bass, on, bpb):
    """batidas + tempo forte do 1º trecho. A troca de andamento vira tempo 1 do novo andamento.
    devolve (beats, k0)"""
    beats = build_beats(onm, segs, total)
    bt = np.array(beats)
    for si in range(1, len(segs)):
        j = int(np.argmin(np.abs(bt - segs[si]["t"])))
        segs[si]["t"] = float(beats[j])
    first_end = segs[1]["t"] if len(segs) > 1 else total
    n1 = int(np.sum(bt < first_end - 1e-6))
    k0 = pick_downbeat(beats[:max(n1, min(len(beats), bpb * 2))], _max3(bass), on, bpb)
    return beats, k0


def pick_downbeat(beats, bass, on, bpb):
    if len(beats) < bpb * 2:
        return 0
    n = len(bass)
    idx = np.clip(np.round((np.array(beats) - FRAME_T0) * FPS).astype(int), 0, n - 1)
    val = _max3(bass)[idx] * 1.0 + 0.5 * _max3(on)[idx]
    sc = [float(val[o::bpb].mean()) for o in range(bpb)]
    bo = int(np.argmax(sc))
    if sc[bo] < 3.0 * sc[0]:      # música costuma começar no tempo 1: só muda com evidência clara
        bo = 0
    return bo


def segments_from_beats_bounds(beats, segs):
    """índice de batida onde começa cada trecho (para MIDI/estiramento)"""
    res = []
    for sg in segs:
        k = int(np.argmin(np.abs(np.array(beats) - sg["t"]))) if len(beats) else 0
        res.append(k)
    return res


# ---------------------------------------------------------------- seções parecidas
def bar_features(logmel, downbeats, total):
    feats = []
    for i, d in enumerate(downbeats):
        e = downbeats[i + 1] if i + 1 < len(downbeats) else total
        a, b = int(d * FPS), max(int(e * FPS), int(d * FPS) + 1)
        feats.append(logmel[a:b].mean(axis=0) if b <= len(logmel) else np.zeros(logmel.shape[1]))
    return np.array(feats)


def suggest_similar(logmel, downbeats, total, anchor_t, bars=4, thr=0.9):
    if len(downbeats) < bars + 2:
        return []
    F = bar_features(logmel, downbeats, total)
    F = F - F.mean(axis=0, keepdims=True)
    a = int(np.argmin(np.abs(np.array(downbeats) - anchor_t)))
    n = len(F) - bars + 1
    if a + bars > len(F) or n <= 0:
        return []
    V = np.array([F[i:i + bars].reshape(-1) for i in range(n)])
    ref = V[a]
    sim = (V @ ref) / (np.linalg.norm(V, axis=1) * np.linalg.norm(ref) + 1e-9)
    res = []
    taken = []
    for i in np.argsort(-sim):
        if sim[i] < thr:
            break
        if abs(i - a) < bars:
            continue
        if any(abs(i - j) < bars for j in taken):
            continue
        taken.append(int(i))
        res.append(float(downbeats[i]))
    return sorted(res)


# ---------------------------------------------------------------- estrutura automática
CH_NFFT, CH_HOP = 4096, 2048
CH_FPS = SR / CH_HOP


def compute_chroma(y):
    """notas (12 classes) por quadro de ~93 ms: ajuda a distinguir verso de refrão pela harmonia"""
    n = 1 + max(0, (len(y) - CH_NFFT)) // CH_HOP
    win = np.hanning(CH_NFFT).astype(np.float32)
    freqs = np.arange(CH_NFFT // 2 + 1) * SR / CH_NFFT
    sel = (freqs >= 110) & (freqs <= 2500)
    pc = (np.round(12 * np.log2(freqs[sel] / 440.0)).astype(int)) % 12
    M = np.zeros((12, sel.sum()), dtype=np.float32)
    M[pc, np.arange(sel.sum())] = 1.0
    out = np.zeros((n, 12), dtype=np.float32)
    for s in range(0, n, 512):
        e = min(n, s + 512)
        idx = (np.arange(s, e)[:, None] * CH_HOP) + np.arange(CH_NFFT)[None, :]
        mag = np.abs(np.fft.rfft(y[idx] * win, axis=1))[:, sel].astype(np.float32)
        out[s:e] = np.log1p(10 * mag) @ M.T
    return out


def _bar_matrix(logmel, chroma, downbeats, total):
    nb = len(downbeats)
    T = bar_features(logmel, downbeats, total)
    C = np.zeros((nb, 12), dtype=np.float32)
    for i, d in enumerate(downbeats):
        e = downbeats[i + 1] if i + 1 < nb else total
        a, b = int(d * CH_FPS), max(int(e * CH_FPS), int(d * CH_FPS) + 1)
        if chroma is not None and b <= len(chroma):
            C[i] = chroma[a:b].mean(axis=0)
    energy = T.mean(axis=1)
    T = T - T.mean(axis=0, keepdims=True)
    C = C - C.mean(axis=0, keepdims=True)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
    V = np.concatenate([T, C if chroma is not None else C * 0], axis=1) / np.sqrt(2.0)
    return V, energy


def _seq_sim(V, a, b, m):
    x, y = V[a:a + m].reshape(-1), V[b:b + m].reshape(-1)
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))


def auto_sections(logmel, chroma, downbeats, total, min_bars=4, link_thr=0.7):
    """Divide a música em seções (mudança de timbre, harmonia e energia) e nomeia:
    Introdução, Verso, Pré-refrão, Refrão, Ponte, Solo, Final.
    Devolve [{t, name, cluster, bars}]; seções com o mesmo 'cluster' são parecidas entre si."""
    nb = len(downbeats)
    if nb < 12:
        return []
    V, En = _bar_matrix(logmel, chroma, downbeats, total)
    estd = En.std() + 1e-9
    L = 4
    # janelas de 4 compassos (respeitam a progressão de acordes)
    W = np.array([V[i:i + L].reshape(-1) if i + L <= nb else np.zeros(V.shape[1] * L) for i in range(nb)])
    Wn = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-9)
    nov = np.zeros(nb)
    for i in range(L, nb - L + 1):
        d = 1.0 - float(Wn[i - L] @ Wn[i])           # janela antes x janela depois
        jump = abs(En[i:i + L].mean() - En[i - L:i].mean()) / estd
        nov[i] = d + 0.35 * jump
    thr = max(0.35, 0.3 * float(nov.max()))
    cand = [i for i in range(2, nb - 1) if nov[i] > thr and nov[i] >= nov[max(0, i - 2):i + 3].max()]
    cand.sort(key=lambda i: -nov[i])
    keep = []
    for i in cand:
        if all(abs(i - j) >= min_bars for j in keep) and i >= min_bars and nb - i >= min_bars:
            keep.append(i)
    bounds = [0] + sorted(keep) + [nb]
    segs = [(bounds[k], bounds[k + 1]) for k in range(len(bounds) - 1)]
    if len(segs) < 2:
        return [{"t": float(downbeats[0]), "name": "Verso", "cluster": 0, "bars": nb}]
    n = len(segs)
    en = [float(En[a:b].mean()) for a, b in segs]

    # agrupamento por semelhança (média das ligações); tolera variações de arranjo
    sim = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            m = min(8, segs[i][1] - segs[i][0], segs[j][1] - segs[j][0])
            sim[i, j] = _seq_sim(V, segs[i][0], segs[j][0], max(m, 2)) if i != j else 1.0
    clusters = [[i] for i in range(n)]
    while True:
        best, bp = -1.0, None
        for x in range(len(clusters)):
            for y_ in range(x + 1, len(clusters)):
                s = float(np.mean([sim[i, j] for i in clusters[x] for j in clusters[y_]]))
                if s > best:
                    best, bp = s, (x, y_)
        if bp is None or best < link_thr:
            break
        clusters[bp[0]] = clusters[bp[0]] + clusters[bp[1]]
        del clusters[bp[1]]
    cl_of = {}
    for c, mem in enumerate(clusters):
        for k in mem:
            cl_of[k] = c
    cl_en = [float(np.mean([en[k] for k in mem])) for mem in clusters]
    cl_bars = [sum(segs[k][1] - segs[k][0] for k in mem) for mem in clusters]
    last = n - 1
    ends_only = lambda c: set(clusters[c]) <= {0, last} and n > 2
    repeated = [c for c, mem in enumerate(clusters) if len(mem) >= 2 and not ends_only(c)]
    names = {}
    chorus = None
    if repeated:
        # o refrão é o grupo repetido mais forte (energia), com mais compassos no total em caso de empate
        chorus = max(repeated, key=lambda c: (round(cl_en[c], 1), cl_bars[c]))
        names[chorus] = "Refrão"
        rest = sorted([c for c in repeated if c != chorus], key=lambda c: clusters[c][0])
        for c in rest:
            before_chorus = all((k + 1 < n and cl_of.get(k + 1) == chorus) for k in clusters[c])
            short = all(segs[k][1] - segs[k][0] <= 8 for k in clusters[c])
            names[c] = "Pré-refrão" if (before_chorus and short) else "Verso"
    else:
        top = max(range(n), key=lambda k: en[k])
        chorus = cl_of[top]
        names[chorus] = "Refrão"
    # refrões com arranjo diferente (mais camadas, final estendido...) continuam sendo refrão:
    # grupo com energia parecida e alguma semelhança com o refrão é absorvido por ele
    for c in list(range(len(clusters))):
        if c == chorus or not clusters[c] or ends_only(c):
            continue
        avg = float(np.mean([sim[i, j] for i in clusters[c] for j in clusters[chorus]]))
        if avg >= 0.5 and cl_en[c] >= 0.97 * cl_en[chorus]:
            for k in clusters[c]:
                cl_of[k] = chorus
            clusters[chorus] = clusters[chorus] + clusters[c]
            clusters[c] = []
            names.pop(c, None)
    first_chorus = min(clusters[chorus])
    out = []
    for k, (a, b) in enumerate(segs):
        c = cl_of[k]
        if ends_only(c) and k == 0:
            nm = "Introdução"
        elif ends_only(c) and k == last:
            nm = "Final"
        elif c in names:
            nm = names[c]
        elif k == 0:
            nm = "Introdução"
        elif k == last:
            nm = "Final"
        elif k > first_chorus:
            nm = "Solo" if en[k] >= cl_en[chorus] else "Ponte"
        else:
            nm = "Verso"
        if out and out[-1]["name"] == nm and out[-1]["cluster"] == c:
            out[-1]["bars"] += b - a
            continue
        out.append({"t": float(downbeats[a]), "name": nm, "cluster": int(c), "bars": int(b - a)})
    return out


# ---------------------------------------------------------------- calibração fina da grade
HR_NFFT, HR_HOP = 512, 64
HR_FPS = SR / HR_HOP
HR_T0 = 0.0174  # o pico do onset aparece ~17 ms antes do ataque (janela de 512 amostras)


def hires_onset(y):
    """onset com resolução de 2,9 ms: soma das subidas de energia em bandas (sem os graves)"""
    n = 1 + max(0, (len(y) - HR_NFFT)) // HR_HOP
    win = np.hanning(HR_NFFT).astype(np.float32)
    freqs = np.arange(HR_NFFT // 2 + 1) * SR / HR_NFFT
    edges = np.geomspace(120.0, 9000.0, 17)
    bm = np.zeros((16, len(freqs)), dtype=np.float32)
    for b in range(16):
        sel = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if sel.any():
            bm[b, sel] = 1.0 / sel.sum()
    lm = np.empty((n, 16), dtype=np.float32)
    for s in range(0, n, 4096):
        e = min(n, s + 4096)
        idx = (np.arange(s, e)[:, None] * HR_HOP) + np.arange(HR_NFFT)[None, :]
        mag = np.abs(np.fft.rfft(y[idx] * win, axis=1)).astype(np.float32)
        lm[s:e] = np.log1p(30.0 * (mag @ bm.T))
    d = np.diff(lm, axis=0, prepend=lm[:1])
    d[d < 0] = 0
    return d.sum(axis=1)


def fine_offset(y, beats, span=0.08, onset=None):
    """Deslocamento global (s) para encaixar a grade nos ataques reais.
    Para cada batida procura o ataque mais próximo (+-45 ms) e usa a MEDIANA dos desvios
    das batidas mais fortes (robusto a trechos ruins)."""
    if len(beats) < 8:
        return 0.0
    o = hires_onset(y) if onset is None else onset
    n = len(o)
    r = int(0.045 * HR_FPS)
    res, strength = [], []
    for b in beats:
        c = int(round((b - HR_T0) * HR_FPS))
        if c - r < 0 or c + r >= n:
            continue
        w = o[c - r:c + r + 1]
        k = int(np.argmax(w))
        res.append((k - r) / HR_FPS)
        strength.append(float(w[k]))
    if len(res) < 8:
        return 0.0
    res, strength = np.array(res), np.array(strength)
    top = strength >= np.median(strength)
    off = float(np.median(res[top]))
    return float(max(-span, min(span, off)))


# ---------------------------------------------------------------- exportação
def _write_wav24(path, data, sr):
    """data: float32 [n, ch]"""
    ch = data.shape[1]
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin", "-y", "-f", "f32le", "-ar", str(sr), "-ac", str(ch),
           "-i", "-", "-c:a", "pcm_s24le", path]
    p = subprocess.run(cmd, input=np.ascontiguousarray(data, dtype=np.float32).tobytes(), stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError("ffmpeg: " + p.stderr.decode("utf-8", "ignore")[-300:])


def _has_rubberband():
    try:
        out = subprocess.run([ffmpeg_path(), "-hide_banner", "-filters"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout.decode()
        return "rubberband" in out
    except Exception:
        return False


def _stretch_piece(x, sr, rate):
    """x [n,2], rate>1 = mais rápido (mantém o tom). usa ffmpeg (rubberband ou atempo)"""
    if abs(rate - 1.0) < 1e-5 or len(x) < 64:
        return x
    if _has_rubberband():
        flt = "rubberband=tempo=%.6f:pitch=1:transients=crisp" % rate
    else:
        chain, r = [], rate
        while r > 2.0:
            chain.append("atempo=2.0")
            r /= 2.0
        while r < 0.5:
            chain.append("atempo=0.5")
            r /= 0.5
        chain.append("atempo=%.6f" % r)
        flt = ",".join(chain)
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin", "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "-",
           "-af", flt, "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"]
    p = subprocess.run(cmd, input=np.ascontiguousarray(x, dtype=np.float32).tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError("ffmpeg(stretch): " + p.stderr.decode("utf-8", "ignore")[-300:])
    return np.frombuffer(p.stdout, dtype=np.float32).reshape(-1, 2).copy()


class Timeline:
    """mapeia o tempo do áudio original para o tempo do áudio exportado"""

    def __init__(self, in_edges, out_edges):
        self.i = in_edges
        self.o = out_edges

    def __call__(self, t):
        return float(np.interp(t, self.i, self.o, left=None, right=None)) if t <= self.i[-1] else \
            self.o[-1] + (t - self.i[-1])


def export_audio(src_path, seg_beat_times, seg_bpms, target_bpm, out_path, progress=None, sr=44100, targets=None):
    """Estica cada trecho para target_bpm. seg_beat_times: tempo (s) em que cada trecho começa
    (o primeiro é 0). devolve (Timeline, duração, ndarray estéreo)"""
    x = decode_stereo(src_path, sr)
    total = len(x) / sr
    edges_in = [0.0] + [float(t) for t in seg_beat_times[1:]] + [total]
    pieces, edges_out = [], [0.0]
    cur = 0
    for i, bpm in enumerate(seg_bpms):
        a, b = int(edges_in[i] * sr), int(edges_in[i + 1] * sr)
        piece = x[a:b]
        tg = targets[i] if targets else target_bpm
        rate = tg / bpm if tg else 1.0
        y = _stretch_piece(piece, sr, rate) if tg else piece
        if len(pieces):  # fade curtíssimo nas emendas
            f = min(len(y), int(0.002 * sr))
            if f > 1:
                y = y.copy()
                y[:f] *= np.linspace(0, 1, f)[:, None]
        if i + 1 < len(seg_bpms):
            f = min(len(y), int(0.002 * sr))
            if f > 1:
                y = y.copy()
                y[-f:] *= np.linspace(1, 0, f)[:, None]
        pieces.append(y)
        cur += len(y)
        edges_out.append(cur / sr)
        if progress:
            progress(0.1 + 0.6 * (i + 1) / len(seg_bpms), "Esticando o áudio...")
    out = np.concatenate(pieces) if pieces else x
    return Timeline(edges_in, edges_out), len(out) / sr, out


# MIDI -----------------------------------------------------------------
def _vlq(n):
    b = [n & 0x7F]
    n >>= 7
    while n:
        b.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(b))


def write_midi(path, tempo_events, bpb, marks, ppq=480, total_beats=0, name="AuroraBeat", timesigs=None):
    """tempo_events: [(beat_float, bpm)], marks: [(beat_float, texto)]"""
    ev = []  # (tick, ordem, bytes)
    ev.append((0, 0, b"\xff\x03" + _vlq(len(name.encode())) + name.encode()))
    ev.append((0, 1, b"\xff\x58\x04" + bytes([bpb, 2, 24, 8])))  # n/4
    for beat, num in (timesigs or []):
        if beat > 0:
            ev.append((int(round(beat * ppq)), 1, b"\xff\x58\x04" + bytes([int(num), 2, 24, 8])))
    for beat, bpm in tempo_events:
        mpq = int(round(60_000_000 / bpm))
        ev.append((int(round(beat * ppq)), 2, b"\xff\x51\x03" + mpq.to_bytes(3, "big")))
    for beat, txt in marks:
        tb = txt.encode("utf-8")
        ev.append((int(round(beat * ppq)), 3, b"\xff\x06" + _vlq(len(tb)) + tb))
    ev.sort(key=lambda e: (e[0], e[1]))
    trk = bytearray()
    last = 0
    for tick, _, data in ev:
        trk += _vlq(tick - last) + data
        last = tick
    end = max(last, int(total_beats * ppq))
    trk += _vlq(end - last) + b"\xff\x2f\x00"
    hdr = b"MThd" + (6).to_bytes(4, "big") + (0).to_bytes(2, "big") + (1).to_bytes(2, "big") + ppq.to_bytes(2, "big")
    with open(path, "wb") as f:
        f.write(hdr + b"MTrk" + len(trk).to_bytes(4, "big") + bytes(trk))


# voz / click ----------------------------------------------------------
_tts_cache = {}


def _tts_raw(text):
    tmp = tempfile.mkdtemp(prefix="bc_tts_")
    try:
        sysname = platform.system()
        out = os.path.join(tmp, "o.wav")
        ok = False
        if sysname == "Darwin" and shutil.which("say"):
            aiff = os.path.join(tmp, "o.aiff")
            for voice in ("Luciana", None):
                cmd = ["say"] + (["-v", voice] if voice else []) + ["-o", aiff, text]
                if subprocess.run(cmd, stderr=subprocess.DEVNULL).returncode == 0 and os.path.exists(aiff):
                    out, ok = aiff, True
                    break
        elif sysname == "Windows":
            ps = ("Add-Type -AssemblyName System.Speech;$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
                  "$s.SetOutputToWaveFile('%s');$s.Speak('%s');$s.Dispose()") % (out.replace("'", "''"), text.replace("'", "''"))
            ok = subprocess.run(["powershell", "-NoProfile", "-Command", ps], stderr=subprocess.DEVNULL).returncode == 0 and os.path.exists(out)
        else:
            for exe in ("espeak-ng", "espeak"):
                if shutil.which(exe):
                    ok = subprocess.run([exe, "-v", "pt-br", "-s", "150", "-w", out, text], stderr=subprocess.DEVNULL).returncode == 0
                    break
        if not ok or not os.path.exists(out):
            return None
        y = decode_mono(out, 44100)
        if len(y) < 100:
            return None
        nz = np.where(np.abs(y) > 0.02 * np.abs(y).max())[0]
        if len(nz):
            y = y[nz[0]:nz[-1] + 1]
        return (y / (np.abs(y).max() + 1e-9) * 0.9).astype(np.float32)
    except Exception:
        return None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


TTS_FAILED = set()


def tts_clip(text, fallback_freq=800.0, sr=44100):
    if text in _tts_cache:
        return _tts_cache[text]
    y = _tts_raw(text)
    if y is None:  # sem voz no sistema: bipe
        TTS_FAILED.add(text)
        n = int(0.18 * sr)
        t = np.arange(n) / sr
        y = (np.sin(2 * np.pi * fallback_freq * t) * np.exp(-t * 14) * 0.8).astype(np.float32)
    _tts_cache[text] = y
    return y


def tone(freq, dur, sr=44100, amp=0.7):
    n = int(dur * sr)
    t = np.arange(n) / sr
    return (np.sin(2 * np.pi * freq * t) * np.exp(-t * 40) * amp).astype(np.float32)


def mix_at(buf, clip, pos_s, sr=44100):
    a = int(round(pos_s * sr))
    if a >= len(buf):
        return
    if a < 0:
        clip = clip[-a:]
        a = 0
    b = min(len(buf), a + len(clip))
    buf[a:b] += clip[:b - a]


COUNT_WORDS = ["um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez", "onze", "doze"]


def make_gps(out_path, total_s, beat_times_out, downs, bpb, sections, sr=44100, lead=0.04, count_js=()):
    """Guia de voz de palco: só o NOME da seção, falado 1 compasso antes da marcação (marcação livre, qualquer batida).
    Só as batidas em count_js (o pré-roll, antes da música) levam a contagem 1-2-3-4.
    beat_times_out: tempo (s) de cada batida na linha do tempo exportada. sections: [(indice_da_batida, nome)]."""
    buf = np.zeros(int(total_s * sr) + sr, dtype=np.float32)
    nb = len(beat_times_out)
    prev = -99
    for j, name in sorted(sections):
        j = int(j)
        gap = j - prev
        if gap < bpb:
            continue
        prev = j
        if j in count_js:                       # pré-roll: nome + contagem
            if j >= 2 * bpb and j - 2 * bpb < nb:
                mix_at(buf, tts_clip(name, 1200), beat_times_out[j - 2 * bpb] - lead)
            for k in range(bpb):
                jj = j - bpb + k
                if 0 <= jj < nb and k < len(COUNT_WORDS):
                    mix_at(buf, tts_clip(COUNT_WORDS[k], 700 + 120 * k) * 0.85, beat_times_out[jj] - lead)
        elif j >= bpb and gap >= 2 * bpb and j - bpb < nb:
            mix_at(buf, tts_clip(name, 1200), beat_times_out[j - bpb] - lead)
    m = np.abs(buf).max()
    if m > 0.98:
        buf = buf / m * 0.98
    _write_wav24(out_path, np.stack([buf, buf], axis=1)[:int(total_s * sr)], sr)


def make_click(out_path, total_s, beat_times_out, is_down, sr=44100):
    buf = np.zeros(int(total_s * sr) + sr, dtype=np.float32)
    hi, lo = tone(1800, 0.05), tone(1100, 0.04, amp=0.5)
    for t, d in zip(beat_times_out, is_down):
        mix_at(buf, hi if d else lo, t)
    _write_wav24(out_path, np.stack([buf, buf], axis=1)[:int(total_s * sr)], sr)


def preview_file(src, out_path):
    subprocess.run([ffmpeg_path(), "-v", "error", "-nostdin", "-y", "-i", src, "-vn", "-ac", "2", "-ar", "44100",
                    "-c:a", "pcm_s16le", out_path], check=True)


def peaks(y, n=6000):
    L = len(y)
    if L == 0:
        return []
    edges = np.linspace(0, L, n + 1).astype(int)
    res = []
    for i in range(n):
        s = y[edges[i]:max(edges[i + 1], edges[i] + 1)]
        res.append([float(s.min()), float(s.max())])
    return res


# ---------------------------------------------------------------- batidas da rede neural
def beats_from_net(bt, dt):
    """Arruma a saída da rede: andamento no oitavo certo (nem dobro nem metade) e índices dos "1".
    devolve (batidas[list], downs[list de índices])"""
    bt = np.asarray(bt, dtype=float)
    dt = np.asarray(dt, dtype=float)
    if len(bt) < 8:
        return list(map(float, bt)), []
    ibi = np.diff(bt)
    med = float(np.median(ibi))
    bpm = 60.0 / med
    if bpm > 165.0:      # contou no dobro: fica com as batidas que carregam mais "1"
        keep = [0, 1]
        sc = []
        for par in keep:
            sub = bt[par::2]
            sc.append(sum(1 for d in dt if np.min(np.abs(sub - d)) < 0.02))
        bt = bt[int(np.argmax(sc))::2]
    elif bpm < 70.0:     # contou na metade: entra uma batida no meio de cada par
        mid = (bt[:-1] + bt[1:]) / 2
        nb = np.empty(len(bt) + len(mid))
        nb[0::2], nb[1::2] = bt, mid
        bt = nb
    # trechos em que a rede conta no dobro (colcheias) dentro de uma música em andamento normal:
    # fica com uma batida a cada duas, e os "1" passam a cada 4 batidas do trecho
    bt, dt = _thin_fast(bt, dt)
    downs = sorted({int(np.argmin(np.abs(bt - d))) for d in dt if np.min(np.abs(bt - d)) < 0.5 * float(np.median(np.diff(bt)))})
    return list(map(float, bt)), downs


def _thin_fast(bt, dt, fast_bpm=150.0, min_run=8):
    n = len(bt)
    if n < 2 * min_run:
        return bt, dt
    ibi = np.diff(bt)
    loc = np.array([np.median(ibi[max(0, i - 3):i + 4]) for i in range(len(ibi))])
    ref = float(np.median(60.0 / ibi))          # andamento dominante: trecho no dobro dele é a rede contando em "dobro"
    fast = (60.0 / loc > fast_bpm) | (np.abs(60.0 / loc / ref - 2.0) < 0.25)
    keep = np.ones(n, dtype=bool)
    newd = set(float(d) for d in dt)
    i = 0
    while i < len(fast):
        if not fast[i]:
            i += 1
            continue
        j = i
        while j < len(fast) and fast[j]:
            j += 1
        if j - i >= min_run:
            run = list(range(i, j + 1))                       # índices de batida
            # paridade: a que carrega mais "1" da rede
            sc = []
            for par in (0, 1):
                sub = [bt[k] for k in run[par::2]]
                sc.append(sum(1 for d in dt if sub and np.min(np.abs(np.array(sub) - d)) < 0.02))
            par = int(np.argmax(sc))
            drop = run[1 - par::2] if par == 0 else run[0::2]
            for k in drop:
                keep[k] = False
            kept = [k for k in run if keep[k]]
            # "1" a cada 4 batidas do trecho, começando no primeiro "1" da rede dentro dele
            runD = [k for k in kept if any(abs(bt[k] - d) < 0.02 for d in dt)]
            start = kept.index(runD[0]) if runD else 0
            for d in list(newd):
                if bt[run[0]] - 1e-6 <= d <= bt[run[-1]] + 1e-6:
                    newd.discard(d)
            for pos in range(start % 4, len(kept), 4):
                newd.add(float(bt[kept[pos]]))
        i = j
    return bt[keep], np.array(sorted(newd))


def segments_from_beats(beats, min_run=5, tol=0.025):
    """andamento por trecho a partir das batidas: um trecho novo começa na batida em que o
    espaçamento muda de forma sustentada (>= 2,5% por pelo menos 4 batidas)"""
    b = np.asarray(beats, dtype=float)
    n = len(b)
    if n < 6:
        return [{"t": 0.0, "bpm": 60.0 / float(np.median(np.diff(b))) if n > 1 else 120.0}]
    ibi = np.diff(b)                     # ibi[i] = b[i+1]-b[i]
    starts = [0]
    cur = float(np.median(ibi[:min(8, len(ibi))]))
    i = 1
    while i + min_run <= len(ibi):
        run = ibi[i:i + min_run]
        rm = float(np.median(run))
        if abs(rm / cur - 1) > tol * 1.5 and np.all(np.abs(run / rm - 1) < 0.12) and abs(ibi[i] / rm - 1) < 0.12:
            starts.append(i)
            cur = float(np.median(ibi[i:i + min_run]))
            j = i + min_run
            while j < len(ibi) and abs(ibi[j] / cur - 1) <= 0.1:
                j += 1
            cur = float(np.median(ibi[i:j]))
            i = j if j > i + min_run else i + min_run
            continue
        # acompanha pequenas derivas
        if abs(ibi[i] / cur - 1) <= tol:
            cur = 0.9 * cur + 0.1 * float(ibi[i])
        i += 1
    segs = []
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else len(ibi)
        part = ibi[s:e]
        if len(part) > 4:
            part = part[1:-1] if len(part) > 8 else part
        # andamento: média dos intervalos "normais" do trecho (a rede mede a cada 20 ms)
        med = float(np.median(part))
        good = part[np.abs(part / med - 1) < 0.06]
        bpm_seg = 60.0 / float(np.mean(good)) if len(good) >= 4 else 60.0 / med
        segs.append({"t": float(b[s]) if k else 0.0, "bpm": bpm_seg})
    # a troca acontece onde o andamento antigo para de ser regular, não onde o novo se firma:
    # entre os dois costuma haver uma virada/respiro em que a rede fica indecisa
    for k in range(1, len(starts)):
        i = starts[k]
        old_med = float(np.median(ibi[max(0, starts[k - 1]):i])) if i > starts[k - 1] else None
        if not old_med:
            continue
        e = i - 1
        while e >= 7 and not np.all(np.abs(ibi[e - 7:e] / old_med - 1) < 0.08):
            e -= 1
            if i - e > 14:
                e = None
                break
        if e is not None and e >= 7 and i - e > 1 and b[i] - b[e] < 10.0:
            starts[k] = e + 1
    starts = sorted(set(starts))
    segs = []
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else len(ibi)
        part = ibi[s:e]
        med = float(np.median(part)) if len(part) else 0.5
        good = part[np.abs(part / med - 1) < 0.06] if len(part) else part
        bpm_seg = 60.0 / float(np.mean(good)) if len(good) >= 4 else 60.0 / med
        segs.append({"t": float(b[s]) if k else 0.0, "bpm": bpm_seg})
    # trechos curtos demais (< 8 batidas) são ruído, não troca de andamento
    nbeats = [int(np.argmin(np.abs(b - sg["t"]))) for sg in segs] + [n]
    segs = [sg for k, sg in enumerate(segs) if k == 0 or nbeats[k + 1] - nbeats[k] >= 8]
    # junta trechos com andamento igual ao vizinho
    out = [segs[0]]
    for sg in segs[1:]:
        if abs(sg["bpm"] / out[-1]["bpm"] - 1) < 0.03:
            continue
        out.append(sg)
    return out


def regularize_downs(downs, nbeats, bpb):
    """compassos limpos a partir dos "1" da rede: nenhum compasso passa de bpb batidas.
    Um intervalo maior é cortado de bpb em bpb e a sobra fica como um compasso curto."""
    ds = sorted(set(int(d) for d in downs if 0 <= int(d) < nbeats))
    if not ds:
        return []
    out = []
    for i, d in enumerate(ds):
        nxt = ds[i + 1] if i + 1 < len(ds) else nbeats
        k = d
        while k < nxt:
            out.append(k)
            k += bpb
    return out


def bar_tempos(beats, downs, bpb, smooth=True):
    """um andamento por compasso (como o Bulldog): [(indice_da_batida, n_batidas, bpm)]"""
    res = []
    n = len(beats)
    for i, d in enumerate(downs):
        nxt = downs[i + 1] if i + 1 < len(downs) else None
        if nxt is not None and nxt < n and beats[nxt] > beats[d]:
            L = nxt - d
            bpm = L * 60.0 / (beats[nxt] - beats[d])
        else:
            bpm = res[-1][2] if res else 120.0
            L = min(bpb, max(1, n - d))
        res.append((d, L, bpm))
    # compassos curtos ou com batidas indecisas dão andamento absurdo: usa a mediana dos vizinhos
    bp = [r[2] for r in res]
    for i in range(len(res) if smooth else 0):
        nb = sorted(bp[max(0, i - 5):i + 6])
        med = nb[len(nb) // 2]
        if abs(bp[i] / med - 1) > 0.2:
            res[i] = (res[i][0], res[i][1], med)
    if len(res) > 1:
        res[-1] = (res[-1][0], res[-1][1], res[-2][2])   # último compasso: herda o andamento anterior
    return res


def constant_grid(beats, downs, bpb, tol=0.035, min_frac=0.85):
    """Música de andamento fixo: ajusta UMA grade regular (t0 + i*P) nas batidas da rede, ignorando as erradas
    (típico: começo incerto). Só aceita se a maioria das batidas já cai nela. Devolve (beats, downs) ou None."""
    b = np.asarray(beats, float)
    n = len(b)
    if n < 24:
        return None
    idx = np.arange(n)
    keep = np.ones(n, bool)
    t0 = P = None
    for _ in range(6):
        if keep.sum() < 16:
            return None
        P, t0 = np.polyfit(idx[keep], b[keep], 1)
        res = np.abs(b - (t0 + P * idx))
        nk = res < tol
        if (nk == keep).all():
            break
        keep = nk
    if keep.mean() < min_frac or P <= 0:
        return None
    # BPM "cravado": parte decimal > 0,75 sobe, senão desce (108,63 -> 108; 114,8 -> 115; 107,5 -> 107)
    r = round_bpm(60.0 / P)
    P2 = 60.0 / r
    t2 = float(np.median(b[keep] - P2 * idx[keep]))
    ok2 = np.abs(b - (t2 + P2 * idx)) < tol
    if ok2.mean() >= min_frac:         # só adota se a grade redonda ainda encaixa nas batidas
        P, t0 = P2, t2
    nb = (t0 + P * idx)
    # fase do compasso: a mais votada entre os tempos fortes da rede que caem na grade
    ph = [d % bpb for d in (downs or []) if d < n and keep[d]]
    if not ph:
        return None
    vals, cnt = np.unique(ph, return_counts=True)
    phase = int(vals[int(np.argmax(cnt))])
    nd = list(range(phase, n, bpb))
    return [float(x) for x in nb], nd


def round_bpm(x):
    f = int(np.floor(x))
    return f + 1 if x - f > 0.75 else f


def uniform_downs(beats, downs, seg_times, bpb):
    """Quantizar: compassos regulares de bpb batidas em cada trecho de andamento. A cabeça de cada trecho
    é a fase mais votada pelos "1" da rede dentro dele (compassos quebrados da rede somem)."""
    b = np.asarray(beats, float)
    n = len(b)
    firsts = [0] + [int(np.argmin(np.abs(b - float(t)))) for t in seg_times[1:]]
    ds = sorted(set(int(d) for d in downs))
    out = []
    for si, a in enumerate(firsts):
        e = firsts[si + 1] if si + 1 < len(firsts) else n
        ph = [d % bpb for d in ds if a <= d < e]
        if ph:
            vals, cnt = np.unique(ph, return_counts=True)
            p = int(vals[int(np.argmax(cnt))])
        else:
            p = a % bpb
        first = a + ((p - a) % bpb)
        if first > a and si > 0:
            out.append(a)                     # troca de andamento começa compasso novo
        out.extend(range(first, e, bpb))
    return sorted(set(out))


def dominant_grid(beats, downs, segs, bpb, total, cover=0.8, tol=0.04):
    """Regra do andamento dominante: se um BPM (ou o seu dobro/metade) ocupa >= 80% da música, a música
    é desse BPM do começo ao fim. Ajusta UMA grade regular sem depender do índice das batidas
    (aguenta batida perdida/dobrada da rede) e devolve (beats, downs, bpm) ou None."""
    b = np.asarray(beats, float)
    if len(b) < 24 or not segs:
        return None
    t_end = float(b[-1])
    edges = [float(s["t"]) for s in segs] + [t_end]
    dur = {}
    for i, s in enumerate(segs):
        d = max(0.0, edges[i + 1] - max(edges[i], float(b[0])))
        dur[i] = d
    tot = sum(dur.values()) or 1.0
    best = None
    for i, s in enumerate(segs):
        ref = float(s["bpm"])
        cov = sum(dur[k] for k, s2 in enumerate(segs)
                  if min(abs(float(s2["bpm"]) / ref - m) for m in (1.0, 2.0, 0.5)) < 0.04 * (1 if True else 1))
        if best is None or cov > best[0]:
            best = (cov, ref)
    if best[0] / tot < cover:
        return None
    # BPM do trecho dominante (o mais longo dentro do grupo, sem dobrar)
    ref = max(((dur[k], float(s2["bpm"])) for k, s2 in enumerate(segs)
               if abs(float(s2["bpm"]) / best[1] - 1) < 0.04), default=(0, best[1]))[1]

    def fit(P):
        z = np.exp(2j * np.pi * b / P)
        m = np.mean(z)
        ph = np.angle(m) / (2 * np.pi) * P
        res = (b - ph + P / 2) % P - P / 2
        return abs(m), ph, res

    # refina o período por coerência de fase (grade cheia)
    # ponto de partida: mediana dos intervalos do trecho dominante (a média do trecho pode vir puxada)
    ib = np.diff(b)
    P0 = 60.0 / ref
    near = ib[np.abs(ib / P0 - 1) < 0.08]
    if len(near) > 8:
        P0 = float(np.median(near))
    cands = P0 * np.linspace(0.97, 1.03, 601)
    sc = [fit(P)[0] for P in cands]
    P = float(cands[int(np.argmax(sc))])
    for _ in range(3):         # ajuste fino só com as batidas que já caem na grade
        _, ph, res = fit(P)
        ok = np.abs(res) < tol
        if ok.sum() < 16:
            return None
        k = np.round((b[ok] - ph) / P)
        P, ph = np.polyfit(k, b[ok], 1)
    # BPM cravado (regra 0,75), se a grade redonda ainda encaixar
    def hit(P_, ph_):
        g = np.arange(np.ceil((b[0] - ph_) / P_ - 0.5), np.floor((b[-1] - ph_) / P_ + 0.5) + 1) * P_ + ph_
        idx = np.searchsorted(b, g).clip(1, len(b) - 1)
        dmin = np.minimum(np.abs(b[idx] - g), np.abs(b[idx - 1] - g))
        return float(np.mean(dmin < tol)), g
    h0, g0 = hit(P, ph)
    r = round_bpm(60.0 / P)
    P2 = 60.0 / r
    _, ph2, res2 = fit(P2)
    ok2 = np.abs(res2) < tol
    if ok2.sum() >= 16:
        k2 = np.round((b[ok2] - ph2) / P2)
        ph2 = float(np.median(b[ok2] - k2 * P2))
        h2, g2 = hit(P2, ph2)
        if h2 >= 0.9 * h0:
            P, ph, h0, g0 = P2, ph2, h2, g2
    if os.environ.get("BC_DEBUG"):
        print("dominant_grid", 60.0 / P, "hit", h0, "cov", best[0] / tot)
    if h0 < 0.6:
        return None
    g = g0
    # tempos fortes: a fase mais votada entre os "1" da rede que caem na grade
    votes = np.zeros(bpb)
    for d in downs or []:
        if 0 <= d < len(b):
            j = int(np.argmin(np.abs(g - b[d])))
            if abs(g[j] - b[d]) < tol:
                votes[j % bpb] += 1
    phase = int(np.argmax(votes)) if votes.sum() else 0
    return [float(x) for x in g], list(range(phase, len(g), bpb)), 60.0 / P


# ---------------------------------------------------------------- seções pelos stems (voz e instrumentos)
def stem_sections(feat, downbeats, total, min_bars=4, link_thr=0.55):
    """Seções a partir dos stems:
    - onde a voz canta = verso/refrão; refrão = o trecho cantado cuja melodia mais se repete (e mais forte)
    - sem voz: Introdução (começo), Final (fim), Solo no meio (de violão / de teclado pelo stem dominante)
    feat: {"env": {stem: rms 20/s}, "vchroma": chroma da voz, "lag": deslocamento em quadros}"""
    env, lag, fps = feat["env"], int(feat.get("lag", 0)), 20.0
    D = list(downbeats) + [total]
    nb = len(downbeats)
    if nb < 8 or "vocals" not in env:
        return []

    def bar_mean(x, i):
        a = int(D[i] * fps) - lag
        b = max(int(D[i + 1] * fps) - lag, a + 1)
        a, b = max(0, a), max(0, min(len(x), b))
        return float(x[a:b].mean()) if b > a else 0.0
    E_ = {k: np.array([bar_mean(env[k], i) for i in range(nb)]) for k in env}
    voc = E_["vocals"]
    inst = sum(E_[k] for k in E_ if k != "vocals") + 1e-9
    vr = voc / (voc + inst)
    hi = np.percentile(voc, 90) + 1e-9
    act = (voc > 0.22 * hi) & (vr > 0.10)
    # respiros de 1 compasso dentro do canto não quebram a seção; canto de 1 compasso solto não vira seção
    a2 = act.copy()
    for i in range(1, nb - 1):
        if not act[i] and act[i - 1] and act[i + 1]:
            a2[i] = True
    for i in range(nb):
        if a2[i] and (i == 0 or not a2[i - 1]) and (i == nb - 1 or not a2[i + 1]):
            a2[i] = False
    act = a2

    # blocos contínuos (com voz / sem voz)
    blocks = []
    s = 0
    for i in range(1, nb + 1):
        if i == nb or act[i] != act[s]:
            blocks.append([s, i, bool(act[s])])
            s = i
    # bloco sem voz curto (< 2 compassos) no meio do canto é junta ao anterior
    merged = []
    for b in blocks:
        if merged and (b[1] - b[0] < 2) and not b[2] and b[1] < nb:
            merged[-1][1] = b[1]
        elif merged and merged[-1][2] == b[2]:
            merged[-1][1] = b[1]
        else:
            merged.append(b)
    blocks = merged

    # melodia da voz por compasso (chroma da voz, normalizada)
    vc = feat.get("vchroma")
    C = np.zeros((nb, 12), np.float32)
    if vc is not None:
        for i in range(nb):
            a = int(D[i] * CH_FPS) - int(lag * CH_FPS / fps)
            b = max(int(D[i + 1] * CH_FPS) - int(lag * CH_FPS / fps), a + 1)
            a, b = max(0, a), min(len(vc), b)
            if b > a:
                C[i] = vc[a:b].mean(axis=0)
    C = C - C.mean(axis=0, keepdims=True)
    C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9

    # canto longo: divide onde a melodia muda (novidade entre janelas de 4 compassos)
    L = 4
    out = []
    for b0, b1, v in blocks:
        if not v or b1 - b0 < 2 * min_bars + 2:
            out.append([b0, b1, v])
            continue
        nov = np.zeros(nb)
        for i in range(b0 + min_bars, b1 - min_bars + 1):
            # média da janela (não frase a frase: as frases do mesmo verso mudam, o "clima" não)
            x, y = C[i - L:i].mean(axis=0), C[i:i + L].mean(axis=0)
            nov[i] = 1 - float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))
            nov[i] += abs(np.log((voc[i:i + L].mean() + 1e-9) / (voc[i - L:i].mean() + 1e-9)))
            nov[i] += abs(np.log((inst[i:i + L].mean() + 1e-9) / (inst[i - L:i].mean() + 1e-9)))
        cuts = []
        cand = sorted(range(b0 + min_bars, b1 - min_bars + 1), key=lambda i: -nov[i])
        thr = max(0.25, 0.6 * nov.max())
        for i in cand:
            if nov[i] < thr:
                break
            if all(abs(i - j) >= min_bars for j in cuts + [b0, b1]):
                cuts.append(i)
        edges = [b0] + sorted(cuts) + [b1]
        for k in range(len(edges) - 1):
            out.append([edges[k], edges[k + 1], True])
    blocks = out

    # agrupa os trechos cantados parecidos (melodia + força da voz)
    vi = [k for k, b in enumerate(blocks) if b[2]]
    names = {}
    if vi:
        def sim(a, b):
            m = max(2, min(8, a[1] - a[0], b[1] - b[0]))
            return _seq_sim(C, a[0], b[0], m)
        groups = [[k] for k in vi]
        while True:
            best, bp = -1.0, None
            for x in range(len(groups)):
                for y_ in range(x + 1, len(groups)):
                    sv = float(np.mean([sim(blocks[i], blocks[j]) for i in groups[x] for j in groups[y_]]))
                    if sv > best:
                        best, bp = sv, (x, y_)
            # para quando não há parecidos; mas uma música cantada raramente tem mais de 3 tipos de trecho
            if bp is None or (best < link_thr and (len(groups) <= 3 or best < 0.1)):
                break
            groups[bp[0]] += groups[bp[1]]
            del groups[bp[1]]
        # trecho cantado que ficou sozinho entra no grupo repetido mais parecido (se for razoavelmente parecido)
        multi = [g for g in groups if len(g) >= 2]
        for g in [g for g in groups if len(g) == 1]:
            if not multi:
                break
            sc = [float(np.mean([sim(blocks[g[0]], blocks[j]) for j in m])) for m in multi]
            if max(sc) >= 0.3:
                multi[int(np.argmax(sc))].append(g[0])
                groups.remove(g)
        venergy = lambda k: float(voc[blocks[k][0]:blocks[k][1]].mean())
        rep = [g for g in groups if len(g) >= 2]
        chorus = None
        if rep:
            # refrão: grupo repetido de voz mais forte (desempate: o que mais se repete)
            chorus = max(rep, key=lambda g: (np.mean([venergy(k) for k in g]) / (voc.mean() + 1e-9) + 0.15 * len(g)))
        for g in groups:
            for k in g:
                names[k] = "Refrão" if chorus is not None and g is chorus else "Verso"
        # pré-refrão: trecho cantado curto, diferente, logo antes do refrão e depois de um verso
        for k in vi:
            if names[k] == "Verso" and k + 1 < len(blocks) and names.get(k + 1) == "Refrão" \
                    and k - 1 >= 0 and names.get(k - 1) == "Verso" and blocks[k][1] - blocks[k][0] <= 8:
                names[k] = "Pré-refrão"
    for k, (b0, b1, v) in enumerate(blocks):
        if v:
            continue
        if b0 == 0:
            names[k] = "Introdução"
        elif b1 >= nb:
            names[k] = "Final"
        else:
            sh = {kk: float(E_[kk][b0:b1].mean()) for kk in ("guitar", "piano", "other") if kk in E_}
            top = max(sh, key=sh.get) if sh else "other"
            names[k] = {"guitar": "Solo de violão", "piano": "Solo de teclado"}.get(top, "Solo")
    res = []
    for k, (b0, b1, v) in enumerate(blocks):
        nm = names.get(k, "Verso")
        if res and res[-1]["name"] == nm:          # dois blocos seguidos com o mesmo nome = uma seção só
            res[-1]["bars"] += b1 - b0
            continue
        res.append({"t": float(downbeats[b0]), "name": nm, "cluster": k, "bars": b1 - b0})
    return res


def merge_lyric_sections(lyr, stem_secs, downbeats, total, min_bars=2):
    """lyr: [(segundos, rótulo)] dos trechos cantados (pela letra/Whisper).
    stem_secs: seções pelos stems (delas vêm Introdução / Solo / Final = trechos sem voz).
    Junta tudo, encaixa cada marcação no tempo forte mais próximo e limpa repetições."""
    D = np.asarray(downbeats, float)
    if len(D) < 4:
        return []
    inst = [(s["t"], s["name"]) for s in (stem_secs or []) if s["name"] in ("Introdução", "Final") or s["name"].startswith("Solo")]
    # fim de cada trecho instrumental = início da próxima seção dos stems
    inst_rng = []
    ss = sorted(stem_secs or [], key=lambda s: s["t"])
    for i, s in enumerate(ss):
        if s["name"] in ("Introdução", "Final") or s["name"].startswith("Solo"):
            e = ss[i + 1]["t"] if i + 1 < len(ss) else total
            inst_rng.append((s["t"], e))
    ev = list(inst)
    for t, nm in lyr:
        if any(a + 1.0 < t < e - 1.0 for a, e in inst_rng):
            continue            # "letra" no meio de um trecho sem voz = engano
        ev.append((t, nm))
    if not inst and lyr and lyr[0][0] - D[0] > 4 * (D[1] - D[0]):
        ev.append((float(D[0]), "Introdução"))
    out = []
    bar = float(np.median(np.diff(D)))
    for t, nm in sorted(ev):
        inst_nm = nm in ("Introdução", "Final") or nm.startswith("Solo")
        # a voz costuma entrar com "anacruse" (sílabas antes do 1): se a frase começa depois de 1/4 do
        # compasso, a seção é do compasso seguinte
        k = int(np.argmin(np.abs(D - (t if inst_nm else t + 0.25 * bar))))
        if out and out[-1][2] == nm and not (nm == "Verso" and k - out[-1][0] >= 6):
            continue
        if out and k - out[-1][0] < min_bars:
            if out[-1][2] == "Introdução" or nm.startswith("Solo") or nm == "Final":
                out[-1] = (k, D[k], nm)       # o trecho sem voz manda
            continue
        out.append((k, float(D[k]), nm))
    # seção cantada curta (< 4 compassos) entre duas iguais ("Verso | Refrão | Verso") é engano: some
    changed = True
    while changed:
        changed = False
        for i in range(1, len(out) - 1):
            k, t, nm = out[i]
            if nm in ("Introdução", "Final") or nm.startswith("Solo"):
                continue
            if out[i + 1][0] - k < 4 and out[i - 1][2] == out[i + 1][2]:
                del out[i:i + 2]          # tira ela e a repetição do vizinho
                changed = True
                break
    return [{"t": t, "name": nm, "cluster": -1, "bars": 0} for k, t, nm in out]


def piecewise_grid(beats, downs=None, tol=0.035, min_beats=8, run=4):
    """Mapa de tempo LIMPO a partir das batidas da rede (passos de 20 ms, tropeços nas transições):
    trechos de andamento constante que crescem batida a batida. Batidas tortas são ignoradas no cálculo
    (e puxadas para a grade); o andamento só muda quando as últimas `run` batidas escapam da grade
    TODAS para o mesmo lado (mudança de verdade). Devolve (batidas na grade, trechos [{t, bpm, beat}])."""
    b = np.asarray(beats, float)
    n = len(b)
    out = b.copy()
    segs = []
    i0, anchor = 0, None

    def fit(i0, idx):
        x = (idx - i0).astype(float)
        t = b[idx]
        keep = np.ones(len(idx), bool)
        P = t0 = None
        for _ in range(3):
            xs, ts = x[keep], t[keep]
            if len(xs) < 2:
                break
            if anchor is None:
                P, t0 = np.polyfit(xs, ts, 1)
            else:
                t0 = anchor
                P = float(((ts - t0) @ xs) / (xs @ xs + 1e-12))
            r = t - (t0 + P * x)
            nk = np.abs(r) <= tol
            if nk.sum() < 2 or (nk == keep).all():
                break
            keep = nk
        if P is None:
            P, t0 = 0.5, (t[0] if anchor is None else anchor)
        return P, t0, t - (t0 + P * x)

    while i0 < n - 1:
        end = n - 1
        P, t0, _ = fit(i0, np.arange(i0, min(n, i0 + min_beats)))
        for i in range(i0 + min_beats, n):
            P_, t0_, r = fit(i0, np.arange(i0, i + 1))
            last = r[-run:]
            # mudança de verdade: as últimas batidas fogem todas para o mesmo lado
            if len(last) == run and (np.all(last > tol) or np.all(last < -tol)):
                end = i - run          # o trecho vai até antes da 1a batida que fugiu
                break
            P, t0 = P_, t0_
        if end <= i0:
            end = min(n - 1, i0 + 1)
        idx = np.arange(i0, end + 1)
        P, t0, _ = fit(i0, idx)
        out[idx] = t0 + P * (idx - i0)
        segs.append({"t": float(out[i0]), "bpm": float(60.0 / P), "beat": int(i0)})
        if end >= n - 1:
            break
        anchor = float(out[end])
        i0 = end
    # trecho curto (< min_beats) no fim ou com andamento absurdo vira parte do vizinho
    clean = []
    for k, s in enumerate(segs):
        nb_ = (segs[k + 1]["beat"] if k + 1 < len(segs) else n - 1) - s["beat"]
        if clean and (nb_ < min_beats or abs(np.log(s["bpm"] / clean[-1]["bpm"])) > np.log(1.8)):
            continue
        if clean and abs(s["bpm"] / clean[-1]["bpm"] - 1) < 0.003:
            continue
        clean.append(s)
    # recalcula as batidas pelos trechos que ficaram (continuidade)
    t_cur = float(out[0])
    for k, s in enumerate(clean):
        a_ = s["beat"]
        e_ = clean[k + 1]["beat"] if k + 1 < len(clean) else n - 1
        P = 60.0 / s["bpm"]
        if k == len(clean) - 1:
            e_ = n - 1
        idx = np.arange(a_, e_ + 1)
        out[idx] = t_cur + P * (idx - a_)
        t_cur = float(out[e_])
    clean[0]["t"] = 0.0
    for s in clean[1:]:
        s["t"] = float(out[s["beat"]])
    return [float(x) for x in out], clean


def clean_beats(beats, win=8):
    """Conserta tropeços curtos da rede: batida a mais (intervalo pela metade) sai,
    batida que faltou (intervalo dobrado) entra no meio. Usa a mediana local dos intervalos."""
    b = list(map(float, beats))
    for _ in range(3):
        if len(b) < 2 * win:
            break
        ib = np.diff(b)
        med = np.array([np.median(ib[max(0, i - win):i + win + 1]) for i in range(len(ib))])
        out = [b[0]]
        i = 1
        changed = False
        while i < len(b):
            gap = b[i] - out[-1]
            m = med[min(i - 1, len(med) - 1)]
            if gap < 0.6 * m and i + 1 < len(b) and abs((b[i + 1] - out[-1]) / m - 1) < 0.3:
                i += 1                      # batida a mais: pula
                changed = True
                continue
            if 1.7 * m < gap < 2.3 * m:
                out.append(out[-1] + gap / 2)   # faltou uma batida
                changed = True
            out.append(b[i])
            i += 1
        b = out
        if not changed:
            break
    return b


def track_beats(beats, win=0.3, hist=4, max_step=0.12):
    """Seguidor de batidas sobre a saída da rede: a partir da 1a batida, procura a próxima perto de
    onde ela deveria cair (±30% do intervalo). Batida a mais é ignorada, batida que faltou é preenchida,
    o andamento se adapta aos poucos (no máx. 12% por batida, então não "pula de oitava")."""
    b = np.asarray(beats, float)
    if len(b) < 8:
        return list(map(float, b))
    ib = np.diff(b[:min(len(b), 17)])
    P = float(np.median(ib))
    out = [float(b[0])]
    real = [True]
    j = 1
    while True:
        exp = out[-1] + P
        if exp > b[-1] + 0.5 * P:
            break
        while j < len(b) and b[j] < exp - win * P:
            j += 1
        cand = [k for k in (j - 1, j, j + 1) if 0 <= k < len(b) and abs(b[k] - exp) <= win * P and b[k] > out[-1] + 0.4 * P]
        if cand:
            k = min(cand, key=lambda k: abs(b[k] - exp))
            out.append(float(b[k]))
            real.append(True)
            j = k + 1
        else:
            out.append(float(exp))
            real.append(False)
        # andamento local: mediana dos últimos intervalos entre batidas reais
        ivs = [out[i] - out[i - 1] for i in range(len(out) - 1, max(0, len(out) - 1 - hist), -1) if real[i] and real[i - 1]]
        if len(ivs) >= 2:
            Pn = float(np.median(ivs))
            P = float(np.clip(Pn, P * (1 - max_step), P * (1 + max_step)))
    return out


def _coherent_fit(b, ref_bpm, tol=0.04):
    """grade regular (período, fase) que melhor encaixa nas batidas b, sem depender da contagem
    (aguenta batida perdida ou a mais). Devolve (P, fase, acerto 0-1)."""
    b = np.asarray(b, float)
    if len(b) < 4:
        return 60.0 / ref_bpm, float(b[0]) if len(b) else 0.0, 0.0
    ib = np.diff(b)
    P0 = 60.0 / ref_bpm
    near = ib[np.abs(ib / P0 - 1) < 0.08]
    if len(near) > 4:
        P0 = float(np.median(near))
    best = (-1, P0)
    for P in P0 * np.linspace(0.97, 1.03, 241):
        m = abs(np.mean(np.exp(2j * np.pi * b / P)))
        if m > best[0]:
            best = (m, P)
    P = best[1]
    ph = np.angle(np.mean(np.exp(2j * np.pi * b / P))) / (2 * np.pi) * P
    for _ in range(3):
        res = (b - ph + P / 2) % P - P / 2
        ok = np.abs(res) < tol
        if ok.sum() < 4:
            break
        k = np.round((b[ok] - ph) / P)
        P, ph = np.polyfit(k, b[ok], 1)
    res = (b - ph + P / 2) % P - P / 2
    return float(P), float(ph), float(np.mean(np.abs(res) < tol))


def sectional_grid(beats, segs, total):
    """Clique FIXO por trecho: cada trecho de andamento (90 / 125 / ...) vira uma grade regular,
    no BPM redondo (regra do 0,75) quando a grade redonda encaixa tão bem quanto. Não segue a
    oscilação do ao vivo (para isso existe o Quantizar). Devolve (batidas, trechos [{t, bpm}])."""
    b = np.asarray(beats, float)
    edges = [float(s["t"]) for s in segs] + [max(total, float(b[-1]) + 1)]
    grids, out_segs = [], []
    for k, s in enumerate(segs):
        a, e = edges[k], edges[k + 1]
        sub = b[(b >= a - 0.05) & (b < e)]
        if len(sub) < 4:
            continue
        P, ph, h = _coherent_fit(sub, float(s["bpm"]))
        r = round_bpm(60.0 / P)
        P2 = 60.0 / r
        _, ph2, h2 = _coherent_fit(sub, r) if False else (None, None, None)
        res2 = (sub - ph + P2 / 2) % P2 - P2 / 2
        ph2 = ph + float(np.median(res2[np.abs(res2) < 0.06])) if np.any(np.abs(res2) < 0.06) else ph
        res2 = (sub - ph2 + P2 / 2) % P2 - P2 / 2
        h2 = float(np.mean(np.abs(res2) < 0.04))
        if h2 >= 0.9 * h:
            P, ph = P2, ph2
        k0 = np.ceil((sub[0] - ph) / P - 0.5)
        k1 = np.floor((sub[-1] - ph) / P + 0.5)
        g = ph + P * np.arange(k0, k1 + 1)
        grids.append(g)
        out_segs.append({"t": float(g[0]), "bpm": float(60.0 / P)})
    if not grids:
        return list(map(float, b)), segs
    allb = list(grids[0])
    for k in range(1, len(grids)):
        g = grids[k]
        Pp = 60.0 / out_segs[k - 1]["bpm"]
        Pn = 60.0 / out_segs[k]["bpm"]
        # emenda: a grade nova começa na 1a batida dela depois da última da anterior (pode cair no tempo 2)
        g = g[g > allb[-1] + 0.6 * min(Pp, Pn)]
        while len(allb) > 1 and g.size and allb[-1] > g[0] - 0.6 * min(Pp, Pn):
            allb.pop()
        if g.size:
            out_segs[k]["t"] = float(g[0])
            allb.extend(g.tolist())
    out_segs[0]["t"] = 0.0
    return [float(x) for x in allb], out_segs
