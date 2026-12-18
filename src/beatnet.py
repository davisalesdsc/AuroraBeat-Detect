"""Rastreio de batidas por rede neural (Beat This!, CPJKU 2024, licença MIT).

A rede recebe um espectrograma log-mel (50 quadros por segundo, 128 bandas) e devolve, para cada
quadro, a chance de ser uma batida e de ser um "1" (tempo forte). Aqui ficam só o pré-processamento,
a execução do modelo ONNX (onnxruntime) e a escolha dos picos, seguindo o código de referência
(github.com/CPJKU/beat_this). O arquivo do modelo (beat_this_final0.onnx) fica em ~/AuroraBeat/modelos/.
"""
import os
import numpy as np

SR = 22050
N_FFT = 1024
HOP = 441            # 50 quadros por segundo
N_MELS = 128
F_MIN, F_MAX = 30.0, 11000.0
FPS = SR / HOP
CHUNK, BORDER = 1500, 6

MODEL_NAME = "beat_this_final0.onnx"
_session = None
_session_path = None


def model_dirs(home):
    here = os.path.dirname(os.path.abspath(__file__))
    return [os.path.join(home, "modelos"), os.path.join(here, "modelos"), os.path.join(here, "ia"), here]


def find_model(home):
    for d in model_dirs(home):
        p = os.path.join(d, MODEL_NAME)
        if os.path.isfile(p):
            return p
    return None


def available(home):
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        return False
    return find_model(home) is not None


# ------------------------------------------------------------ log-mel
def _hz_to_mel(f):
    f = np.asarray(f, dtype=np.float64)
    f_sp = 200.0 / 3
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-9) / min_log_hz) / logstep, f / f_sp)


def _mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    f_sp = 200.0 / 3
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


_fb = None


def _filterbank():
    """filtros mel iguais aos do torchaudio (escala slaney, sem normalização de área)"""
    global _fb
    if _fb is None:
        n_freqs = N_FFT // 2 + 1
        all_freqs = np.linspace(0, SR / 2, n_freqs)
        m_pts = np.linspace(_hz_to_mel(F_MIN), _hz_to_mel(F_MAX), N_MELS + 2)
        f_pts = _mel_to_hz(m_pts)
        f_diff = f_pts[1:] - f_pts[:-1]
        slopes = f_pts[None, :] - all_freqs[:, None]
        down = -slopes[:, :-2] / f_diff[:-1]
        up = slopes[:, 2:] / f_diff[1:]
        _fb = np.maximum(0.0, np.minimum(down, up)).astype(np.float32)
    return _fb


def stft_mag(y):
    """magnitude do STFT (quadros, 513), normalizada por sqrt(n_fft) como no torchaudio.
    O modelo ONNX exportado já traz o filtro mel e o log dentro do grafo."""
    y = np.asarray(y, dtype=np.float32)
    pad = N_FFT // 2
    yp = np.pad(y, (pad, pad), mode="reflect")
    nfr = 1 + (len(yp) - N_FFT) // HOP
    win = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
    out = np.zeros((nfr, N_FFT // 2 + 1), dtype=np.float32)
    for s in range(0, nfr, 2048):
        e = min(nfr, s + 2048)
        idx = np.arange(s, e)[:, None] * HOP + np.arange(N_FFT)[None, :]
        out[s:e] = np.abs(np.fft.rfft(yp[idx] * win, axis=1)).astype(np.float32) / np.sqrt(N_FFT)
    return out


def log_mel(y):
    """y: mono, 22050 Hz. devolve (quadros, 128)"""
    y = np.asarray(y, dtype=np.float32)
    pad = N_FFT // 2
    yp = np.pad(y, (pad, pad), mode="reflect")
    nfr = 1 + (len(yp) - N_FFT) // HOP
    win = np.hanning(N_FFT + 1)[:-1].astype(np.float32)      # janela hann periódica (como o torch)
    fb = _filterbank()
    out = np.zeros((nfr, N_MELS), dtype=np.float32)
    step = 2048
    for s in range(0, nfr, step):
        e = min(nfr, s + step)
        idx = np.arange(s, e)[:, None] * HOP + np.arange(N_FFT)[None, :]
        mag = np.abs(np.fft.rfft(yp[idx] * win, axis=1)).astype(np.float32) / np.sqrt(N_FFT)   # normalized="frame_length"
        out[s:e] = mag @ fb
    return np.log1p(1000.0 * out)


# ------------------------------------------------------------ modelo
def _open(path):
    global _session, _session_path
    if _session is not None and _session_path == path:
        return _session
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    _session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    _session_path = path
    return _session


def _run_chunk(sess, chunk):
    inp = sess.get_inputs()[0]
    x = chunk[None].astype(np.float32)
    outs = sess.run(None, {inp.name: x})
    names = [o.name.lower() for o in sess.get_outputs()]
    if len(outs) >= 2:
        b, d = outs[0], outs[1]
        for n, o in zip(names, outs):          # pelo nome, se tiver
            if "down" in n:
                d = o
            elif "beat" in n and "down" not in n:
                b = o
    else:
        o = outs[0]
        if o.ndim == 3 and o.shape[-1] == 2:
            b, d = o[..., 0], o[..., 1]
        elif o.ndim == 3 and o.shape[1] == 2:
            b, d = o[:, 0], o[:, 1]
        else:
            b, d = o[0], o[1]
    return np.asarray(b).reshape(-1), np.asarray(d).reshape(-1)


def frames(spect, path):
    """logits por quadro para a música inteira (pedaços de 30 s com sobreposição, como no original)"""
    sess = _open(path)
    n = len(spect)
    fixed = sess.get_inputs()[0].shape[1]
    fixed = int(fixed) if isinstance(fixed, int) and fixed > 2 * BORDER else 0
    chunk = fixed or CHUNK
    starts = np.arange(-BORDER, n - BORDER, chunk - 2 * BORDER)
    if n > chunk - 2 * BORDER:
        starts[-1] = n - (chunk - BORDER)
    res = []
    for st in starts:
        piece = spect[max(st, 0):min(st + chunk, n)]
        left, right = max(0, -st), max(0, min(BORDER, st + chunk - n))
        if left or right:
            piece = np.pad(piece, ((left, right), (0, 0)))
        short = chunk - len(piece) if fixed else 0
        if short > 0:
            piece = np.pad(piece, ((0, short), (0, 0)))
        pb, pd = _run_chunk(sess, piece)
        if short > 0:
            pb, pd = pb[:len(pb) - short], pd[:len(pd) - short]
        res.append((int(st), pb[BORDER:len(pb) - BORDER], pd[BORDER:len(pd) - BORDER]))
    beat = np.full(n, -1000.0, dtype=np.float32)
    down = np.full(n, -1000.0, dtype=np.float32)
    for st, pb, pd in reversed(res):          # "keep_first": o pedaço anterior vence na sobreposição
        lo = st + BORDER
        hi = min(n, lo + len(pb))
        if hi > lo:
            beat[lo:hi] = pb[:hi - lo]
            down[lo:hi] = pd[:hi - lo]
    return beat, down


def _dedup(peaks, width=1):
    res = []
    if len(peaks) == 0:
        return np.array(res)
    p, c = float(peaks[0]), 1
    last = int(peaks[0])
    for q in peaks[1:]:
        q = int(q)
        if q - last <= width:
            c += 1
            p += (q - p) / c
        else:
            res.append(p)
            p, c = float(q), 1
        last = q
    res.append(p)
    return np.array(res)


def pick(beat, down):
    """picos (a cada ±70 ms, chance > 50%) -> tempos em segundos. devolve (batidas, tempos_fortes)"""
    def peaks(x):
        n = len(x)
        pad = np.pad(x, (3, 3), constant_values=-1000.0)
        win = np.stack([pad[i:i + n] for i in range(7)], axis=0).max(axis=0)
        return np.nonzero((x == win) & (x > 0))[0]
    bf, df = _dedup(peaks(beat)), _dedup(peaks(down))
    bt, dt = bf / FPS, df / FPS
    if len(bt):
        dt = np.array([bt[int(np.argmin(np.abs(bt - d)))] for d in dt])
    return bt, np.unique(dt)


def track(y22, home, progress=None):
    """y22: mono em 22050 Hz. devolve (batidas, tempos_fortes) em segundos, ou levanta erro"""
    path = find_model(home)
    if not path:
        raise RuntimeError("modelo da rede de batidas não encontrado")
    if progress:
        progress(0.1, "Rede neural: espectrograma...")
    sess = _open(path)
    nbins = sess.get_inputs()[0].shape[2]
    sp = stft_mag(y22) if nbins == N_FFT // 2 + 1 else log_mel(y22)
    if progress:
        progress(0.3, "Rede neural: lendo as batidas...")
    b, d = frames(sp, path)
    return pick(b, d)
