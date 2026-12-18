"""Letra da música para reconhecer verso / refrão.
1) LRCLIB (banco aberto de letras sincronizadas: cada linha com o seu tempo)
2) estrofes que se repetem = refrão
3) os tempos da letra são encaixados na voz separada (stems) — versões ao vivo vêm deslocadas/mais lentas
4) se não encaixar (ou só houver letra sem tempo, ou nenhuma letra): Whisper ouve a voz e diz quando cada trecho é cantado."""
import json
import os
import re
import ssl
import subprocess
import unicodedata
import urllib.parse
import urllib.request

import numpy as np

UA = "AuroraBeat (app local de ensaio)"


# ------------------------------------------------------------------ texto
def _ascii(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def words(s):
    return re.findall(r"[a-z0-9]+", _ascii(s).lower())


def clean_title(name):
    """'Panda, Ícaro e Gilmar - Baqueado [ DVD ... ] - BPM original' -> ('Panda, Ícaro e Gilmar', 'Baqueado')"""
    s = re.sub(r"\[.*?\]|\(.*?\)|【.*?】", " ", name)
    s = re.sub(r"(?i)\s-\s(bpm original|quantizado|\d+(\.\d+)? bpm)\s*$", " ", s)
    s = re.sub(r"(?i)\b(official|oficial|video|v[ií]deo|clipe|clip|lyric[s]?|audio|áudio|ao vivo|live|dvd|hd|4k)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" -|")
    parts = [p.strip() for p in re.split(r"\s[-–|]\s", s) if p.strip()]
    if len(parts) >= 2:
        return parts[0], parts[1]
    return "", s


# ------------------------------------------------------------------ LRCLIB
def _get(url, timeout=15):
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, context=ctx, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def search(name, duration):
    """procura no LRCLIB; devolve o melhor resultado (prefere letra sincronizada e duração parecida) ou None"""
    artist, title = clean_title(name)
    queries = []
    if artist and title:
        queries.append({"track_name": title, "artist_name": artist})
        queries.append({"track_name": artist, "artist_name": title})     # "MÚSICA - Artista"
    if title:
        queries.append({"q": (artist + " " + title).strip()})
        queries.append({"track_name": title})
    seen, results = set(), []
    fails = 0
    for q in queries:
        try:
            res = _get("https://lrclib.net/api/search?" + urllib.parse.urlencode(q))
        except Exception:
            fails += 1
            continue
        for r in res or []:
            if r.get("id") in seen or r.get("instrumental"):
                continue
            seen.add(r.get("id"))
            results.append(r)
        if any(r.get("syncedLyrics") for r in results):
            break
    if not results:
        if queries and fails == len(queries):
            raise RuntimeError("sem conexão com o LRCLIB")
        return None
    tw = set(words(title)) | set(words(artist))

    def score(r):
        s = 0.0
        if r.get("syncedLyrics"):
            s += 2.0
        if r.get("plainLyrics"):
            s += 0.5
        d = r.get("duration") or 0
        s -= min(3.0, abs(d - duration) / 20.0) if d else 1.0
        nw = set(words(r.get("trackName") or ""))
        if tw:
            s += len(tw & nw) / float(len(tw))
        return s
    best = max(results, key=score)
    if tw and not (tw & set(words((best.get("trackName") or "") + " " + (best.get("artistName") or "")))):
        return None
    return best


def parse_lrc(text):
    """[(segundos, texto)] — linhas vazias marcam pausa/troca de estrofe"""
    out = []
    for line in (text or "").splitlines():
        tags = re.findall(r"\[(\d+):(\d+(?:\.\d+)?)\]", line)
        txt = re.sub(r"\[[^\]]*\]", "", line).strip()
        for m, s in tags:
            out.append((int(m) * 60 + float(s), txt))
    out.sort(key=lambda x: x[0])
    return out


# ------------------------------------------------------------------ estrofes e rótulos
def _line_eq(a, b):
    wa, wb = set(words(a)), set(words(b))
    if not wa or not wb:
        return False
    return len(wa & wb) / float(len(wa | wb)) >= 0.6


def stanzas_from_lrc(lines):
    """agrupa as linhas em estrofes: quebra em linha vazia ou numa pausa grande"""
    sung = [(t, x) for t, x in lines if x]
    if len(sung) < 4:
        return []
    gaps = np.diff([t for t, _ in sung])
    med = float(np.median(gaps)) if len(gaps) else 3.0
    big = max(5.0, 2.2 * med)
    st, cur = [], None
    empties = set(round(t, 2) for t, x in lines if not x)
    for i, (t, x) in enumerate(sung):
        brk = cur is None
        if cur is not None:
            prev_t = sung[i - 1][0]
            if t - prev_t > big or any(prev_t < e <= t for e in empties):
                brk = True
        if brk:
            cur = {"start": t, "lines": [], "times": []}
            st.append(cur)
        cur["lines"].append(x)
        cur["times"].append(t)
    for i, s in enumerate(st):
        nxt = st[i + 1]["start"] if i + 1 < len(st) else s["times"][-1] + max(3.0, med)
        s["end"] = min(nxt, s["times"][-1] + max(3.0, 1.5 * med))
    return st


def stanzas_from_plain(text):
    st, cur = [], []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            if cur:
                st.append({"lines": cur})
            cur = []
        else:
            cur.append(line)
    if cur:
        st.append({"lines": cur})
    return st


def label_stanzas(st):
    """refrão = a estrofe (texto) que mais se repete; pré-refrão = estrofe curta que vem sempre antes dele"""
    n = len(st)
    if not n:
        return []

    def sim(a, b):
        la, lb = st[a]["lines"], st[b]["lines"]
        hit = sum(1 for x in la if any(_line_eq(x, y) for y in lb))
        return hit / float(min(len(la), len(lb)))
    grp = [-1] * n
    g = 0
    for i in range(n):
        if grp[i] >= 0:
            continue
        grp[i] = g
        for j in range(i + 1, n):
            if grp[j] < 0 and sim(i, j) >= 0.6:
                grp[j] = g
        g += 1
    count = {k: grp.count(k) for k in set(grp)}
    # linhas que se repetem muitas vezes na música toda (o "gancho") ajudam a achar o refrão
    allines = [x for s in st for x in s["lines"]]
    rep_line = lambda x: sum(1 for y in allines if _line_eq(x, y))

    def gscore(k):
        members = [i for i in range(n) if grp[i] == k]
        hook = np.mean([rep_line(x) for i in members for x in st[i]["lines"]])
        return count[k] + 0.3 * hook
    reps = [k for k in count if count[k] >= 2]
    chorus = max(reps, key=gscore) if reps else None
    names = []
    for i in range(n):
        names.append("Refrão" if grp[i] == chorus else "Verso")
    for i in range(1, n - 1):
        if names[i] == "Verso" and names[i + 1] == "Refrão" and names[i - 1] == "Verso" \
                and len(st[i]["lines"]) <= 4 and count[grp[i]] >= 2:
            names[i] = "Pré-refrão"
    return names


# ------------------------------------------------------------------ encaixe dos tempos da letra na voz
def gaps_from_lrc(lines, min_gap=6.0):
    """trechos sem canto na letra sincronizada (linha vazia seguida de um bom tempo sem letra):
    [(segundos, "Solo" | "Final")]. Gritinho solto no meio ("Sou seu embaixador, bebê") não conta."""
    sung = [(t, x) for t, x in lines if x and words(x)]
    if len(sung) < 4:
        return []
    cnt = {x: sum(1 for _, y in sung if _line_eq(x, y)) for _, x in sung}
    real = [t for t, x in sung if not (cnt[x] == 1 and len(words(x)) <= 4) and set(words(x)) - FILL]
    out = []
    blanks = [t for t, x in lines if not (x and words(x))]
    for b in blanks:
        if not real or b < real[0]:
            continue
        nxt = [t for t in real if t > b]
        if not nxt:
            out.append((b, "Final"))
            break
        if nxt[0] - b >= min_gap and not any(o[0] < b < o[0] + min_gap for o in out):
            prev = [t for t in real if t < b]
            if prev and b - prev[-1] < 1.0:      # linha vazia colada na anterior: ainda é o fim da frase
                continue
            out.append((b, "Solo"))
    return out


def vocal_activity(env_voc, fps=20.0):
    x = np.asarray(env_voc, float)
    hi = np.percentile(x, 90) + 1e-9
    a = (x > 0.22 * hi).astype(float)
    k = int(fps * 0.5)
    if k > 1:
        a = np.convolve(a, np.ones(k) / k, mode="same")
    return a


def align_lrc(stanzas, act, fps=20.0, lag_frames=0):
    """acha escala (andamento) e deslocamento que levam os tempos da letra para o áudio.
    devolve (escala, deslocamento_s, nota 0-1)"""
    n = len(act)
    if n < fps * 20 or not stanzas:
        return 1.0, 0.0, 0.0
    a = act - act.mean()
    best = (1.0, 0.0, -1.0)
    for sc in np.linspace(0.92, 1.08, 33):
        lrc = np.zeros(n)
        for s in stanzas:
            for i, t in enumerate(s["times"]):
                t2 = s["times"][i + 1] if i + 1 < len(s["times"]) else s["end"]
                a0, a1 = int(t * sc * fps) + lag_frames, int(t2 * sc * fps) + lag_frames
                a0, a1 = max(0, a0), min(n, a1)
                if a1 > a0:
                    lrc[a0:a1] = 1.0
        if lrc.sum() < fps * 5:
            continue
        l = lrc - lrc.mean()
        # correlação para todos os deslocamentos de uma vez (FFT); até ±40 s
        N = 1 << int(np.ceil(np.log2(2 * n)))
        cc = np.fft.irfft(np.fft.rfft(a, N) * np.conj(np.fft.rfft(l, N)), N)
        maxlag = int(40 * fps)
        lags = np.concatenate([np.arange(0, maxlag + 1), np.arange(-maxlag, 0)])
        vals = np.concatenate([cc[:maxlag + 1], cc[-maxlag:]])
        k = int(np.argmax(vals))
        corr = vals[k] / (np.linalg.norm(a) * np.linalg.norm(l) + 1e-9)
        if corr > best[2]:
            best = (float(sc), float(lags[k] / fps), float(corr))
    # ajuste fino: o começo de cada linha cai onde a voz ENTRA (subida da atividade), ±1 s e ±1% de andamento
    sc, off, q = best
    on = (act > 0.5).astype(float)
    rise = np.maximum(0.0, np.diff(on, prepend=on[0]))
    rise = np.convolve(rise, np.ones(3), mode="same")          # tolerância de ±1 quadro (50 ms)
    starts = np.array([t for s in stanzas for t in s["times"]])
    bo, bs, bv = off, sc, -1.0
    for s2 in np.arange(sc - 0.01, sc + 0.01001, 0.0025):
        for d in np.arange(-1.0, 1.0001, 0.05):
            idx = np.round((starts * s2 + off + d) * fps).astype(int) + lag_frames
            idx = idx[(idx >= 0) & (idx < n)]
            v = float(rise[idx].sum())
            if v > bv + 1e-9:
                bv, bo, bs = v, off + d, s2
    sc = bs
    return sc, float(bo), q


# ------------------------------------------------------------------ Whisper (ouve a voz separada)
def _low_priority():
    """roda com prioridade baixa: o app continua tocando liso enquanto o Whisper/Demucs trabalham"""
    try:
        os.nice(10)
    except Exception:
        pass

def whisper_ready(libdir):
    return os.path.isdir(os.path.join(libdir, "whisper"))


def install_whisper(sep_python, uv, libdir, progress=None):
    """instala o Whisper numa pasta do AuroraBeat, usando o Python do Separador (que já tem torch).
    Não mexe no Separador."""
    if whisper_ready(libdir):
        return True
    if not (sep_python and uv and os.path.exists(uv)):
        raise RuntimeError("Para o Whisper preciso do Separador de Stems instalado (~/SeparadorStems).")
    if progress:
        progress(0.05, "Instalando o Whisper (só na primeira vez, uns minutos)...")
    os.makedirs(libdir, exist_ok=True)
    cmd = [uv, "pip", "install", "--quiet", "--python", sep_python, "--target", libdir, "--no-deps",
           "openai-whisper", "tiktoken", "more-itertools", "regex"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if p.returncode != 0 or not whisper_ready(libdir):
        raise RuntimeError("Não consegui instalar o Whisper: " + (p.stderr or p.stdout)[-300:])
    return True


def transcribe(sep_python, libdir, wav16, out_json, model="small", progress=None):
    helper = os.path.join(os.path.dirname(os.path.abspath(__file__)), "whisper_helper.py")
    env = dict(os.environ)
    env["PYTHONPATH"] = libdir + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONWARNINGS"] = "ignore"
    rp = os.path.join(os.path.dirname(wav16), "voz_trechos.json")
    p = subprocess.Popen([sep_python, helper, wav16, out_json, model] + ([rp] if os.path.exists(rp) else []),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                         preexec_fn=_low_priority)
    tail = []
    for line in p.stdout:
        line = line.strip()
        m = re.match(r"PROG ([\d.]+)", line)
        if m:
            if progress:
                progress(float(m.group(1)) / 100.0, None)
        elif line:
            tail = (tail + [line])[-4:]
    p.wait()
    if p.returncode != 0 or not os.path.exists(out_json):
        raise RuntimeError("O Whisper falhou: " + " | ".join(tail)[-400:])
    with open(out_json, encoding="utf-8") as f:
        return json.load(f)


def label_whisper(segs, stanzas=None, names=None):
    """segs: [{start,end,text}]. Com letra: cada trecho ouvido recebe o rótulo da estrofe mais parecida.
    Sem letra: trechos de texto que se repetem = refrão. devolve [(início, rótulo)]"""
    segs = [s for s in segs if words(s.get("text", ""))]
    if not segs:
        return []
    labs = []
    if stanzas and names:
        # palavras por RÓTULO, com peso pela raridade: "eu", "você", "amor" aparecem em tudo e quase não contam
        labels = sorted(set(names))
        bag = {lb: set(w for s, nm in zip(stanzas, names) if nm == lb for x in s["lines"] for w in words(x)) for lb in labels}
        df = {}
        for lb in labels:
            for w in bag[lb]:
                df[w] = df.get(w, 0) + 1
        idf = lambda w: np.log(1.0 + len(labels) / float(df.get(w, 0) + 0.5))
        for s in segs:
            ws = set(w for w in words(s["text"]) if len(w) > 2)
            tot = sum(idf(w) for w in ws) + 1e-9
            sc = sorted(((sum(idf(w) for w in ws & bag[lb]) / tot, lb) for lb in labels), reverse=True)
            ok = sc and sc[0][0] >= 0.3 and (len(sc) < 2 or sc[0][0] - sc[1][0] >= 0.08)
            labs.append(sc[0][1] if ok else None)
    else:
        n = len(segs)
        W = [set(words(s["text"])) for s in segs]
        rep = []
        for i in range(n):
            c = sum(1 for j in range(n) if j != i and abs(segs[j]["start"] - segs[i]["start"]) > 15
                    and len(W[i] & W[j]) / float(len(W[i] | W[j]) + 1e-9) >= 0.5)
            rep.append(c)
        thr = max(1, int(np.percentile(rep, 70))) if rep else 1
        labs = ["Refrão" if r >= thr else "Verso" for r in rep]
    # um rótulo solto (1 trecho só) no meio de outro igual dos dois lados é engano: fica o dos vizinhos
    for i in range(1, len(labs) - 1):
        p_ = next((labs[k] for k in range(i - 1, -1, -1) if labs[k]), None)
        n_ = next((labs[k] for k in range(i + 1, len(labs)) if labs[k]), None)
        if labs[i] and p_ and p_ == n_ and labs[i] != p_:
            labs[i] = p_
    # preenche os sem rótulo com o vizinho anterior e junta os iguais
    out, last = [], None
    for s, lb in zip(segs, labs):
        lb = lb or last or "Verso"
        if lb != last:
            out.append((float(s["start"]), lb))
            last = lb
    return out


FILL = set("ah ahh oh ohh uh eh ei oi ai ui vai la na ha he hey ie io o e a u ô ê".split())


def sections_from_lines(lines):
    """Rótulo linha a linha pela repetição (as letras quase nunca têm linha em branco):
    linha que mais se repete na música = refrão; trecho curto repetido logo antes do refrão = pré-refrão.
    lines: [(segundos, texto)]. devolve (trechos no formato de estrofe, rótulos)"""
    sung = [(t, x) for t, x in lines if x and words(x)]
    n = len(sung)
    if n < 4:
        return [], []
    cnt = [sum(1 for _, y in sung if _line_eq(x, y)) for _, x in sung]
    mx = max(cnt)
    if mx < 2:
        lab = ["Verso"] * n
    else:
        # refrão = o que mais se repete; um verso que volta 2x numa música com refrão 3x NÃO é refrão
        thr = max(2, int(np.ceil(0.75 * mx))) if mx >= 3 else 2
        lab = ["Refrão" if c >= thr else "Verso" for c in cnt]
        # o refrão continua PARA FRENTE: linha repetida que, em toda vez que aparece, vem logo depois
        # de uma linha do refrão também é refrão (refrão com partes que se repetem menos)
        changed = True
        while changed:
            changed = False
            for i in range(1, n):
                if lab[i] == "Refrão" or cnt[i] < 2 or lab[i - 1] != "Refrão":
                    continue
                occ = [j for j in range(n) if _line_eq(sung[j][1], sung[i][1])]
                if all(j > 0 and (lab[j - 1] == "Refrão" or _line_eq(sung[j - 1][1], sung[i - 1][1])) for j in occ):
                    for j in occ:
                        lab[j] = "Refrão"
                    changed = True
        # linha solta diferente no meio do refrão (variação da letra) continua sendo refrão
        for i in range(1, n - 1):
            if lab[i] != "Refrão" and lab[i - 1] == "Refrão" and lab[i + 1] == "Refrão":
                lab[i] = "Refrão"
        # variação de uma linha do refrão ("Baqueado de tanto chorar" ~ "Me acabando de tanto chorar")
        ch = [x for (t, x), lb in zip(sung, lab) if lb == "Refrão"]
        for i in range(n):
            if lab[i] != "Refrão" and i > 0 and lab[i - 1] == "Refrão":
                wi = set(words(sung[i][1]))
                if any(len(wi & set(words(y))) / float(len(wi | set(words(y))) + 1e-9) >= 0.4 for y in ch):
                    lab[i] = "Refrão"
    filler_i = lambda i: (len(set(words(sung[i][1])) - FILL) == 0) or (cnt[i] == 1 and len(words(sung[i][1])) <= 3)
    if mx < 2:
        filler_i = lambda i: False
    # cacos ("ah, ah", "vai", nome da dupla, "ô, ô") ficam com o rótulo da linha anterior
    for i in range(1, n):
        if filler_i(i) and lab[i] != "Refrão":
            lab[i] = lab[i - 1]
    # trechos: linhas seguidas com o mesmo rótulo (no verso, separa o que se repete do que não se repete)
    runs = []
    for i in range(n):
        # muito tempo sem letra (solo) entre duas linhas: começa trecho novo, mesmo com o mesmo rótulo
        gap = sung[i][0] - sung[i - 1][0] if i > 0 else 0.0
        blank = i > 0 and any(sung[i - 1][0] < t < sung[i][0] for t, x in lines if not (x and words(x)))
        brk = i > 0 and not filler_i(i) and (gap > 16.0 or (gap > 12.0 and blank))
        if runs and not brk and runs[-1]["lab"] == lab[i] and (lab[i] == "Refrão" or runs[-1]["rep"] == (cnt[i] >= 2) or filler_i(i)):
            runs[-1]["idx"].append(i)
        else:
            runs.append({"lab": lab[i], "idx": [i], "rep": cnt[i] >= 2, "brk": brk})
    # trecho repetido comprido (5+ linhas) colado no refrão: as 2 últimas linhas são o pré-refrão
    k = 0
    while k < len(runs) - 1:
        r = runs[k]
        if r["lab"] == "Verso" and r["rep"] and runs[k + 1]["lab"] == "Refrão" and len(r["idx"]) >= 5:
            runs.insert(k + 1, {"lab": "Pré-refrão", "idx": r["idx"][-2:], "rep": True})
            r["idx"] = r["idx"][:-2]
            k += 1
        k += 1
    # pré-refrão: trecho curto (<= 4 linhas) que se repete e vem logo antes de um refrão
    for k in range(len(runs) - 1):
        r = runs[k]
        if r["lab"] == "Verso" and runs[k + 1]["lab"] == "Refrão" and len(r["idx"]) <= 4 \
                and min(cnt[i] for i in r["idx"]) >= 2 and k > 0 and runs[k - 1]["lab"] == "Verso":
            r["lab"] = "Pré-refrão"
    # o mesmo texto do pré-refrão, em outro lugar da música, também é pré-refrão
    pre_lines = [sung[i][1] for r in runs if r["lab"] == "Pré-refrão" for i in r["idx"]]
    for r in runs:
        if r["lab"] == "Verso" and pre_lines and \
                sum(1 for i in r["idx"] if any(_line_eq(sung[i][1], y) for y in pre_lines)) >= 0.6 * len(r["idx"]):
            r["lab"] = "Pré-refrão"
    # caquinhos ("ah, ah", "vai", nome da dupla) de até 2 linhas que não se repetem: juntam no trecho anterior
    merged = []
    for r in runs:
        if merged and not r.get("brk") and len(r["idx"]) <= 2 and r["lab"] == "Verso" and max(cnt[i] for i in r["idx"]) <= 3 \
                and merged[-1]["lab"] != "Verso":
            merged[-1]["idx"] += r["idx"]
            continue
        if merged and merged[-1]["lab"] == r["lab"] and not r.get("brk"):
            # verso novo (que volta depois) logo após um verso que não volta: são 2 versos, marca os dois
            if r["lab"] == "Verso" and len(r["idx"]) >= 3 and len(merged[-1]["idx"]) >= 3 \
                    and r.get("rep") != merged[-1].get("rep"):
                merged.append(r)
                continue
            merged[-1]["idx"] += r["idx"]
            continue
        merged.append(r)
    st, names = [], []
    gaps = np.diff([t for t, _ in sung])
    med = float(np.median(gaps)) if len(gaps) else 3.0
    for k, r in enumerate(merged):
        times = [sung[i][0] for i in r["idx"]]
        nxt = sung[merged[k + 1]["idx"][0]][0] if k + 1 < len(merged) else times[-1] + max(3.0, med)
        st.append({"start": times[0], "end": min(nxt, times[-1] + max(3.0, 1.5 * med)), "times": times,
                   "lines": [sung[i][1] for i in r["idx"]]})
        names.append(r["lab"])
    return st, names
