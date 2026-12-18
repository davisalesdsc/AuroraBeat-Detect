"""AuroraBeat pela linha de comando (usado pelo script do Reaper).
uso: python3 cli.py entrada.wav saida.txt "Nome da música"
Escreve o andamento, as batidas numeradas e as seções em texto simples (o Lua lê linha a linha)."""
import os
import platform
import sys
import traceback

# componentes instalados ao lado do motor, separados por arquitetura (arm64 / x86_64):
# evita misturar com pacotes de outra arquitetura que já estejam no Python do usuário
_LIBS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libs-" + platform.machine())
if os.path.isdir(_LIBS):
    sys.path.insert(0, _LIBS)

if len(sys.argv) > 4 and sys.argv[1] != "--guides":       # o REAPER não redireciona a saída: o motor grava o próprio log
    try:
        sys.stdout = sys.stderr = open(sys.argv[4], "w", buffering=1, encoding="utf-8")
        print("python", sys.version.split()[0], platform.machine(), sys.executable)
    except Exception:
        pass

if len(sys.argv) > 1 and sys.argv[1] == "--check":
    try:
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
        import certifi  # noqa: F401
        import imageio_ffmpeg  # noqa: F401
        print("ok " + platform.machine())
        sys.exit(0)
    except Exception as _e:  # noqa
        root = _e
        while root.__cause__ is not None or (root.__context__ is not None and not root.__suppress_context__):
            root = root.__cause__ or root.__context__
        why = str(root).strip().replace("\n", " ")
        print("falhou: %s | python %s %s | %s" % (why[:230], sys.version.split()[0], platform.machine(), sys.executable))
        sys.exit(1)


def _fim(out, msg):
    base = out[:-4] if out.endswith(".txt") else out
    with open(base + ".fim.txt", "w", encoding="utf-8") as f:
        f.write(msg + "\n")


def _prog(out, p, msg):
    base = out[:-4] if out.endswith(".txt") else out
    try:
        with open(base + ".prog.txt", "w") as f:
            f.write("%d 100\n%s\n" % (int(p * 100), msg))
    except Exception:
        pass


if len(sys.argv) > 2:
    _prog(sys.argv[2], 0.01, "Carregando o motor (python %s)..." % sys.version.split()[0])
try:
    import numpy as np

    import engine as E
    import server as S
except Exception as _e:  # noqa  (falta de componente, versão do Python...)
    traceback.print_exc()
    if len(sys.argv) > 2:
        _fim(sys.argv[2], "Error: não carregou o motor: %s" % str(_e)[:140])
    sys.exit(1)


def number_beats(B, segs):
    """numera as batidas da rede (1 por batida, mesmo se a rede pulou uma) e descarta as duvidosas.
    O andamento esperado vem das seções da análise (BPM redondo de cada trecho): batida que não cai
    perto de um múltiplo inteiro dele (dobrada, trocada, rede perdida) não vira marcador.
    devolve [(tempo, número)]"""
    B = np.asarray(B, float)
    if len(B) < 8:
        return []
    ts = [float(sg["t"]) for sg in segs]
    bp = [float(sg["bpm"]) for sg in segs]

    def exp_ibi(t):
        k = 0
        for q, tt in enumerate(ts):
            if t >= tt - 0.5:
                k = q
        return 60.0 / bp[k]

    marks = [(float(B[0]), 0)]
    for t in B[1:]:
        t0, n0 = marks[-1]
        x = (t - t0) / exp_ibi(t0)
        steps = int(round(x))
        if steps < 1:
            continue
        tol = min(0.45, 0.15 + 0.03 * steps)
        if abs(x - steps) <= tol:
            marks.append((float(t), n0 + steps))
    return marks


def main():
    wav, out, name = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else os.path.splitext(os.path.basename(sys.argv[1]))[0])
    base = out[:-4] if out.endswith(".txt") else out
    prog_path = base + ".prog.txt"

    def progress(p, msg=None):
        try:
            with open(prog_path, "w") as f:
                f.write("%d 100\n%s\n" % (int(p * 100), msg or ""))
        except Exception:
            pass

    try:
        tr = {"id": "cli", "name": name, "src": wav, "preview": wav, "autojob": True}
        S.TRACKS["cli"] = tr
        S.do_analyze(progress, tr, "variable", 4)
        raw = tr.get("nnbeats") or tr["beats"]
        dn = tr.get("nndowns") if tr.get("nnbeats") else tr.get("downs")
        marks = number_beats(raw, tr["segments"])
        if len(marks) < 8:
            raise RuntimeError("poucas batidas confiáveis")
        bpb = int(tr["bpb"])
        # primeiro tempo forte (índice na lista bruta)
        if dn:
            i_d = int(dn[0])
        else:
            i_d = int(tr["downbeat"])
        i_d = min(max(0, i_d), len(raw) - 1)
        # batida mantida mais perto do "1"
        kt = np.array([m[0] for m in marks])
        k = int(np.argmin(np.abs(kt - raw[i_d])))
        down_t, down_n = marks[k]
        # andamento sugerido: o trecho mais longo, arredondado como no app
        segs = tr["segments"]
        total = tr["duration"]
        best, bl = segs[0]["bpm"], -1
        for i, sg in enumerate(segs):
            end = segs[i + 1]["t"] if i + 1 < len(segs) else total
            if end - sg["t"] > bl:
                best, bl = sg["bpm"], end - sg["t"]
        bpm = E.round_bpm(float(best))
        lines = ["bpb %d" % bpb, "bpm %g" % bpm, "dur %.3f" % total, "down %.4f %d" % (down_t, down_n),
                 "engine %s" % tr.get("engine", "classico"), "how %s" % (tr.get("sechow") or "audio"),
                 "tempos " + " ".join("%.2f" % sg["bpm"] for sg in segs)]
        lines += ["seg %.3f %.2f" % (sg["t"], sg["bpm"]) for sg in segs]
        lines += ["mark %.4f %d" % m for m in marks]
        lines += ["sec %.3f %s" % (sc["t"], sc["name"]) for sc in tr.get("sections", [])]
        with open(out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        msg = "ok"
    except Exception as e:  # noqa
        traceback.print_exc()
        msg = "Error: %s" % str(e)[:150]
    with open(base + ".fim.txt", "w", encoding="utf-8") as f:
        f.write(msg + "\n")


def guides():
    """cli.py --guides entrada.txt saida_gps.wav saida_click.wav log
    entrada: bpb N / total T / beat t is_down / sec indice_da_batida nome / gps 0|1 / click 0|1"""
    inp, gps_p, clk_p, log = sys.argv[2:6]
    sys.stdout = sys.stderr = open(log, "w", buffering=1, encoding="utf-8")
    fim = os.path.splitext(inp)[0] + ".fim.txt"
    try:
        bpb, total, beats, isd, secs, want_gps, want_click = 4, 0.0, [], [], [], 1, 1
        for line in open(inp, encoding="utf-8"):
            k, _, rest = line.rstrip("\n").partition(" ")
            if k == "bpb":
                bpb = int(rest)
            elif k == "total":
                total = float(rest)
            elif k == "beat":
                t, d = rest.split()
                beats.append(float(t)); isd.append(d == "1")
            elif k == "sec":
                i, name = rest.split(" ", 1)
                secs.append((int(i), name))
            elif k == "gps":
                want_gps = int(rest)
            elif k == "click":
                want_click = int(rest)
        if want_gps and secs:
            E.make_gps(gps_p, total, beats, [i for i, d in enumerate(isd) if d], bpb, secs, 44100)
        if want_click:
            E.make_click(clk_p, total, beats, isd, 44100)
        msg = "ok"
    except Exception as e:  # noqa
        traceback.print_exc()
        msg = "Error: %s" % str(e)[:150]
    with open(fim, "w", encoding="utf-8") as f:
        f.write(msg + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--guides":
        guides()
    else:
        main()
