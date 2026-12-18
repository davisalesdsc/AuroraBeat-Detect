"""AuroraBeat em janela própria (pywebview). Se não houver pywebview, abre no navegador."""
import socket
import sys
import threading
from http.server import ThreadingHTTPServer

import server as S


def port_busy(port):
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def stop_old():
    """se ficou um AuroraBeat de outra versão rodando por trás, encerra ele (senão o app abre o código velho)"""
    import json
    import time
    import urllib.request
    base = "http://127.0.0.1:%d" % S.PORT
    try:
        with urllib.request.urlopen(base + "/api/ping", timeout=2) as r:
            v = json.loads(r.read().decode()).get("version")
    except Exception:
        v = None
    if v == S.VERSION:
        return
    try:
        req = urllib.request.Request(base + "/api/quit", data=b"{}", headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=2).read()
    except Exception:
        pass
    for _ in range(40):
        if not port_busy(S.PORT):
            return
        time.sleep(0.25)


def main():
    url = "http://127.0.0.1:%d/?native=1" % S.PORT
    if port_busy(S.PORT):
        stop_old()
    if not port_busy(S.PORT):
        srv = ThreadingHTTPServer(("127.0.0.1", S.PORT), S.H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        import webview
    except Exception as e:  # sem pywebview: modo navegador
        print("pywebview indisponível (%s); abrindo no navegador" % e)
        import webbrowser
        webbrowser.open(url.replace("?native=1", ""))
        threading.Event().wait()
        return
    webview.create_window("AuroraBeat Detect", url, width=1240, height=880, min_size=(920, 640), background_color="#0e1014")
    webview.start()   # ao fechar a janela, o programa encerra


if __name__ == "__main__":
    main()
