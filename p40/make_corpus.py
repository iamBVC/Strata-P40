"""Write an Italian text corpus with the local model, for terminal/tools/draft_vocab.py --corpus.

  python make_corpus.py --config strata-qwen4-p40.json --out corpus_it.txt
"""
import argparse, json, os, subprocess, time, urllib.request

TOPICS = """la storia di Roma antica|una ricetta completa delle lasagne|come funziona un database relazionale|il cambiamento climatico
un dialogo tra due amici al bar|come scrivere un curriculum|le regole del calcio|la fotosintesi clorofilliana|una lettera formale di reclamo
come configurare una rete domestica|il Rinascimento a Firenze|consigli per dormire meglio|programmare in Python per principianti
una favola per bambini|la Costituzione italiana|come coltivare i pomodori|la teoria della relatività|un viaggio in Sicilia
la gestione di un progetto software|il sistema nervoso umano|la musica lirica italiana|come risparmiare energia in casa
la Seconda guerra mondiale in Italia|differenze tra processore e scheda grafica|una recensione di un film|l'economia di mercato
esercizi per la schiena|la filosofia di Socrate|come risolvere un errore di programmazione|la vita in un piccolo paese di montagna""".replace("\n", "|").split("|")


def main():
    ap = argparse.ArgumentParser()
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8099); ap.add_argument("--tokens", type=int, default=700)
    a = ap.parse_args()
    term = os.path.join(root, "app", "terminal")
    p = subprocess.Popen([os.path.join(term, ".venv", "Scripts", "python.exe"), "-B", os.path.join(term, "serve", "server.py"), "--engine", "strata",
                          "--config", os.path.abspath(a.config), "--host", "127.0.0.1", "--port", str(a.port)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=term)
    url = "http://127.0.0.1:%d/v1/" % a.port
    try:
        for _ in range(300):
            if p.poll() is not None:
                raise SystemExit("server exited")
            try:
                urllib.request.urlopen(url + "models", timeout=2); break
            except OSError:
                time.sleep(1)
        with open(a.out, "w", encoding="utf-8") as f:
            for i, t in enumerate(TOPICS):
                body = {"model": "x", "messages": [{"role": "user", "content": "Scrivi in italiano un testo lungo e dettagliato su: %s." % t}],
                        "temperature": 0.8, "seed": i, "max_tokens": a.tokens, "chat_template_kwargs": {"enable_thinking": False}}
                r = urllib.request.urlopen(urllib.request.Request(url + "chat/completions", json.dumps(body).encode(),
                                                                  {"Content-Type": "application/json"}), timeout=300)
                f.write(json.load(r)["choices"][0]["message"]["content"] + "\n\n"); f.flush()
    finally:
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
    print("topics", len(TOPICS), "bytes", os.path.getsize(a.out))


if __name__ == "__main__":
    main()
