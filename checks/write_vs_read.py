"""Rechnet der Schreibweg (CUDA-Graphen, zweiter Strom) dasselbe wie der Leseweg? Antworten erzeugen (Temperatur 1, mit Logprobs), dann dieselben Token-Nummern als Prompt lesen und die Logprobs je Stelle vergleichen.
Ein stiller Fehler im Schreiben zeigt sich als groessere Abweichung oder als Ausreisser. schreibprobe.py OUT.json"""
import json, random, statistics as st, sys, urllib.request, concurrent.futures as cf
B = "http://127.0.0.1:8002/v1/completions"; T = ["Erkläre den Aufbau eines Fahrradgetriebes.", "Write a quicksort in Rust and explain it.", "Nenne die Hauptgründe für den Fall Roms.", "Gib ein JSON mit fünf Planeten aus.", "Prove that sqrt(2) is irrational.", "Schreibe ein Gedicht über den Winter.", "Erkläre Rekursion an einem Beispiel.", "Compare TCP and UDP.", "Wie funktioniert eine Wärmepumpe?", "Schreibe eine SQL-Abfrage für die drei umsatzstärksten Kunden.", "What causes tides?", "Plane eine Wanderung im Harz."]
def ruf(b): return json.load(urllib.request.urlopen(urllib.request.Request(B, json.dumps({"model": "nemochonk-nano", **b}).encode(), {"Content-Type": "application/json"}), timeout=1800))["choices"][0]
def eine(j):
    i, p = j; a = ruf({"prompt": p + "\n\n", "max_tokens": 600, "temperature": 1.0, "seed": i, "ignore_eos": True, "logprobs": 0, "return_token_ids": True}); e, g, lp = a["prompt_token_ids"], a["token_ids"], a["logprobs"]["token_logprobs"]
    return e, g, lp
def lesen(x):
    e, g, lp = x; b = ruf({"prompt": e + g, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0, "cache_salt": str(random.random())}); q = b["prompt_logprobs"][len(e):]
    return [(u, v[str(t)]["logprob"]) for u, t, v in zip(lp, g, q)]
o = {}
for name, n in (("einzeln", 1), ("zu_acht", 8)):
    J = list(enumerate(T * (1 if n == 1 else 3)))
    with cf.ThreadPoolExecutor(n) as p: G = list(p.map(eine, J))
    with cf.ThreadPoolExecutor(4) as p: P = [y for x in p.map(lesen, G) for y in x]
    d = sorted(abs(a - b) for a, b in P); o[name] = {"stellen": len(d), "mittel": st.mean(d), "median": d[len(d) // 2], "p99": d[int(.99 * len(d))], "groesste": d[-1], "ueber_1": sum(x > 1 for x in d), "vorzeichen": st.mean(a - b for a, b in P), "nll_schreiben": -st.mean(a for a, _ in P), "nll_lesen": -st.mean(b for _, b in P)}
json.dump(o, open(sys.argv[1], "w")); [print("   Schreiben gegen Lesen", k, {a: round(b, 4) for a, b in v.items()}, flush=True) for k, v in o.items()]
