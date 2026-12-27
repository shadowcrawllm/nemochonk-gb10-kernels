"""Kernprobe ohne Modell: eigener Bewertungskern mit 4 Koepfen gegen DeepGEMM mit 16 und 32. Aufruf: pruef_gpu.sh pruef_bewertung.py
Teil 1: Fassung A, Tabelle bitgleich, Hoechstwerte richtig, Auswahl gleich; Fassung B, gleiche Trefferwerte auch bei falscher Schwelle.
Teil 2: Zeiten Fassung A. Teil 3: Zeiten Fassung B."""
import os
import statistics
import sys
import time

sys.path.insert(0, "/s")
os.environ["GX_GRUPPENAUSWAHL_AB"] = "0"
import torch
import vllm.model_executor.layers.indexer_topk  # noqa: F401  (laedt vllm._C samt Kernen)
from vllm import _custom_ops as ops
from vllm.utils.deep_gemm import fp8_fp4_mqa_logits

import gx_bewertung as gb
import gx_gruppenauswahl as ga

K, DEV = 2048, "cuda"
torch.manual_seed(2)
fehler = 0


def daten(zeilen, n):
    """Klumpige Schluessel und passende Abfragen, 4 echte Koepfe; dazu Zeilen ohne Treffer, negative und verschwindende Gewichte."""
    mitte = torch.randn(64, 128, device=DEV)
    k = (mitte[torch.randint(64, (n // 64 + 1,), device=DEV)].repeat_interleave(64, 0)[:n] + torch.randn(n, 128, device=DEV)) * 20
    q = (mitte[torch.randint(64, (zeilen, 4), device=DEV)] + torch.randn(zeilen, 4, 128, device=DEV)) * 20
    w = torch.randn(zeilen, 4, device=DEV) * 1e-4 + 1e-4
    if zeilen > 40:
        q[7] = 0
        w[11] = 0
        w[13] = -w[13].abs()
        w[17, 2:] = 0
    ks = torch.exp2(torch.randint(-3, 4, (n,), device=DEV).float())
    f8 = torch.float8_e4m3fn
    voll = {}
    for h in (4, 16, 32):
        qh, wh = torch.zeros(zeilen, h, 128, device=DEV), torch.zeros(zeilen, h, device=DEV)
        qh[:, :4], wh[:, :4] = q, w
        voll[h] = (qh.to(f8), wh)
    return voll, k.to(f8), ks


def heute(voll, h, k, ks, von, bis, laenge):
    q, w = voll[h]
    return fp8_fp4_mqa_logits((q, None), (k, ks), w, von, bis, laenge)


def maske(von, bis, breite):
    return torch.arange(breite, device=DEV) < (bis - von)[:, None]


def ulp(a, b):
    """Groesster Abstand in letzten Stellen unter den ersten 10 Mio. abweichenden Werten."""
    d = (a.view(torch.int32) != b.view(torch.int32)).nonzero()[:10_000_000, 0]
    o = lambda x: torch.where(x[d].view(torch.int32) < 0, -(x[d].view(torch.int32) & 0x7FFFFFFF).long(), x[d].view(torch.int32).long())
    return int((o(a) - o(b)).abs().max()) if d.numel() else 0


def meldung(ok, text):
    global fehler
    fehler += not ok
    print(("ok     " if ok else "FEHLER ") + text, flush=True)


def treffer(tab, enden, idx):
    b = tab.gather(1, idx.clamp(min=0).long()).contiguous().view(torch.int32)
    return torch.where(b < 0, b ^ 0x7FFFFFFF, b).masked_fill(idx < 0, -(2**31)).sort(-1).values


def waehle_heute(tab, enden):
    aus = torch.empty((tab.shape[0], K), dtype=torch.int32, device=DEV)
    ops.top_k_per_row_prefill(tab, torch.zeros_like(enden), enden, aus, tab.shape[0], tab.stride(0), tab.stride(1), K)
    return aus


def fall(name, zeilen, von, bis, n, summen=None, abschnitte=(0,)):
    von, bis = (torch.as_tensor(x, dtype=torch.int32, device=DEV) for x in (von, bis))
    laenge = int((bis - von).max())
    voll, k, ks = daten(zeilen, n)
    alt = {h: heute(voll, h, k, ks, von, bis, laenge) for h in (16, 32)}
    m = maske(von, bis, laenge)
    a16, a32 = (alt[h][:, :laenge][m] for h in (16, 32))
    if not torch.equal(a16.view(torch.int32), a32.view(torch.int32)):
        print(f"       {name}: heute sind 16 und 32 Koepfe nicht bitgleich, hoechstens {ulp(a16, a32)} letzte Stellen", flush=True)
    gut = None
    for s in summen or (gb.SUMME,):
        for y in abschnitte:
            for h in (4, 16) if y == 0 else (4,):
                tab, hoch = gb.bewerten(*voll[h], k, ks, von, bis, laenge, abschnitte=y, summe=s)
                neu = tab[:, :laenge][m]
                gleich = torch.equal(neu.view(torch.int32), a16.view(torch.int32))
                text = f"{name}, Rundung {s}, Abschnitte {y or 'selbst'}, Abfragen zu {h} Koepfen: "
                text += "Tabelle bitgleich" if gleich else f"{int((neu.view(torch.int32) != a16.view(torch.int32)).sum())} von {neu.numel()} Werten anders, hoechstens {ulp(neu, a16)} letzte Stellen"
                if summen:
                    print("       " + text, flush=True)
                else:
                    meldung(gleich, text)
                gut = s if gleich and gut is None else gut
    if summen:
        return gut
    # Hoechstwerte: genau oder unendlich (Kachel mit zwei Anfragen), nie zu klein
    tab, hoch = gb.bewerten(*voll[4], k, ks, von, bis, laenge)
    enden = bis - von
    g = tab.masked_fill(~maske(von, bis, tab.shape[1]), float("-inf")).view(zeilen, -1, 16).amax(-1)
    da = torch.arange(g.shape[1], device=DEV) * 16 < enden[:, None]
    unendlich = torch.isinf(hoch) & (hoch > 0) & da
    meldung(bool(((hoch == g) | unendlich)[da].all()), f"{name}: Hoechstwerte richtig, {int(unendlich.any(-1).sum())} von {zeilen} Zeilen mit schiefen Gruppen")
    aus = torch.full((zeilen, K), -7, dtype=torch.int32, device=DEV)
    assert ga.auswahl(tab, enden, aus, K, hoch)
    ref = waehle_heute(alt[16], enden)
    meldung(torch.equal(treffer(tab, enden, aus), treffer(alt[16], enden, ref)) and bool((aus < enden[:, None]).all()), f"{name}: Trefferwerte wie heute")
    # Fassung B, auch mit absichtlich zu hoher und zu tiefer Schwelle
    w = treffer(alt[16], enden, ref)
    for art, rang in (("", None), (", Schwelle zu hoch", 1), (", Schwelle zu tief", 1 << 30)):
        if art and n > 200_000:
            continue
        aus.fill_(-7)
        nach = gb.auswaehlen(*voll[4], k, ks, von, bis, laenge, aus, rang=rang)
        gut_b = torch.equal(treffer(alt[16], enden, aus), w) and bool((aus < enden[:, None]).all()) and bool((aus >= -1).all())
        s = aus.sort(-1).values
        doppelt = bool(((s[:, 1:] == s[:, :-1]) & (s[:, 1:] >= 0)).any())
        meldung(gut_b and not doppelt, f"{name}: Fassung B{art}, Trefferwerte wie heute, {nach} von {zeilen} Zeilen nachgerechnet")


def versuche(name, f):
    global fehler
    try:
        return f()
    except Exception as e:
        fehler += 1
        print(f"FEHLER {name}: {type(e).__name__}: {str(e)[:400]}", flush=True)


def kausal(zeilen, n):
    return [0] * zeilen, list(range(n - zeilen + 1, n + 1))


print("== Teil 1: bitgleich?", flush=True)
gut = versuche("Rundung", lambda: fall("64 Zeilen, 98.000", 64, *kausal(64, 98_000), 98_000, summen=(0, 1, 2)))
print(f"Rundung wie heute: {gut}", flush=True)
if gut is None:
    fehler += 1
else:
    gb.SUMME = gut
for name, z, n in (("eine Zeile", 1, 98_000), ("65 Zeilen, ungerade Laenge", 65, 98_003), ("130 Zeilen, 70.001", 130, 70_001), ("wenige Schluessel", 70, 3_000), ("327 Zeilen, 410.000", 327, 410_000), ("157 Zeilen, 850.000", 157, 850_000)):
    versuche(name, lambda: fall(name, z, *kausal(z, n), n, abschnitte=(0, 1, 7)))
    torch.cuda.empty_cache()


def mehrere():
    laengen, je = (30_001, 50_017, 90, 17_985), (40, 100, 30, 25)
    von, bis, a = [], [], 0
    for l, j in zip(laengen, je):
        von += [a] * j
        bis += list(range(a + l - j + 1, a + l + 1))
        a += l
    fall("vier Anfragen im Stapel", sum(je), von, bis, a, abschnitte=(0, 1, 5))


versuche("vier Anfragen im Stapel", mehrere)
torch.cuda.empty_cache()

print("== Teil 2: Zeiten (Median von 12, ms). Bezug: DeepGEMM mit 16 Koepfen und heutige Auswahl", flush=True)


def zeit(f, n=14):
    t = []
    for _ in range(n):
        torch.cuda.synchronize()
        a = time.perf_counter()
        f()
        torch.cuda.synchronize()
        t.append((time.perf_counter() - a) * 1e3)
    return statistics.median(t[2:])


def zeiten(z, n):
    von, bis = (torch.tensor(x, dtype=torch.int32, device=DEV) for x in kausal(z, n))
    voll, k, ks = daten(z, n)
    b = {h: zeit(lambda: heute(voll, h, k, ks, von, bis, n)) for h in (16, 32)}
    alt = heute(voll, 16, k, ks, von, bis, n)
    w = zeit(lambda: waehle_heute(alt, bis))
    del alt
    bezug = b[16] + w
    print(f"{n:7d} Schluessel, {z:4d} Zeilen: heute Bewerten {b[16]:.3f} (32 Koepfe {b[32]:.3f}), Auswahl {w:.3f}, zusammen {bezug:.3f}", flush=True)
    kacheln = (z + 63) // 64
    t = zeit(lambda: gb.bewerten(*voll[4], k, ks, von, bis, n, mit_tabelle=False))
    print(f"        nur Rechnen und Hoechstwerte, ohne Tabelle: {t:.3f} | {z * n * 4 * 128 / t / 1e9:.0f} Bio. Mult./s", flush=True)
    for y in sorted({1, max(1, 48 // kacheln), max(1, 96 // kacheln)}):
        for mit in (True, False):
            t = zeit(lambda: gb.bewerten(*voll[4], k, ks, von, bis, n, mit_hoch=mit, abschnitte=y))
            tab, hoch = gb.bewerten(*voll[4], k, ks, von, bis, n, mit_hoch=mit, abschnitte=y)
            aus = torch.empty((z, K), dtype=torch.int32, device=DEV)
            a = zeit(lambda: ga.auswahl(tab, bis, aus, K, hoch))
            print(f"        4 Koepfe, {kacheln} x {y} Bloecke, {'mit ' if mit else 'ohne'} Hoechstwerte: Bewerten {t:.3f}, Auswahl {a:.3f}, zusammen {t + a:.3f} ({(t + a) / bezug:.0%})"
                  f" | {z * n * 4 * 128 / t / 1e9:.0f} Bio. Mult./s, Tabelle {z * n * 4 / t / 1e6:.0f} GB/s", flush=True)
            del tab, hoch


for z, n in ((1344, 98_000), (1369, 98_000), (320, 410_000), (327, 410_000), (128, 850_000), (157, 850_000)):
    versuche(f"Zeiten {n}", lambda: zeiten(z, n))
    torch.cuda.empty_cache()

print("== Teil 3: Fassung B (Median von 8, ms je 1.000 Zeilen, daneben heute mit 16 Koepfen)", flush=True)


def zeiten_b(z, n):
    zh = max(8, 512 * 1024 * 1024 // (4 * n) // 8 * 8)
    voll, k, ks = daten(max(z, zh), n)
    von, bis = (torch.tensor(x, dtype=torch.int32, device=DEV) for x in kausal(max(z, zh), n))
    kurz = {16: tuple(t[:zh] for t in voll[16])}
    b = zeit(lambda: heute(kurz, 16, k, ks, von[:zh], bis[:zh], n), 10)
    alt = heute(kurz, 16, k, ks, von[:zh], bis[:zh], n)
    bezug = (b + zeit(lambda: waehle_heute(alt, bis[:zh]), 10)) * 1000 / zh
    del alt
    q, w, von, bis = voll[4][0][:z], voll[4][1][:z], von[:z], bis[:z]
    aus = torch.empty((z, K), dtype=torch.int32, device=DEV)
    t = zeit(lambda: gb.auswaehlen(q, w, k, ks, von, bis, n, aus), 10) * 1000 / z
    teile, uhr = {}, [0.0]

    def marke(name):
        torch.cuda.synchronize()
        jetzt = time.perf_counter()
        teile.setdefault(name, []).append((jetzt - uhr[0]) * 1e3)
        uhr[0] = time.perf_counter()

    for _ in range(6):
        torch.cuda.synchronize()
        uhr[0] = time.perf_counter()
        nach = gb.auswaehlen(q, w, k, ks, von, bis, n, aus, marke=marke)
    runden = -(-z // gb.TEILSTUECK)
    print(f"{n:7d} Schluessel, {z:4d} Zeilen: B {t:.3f}, heute {bezug:.3f} ({t / bezug:.0%}), {nach} Zeilen nachgerechnet | einzeln in ms: "
          + ", ".join(f"{a} {statistics.median(v[runden:]) * runden:.3f}" for a, v in teile.items()), flush=True)


for z, n in ((3072, 98_000), (8064, 98_000), (320, 410_000), (1024, 410_000), (3072, 410_000), (8064, 410_000), (3072, 850_000)):
    versuche(f"Zeiten B {n}", lambda: zeiten_b(z, n))
    torch.cuda.empty_cache()

print("ERGEBNIS:", "alles bitgleich" if fehler == 0 else f"{fehler} FEHLER", flush=True)
sys.exit(fehler > 0)
