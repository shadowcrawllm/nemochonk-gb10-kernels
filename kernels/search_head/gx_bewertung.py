"""Eigener Bewertungskern fuer Mistrals Lesekopf (4 Koepfe), siehe ENTWURF-4-KOEPFE.md. Kerne: bewertung.cu, treffer.cu.
Fassung A: bewerten() schreibt Tabelle und Hoechstwerte, die Auswahl macht gx_gruppenauswahl.auswahl(..., hoch).
Fassung B: auswaehlen() liefert die besten 2.048 Schluessel je Zeile ganz ohne Tabelle."""
import ctypes
from pathlib import Path

import cuda.bindings.driver as cbd
import torch
from gx_gruppenauswahl import K, _ok, auswahl
from humming.jit.runtime import KernelRuntime
from vllm import _custom_ops as ops

Q = 64  # Abfragen je Kachel, wie bewertung.cu
SMEM = 34816 + 3 * 16896  # Lage + drei Stufen, wie bewertung.cu
SUMME = 0  # Rundung im Kopfpaar, muss der heutigen Tabelle entsprechen (pruef_bewertung.py)
KAP = 8192  # Fassung B: Plaetze fuer Treffer je Zeile
TREFFER = 4096  # Fassung B: angestrebte Treffer je Zeile
RANG = 80  # Fassung B: so viele davon sollen in der Stichprobe liegen
TEILSTUECK = 3072  # Fassung B: Zeilen auf einmal, eine Kachel je Recheneinheit


class _Modul(KernelRuntime):
    """Uebersetzt kopf + Quelltexte (NVRTC) und laedt die genannten Funktionen; smem = Obergrenze des dynamischen gemeinsamen Speichers."""

    disable_fast_math = True

    def __init__(self, kopf, dateien, namen, smem):
        if self.inited:
            return
        self.kopf, self.dateien, self.namen, self.smem = kopf, dateien, namen, smem
        self.__post_init__()

    def init_kernel(self):
        from humming.jit.compiler import NVRTCCompiler

        text = self.kopf + "".join(Path(__file__).with_name(d).read_text() for d in self.dateien)
        datei = NVRTCCompiler.compile(text, sm_version=self.sm_version_str, kernel_expr=None, disable_fast_math=True)
        modul, A, self.f = _ok(cbd.cuModuleLoad(datei.encode())), cbd.CUfunction_attribute, {}
        for n in self.namen:
            self.f[n] = _ok(cbd.cuModuleGetFunction(modul, n.encode()))
            _ok(cbd.cuFuncSetAttribute(self.f[n], A.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, self.smem))


def _bewertung(ausgabe, summe):
    return _Modul(f"#define SUMME {summe}\n#define AUSGABE {ausgabe}\n", ("bewertung.cu",), ("bewertung",), SMEM).f["bewertung"]


def _helfer():
    return _Modul("#define GR 16\n", ("auswahl.cu", "treffer.cu"), ("auswahl", "grenze", "zuordnen"), 2 * (KAP // 16 + 1)).f


def vorbereiten():
    """Alles einmal uebersetzen, damit nicht der erste lange Text darauf wartet."""
    for a in (0, 1, 2):
        _bewertung(a, SUMME)
    _helfer()


def _start(f, gitter, faeden, smem, args):
    werte = tuple(a.data_ptr() if isinstance(a, torch.Tensor) else a or 0 for a in args)
    typen = tuple(ctypes.c_void_p if a is None or isinstance(a, torch.Tensor) else ctypes.c_int for a in args)
    _ok(cbd.cuLaunchKernel(f, *gitter, 1, faeden, 1, 1, smem, torch.cuda.current_stream().cuda_stream, (werte, typen), 0))


def _pruefe_form(q, gew, k, ks, von, bis):
    zeilen, koepfe = q.shape[:2]
    assert koepfe % 4 == 0 and q.shape[2] == 128 and k.shape[1] == 128 and gew.shape == (zeilen, koepfe) and ks.numel() == k.shape[0]
    assert von.numel() == bis.numel() == zeilen and von.dtype == bis.dtype == torch.int32
    assert all(t.is_contiguous() for t in (q, gew, k, ks, von, bis)) and all(t.data_ptr() % 16 == 0 for t in (q, gew, k))


def bewerten(q, gew, k, ks, von, bis, laenge, mit_hoch=True, abschnitte=0, summe=None, mit_tabelle=True):
    """Fassung A. q [Zeilen, Koepfe, 128] e4m3 und gew [Zeilen, Koepfe] fp32 (ab Kopf 4 nur Auffuellung), k [Schluessel, 128] e4m3,
    ks [Schluessel] fp32, von/bis [Zeilen] int32, laenge = groesste Zahl sichtbarer Schluessel. Rueckgabe: Tabelle [Zeilen, >= laenge] und
    Hoechstwerte [Zeilen, >= laenge/16] (oder None). mit_tabelle=False dient nur der Messung des reinen Rechnens."""
    _pruefe_form(q, gew, k, ks, von, bis)
    zeilen, breite = q.shape[0], (laenge + 63) // 64 * 64  # Zeilen auf 16 Byte ausgerichtet, Hoechstwerte in Viererbloecken
    tab = torch.empty((zeilen, breite), dtype=torch.float32, device=q.device) if mit_tabelle else None
    hoch = torch.empty((zeilen, breite // 16), dtype=torch.float32, device=q.device) if mit_hoch else None
    kacheln = (zeilen + Q - 1) // Q
    abschnitte = abschnitte or max(1, torch.cuda.get_device_properties(q.device).multi_processor_count // kacheln)
    _start(_bewertung(0, SUMME if summe is None else summe), (kacheln, abschnitte), 256, SMEM,
           (q, gew, k, ks, von, bis, tab, hoch, None, None, None, zeilen, k.shape[0], q.shape[1], breite, breite // 16))
    return tab, hoch


def auswaehlen(q, gew, k, ks, von, bis, laenge, ziel, rang=None, marke=lambda name: None):
    """Fassung B. Eingaben wie bewerten(); ziel [Zeilen, 2048] int32: die besten Schluessel ab `von`, -1 fuer fehlende.
    rang und marke nur fuer die Probe: verschiebt die Schwelle, wird nach jedem Teilschritt gerufen. Rueckgabe: so viele Zeilen mussten ueber die Tabelle nachgerechnet werden."""
    _pruefe_form(q, gew, k, ks, von, bis)
    assert ziel.shape == (q.shape[0], K) and ziel.dtype == torch.int32 and ziel.stride(1) == 1
    proben = min(max((RANG * laenge // TREFFER + 127) // 128 * 128, 128), 32768)
    rang = max(1, TREFFER * proben // laenge) if rang is None else rang
    h, neu = _helfer(), 0
    for i in range(0, q.shape[0], TEILSTUECK):
        qi, gi, vi, bi, zi = (t[i:i + TEILSTUECK] for t in (q, gew, von, bis, ziel))
        n = qi.shape[0]
        leer = lambda *form, art=torch.int32: torch.empty(form, dtype=art, device=q.device)
        kopf, form = (qi, gi, k, ks, vi, bi), (n, k.shape[0], q.shape[1])
        kacheln = ((n + Q - 1) // Q, 1)
        probe, schw = leer(n, proben, art=torch.float32), leer(n, art=torch.float32)
        _start(_bewertung(1, SUMME), kacheln, 256, SMEM, (*kopf, probe, None, None, None, None, *form, proben, 0))
        marke("Stichprobe")
        _start(h["grenze"], (n, 1), 512, 0, (probe, schw, proben, rang))
        marke("Schwelle")
        del probe
        werte, stelle, anzahl = leer(n, KAP, art=torch.float32), leer(n, KAP), leer(n)
        _start(_bewertung(2, SUMME), kacheln, 256, SMEM, (*kopf, werte, None, schw, stelle, anzahl, *form, KAP, 0))
        marke("Bewerten")
        pos, verfehlt = leer(n, K), torch.zeros(n + 1, dtype=torch.int32, device=q.device)
        _start(h["auswahl"], (n, 1), 512, 2 * (KAP // 16), (werte, None, anzahl, pos, KAP, 0, K))
        _start(h["zuordnen"], (n, 1), 512, 0, (pos, stelle, anzahl, vi, bi, zi, verfehlt, KAP, ziel.stride(0)))
        marke("Auswahl")
        del werte, stelle, pos
        m = int(verfehlt[0])  # wartet auf die GPU
        neu += m
        je = max(1, 512 * 1024 * 1024 // (4 * laenge))
        for zeilen in verfehlt[1:m + 1].long().sort().values.split(je) if m else ():
            v, b = vi[zeilen], bi[zeilen]
            tab, hoch = bewerten(qi.view(torch.uint8)[zeilen], gi[zeilen], k, ks, v, b, laenge)
            aus = leer(zeilen.numel(), K)
            if not auswahl(tab, b - v, aus, K, hoch):  # zu kurz fuer den neuen Weg
                ops.top_k_per_row_prefill(tab, torch.zeros_like(v), b - v, aus, aus.shape[0], tab.stride(0), 1, K)
            zi[zeilen] = aus
        marke("Nachrechnen")
    return neu
