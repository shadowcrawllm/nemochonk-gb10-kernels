"""Einbau des eigenen Bewertungskerns in den Lesekopf beim Einlesen (Schalter GX_LESEKOPF=1, siehe einbau/*.diff).
Lange Teilstuecke gehen ueber Fassung B (ohne Tabelle), kurze ueber Fassung A (Tabelle und Hoechstwerte)."""
import os

import gx_bewertung as gb
import gx_gruppenauswahl as ga
import torch

AB = max(ga.AB, int(os.environ.get("GX_LESEKOPF_AB", "65536")))  # ab so vielen sichtbaren Schluesseln
B_AB = int(os.environ.get("GX_LESEKOPF_B_AB", "1024"))  # Fassung B ab so vielen Zeilen; darunter fuellt sie die Recheneinheiten nicht
TABELLE = 512 * 1024 * 1024  # Byte je Tabelle in Fassung A, wie VLLM_SPARSE_INDEXER_MAX_LOGITS_MB


def passt(config) -> bool:
    """Nur Mistrals Lesekopf: 4 Koepfe zu 128, die besten 2.048."""
    return (getattr(config, "index_n_heads", 0), getattr(config, "index_head_dim", 0), getattr(config, "index_topk", 0)) == (4, 128, ga.K)


def vorbereiten():
    ga.vorbereiten()
    gb.vorbereiten()


def einlesen(q, gew, k, ks, von, bis, laenge, ziel) -> bool:
    """Formen wie gx_bewertung.bewerten(). False: nichts geschrieben, der Aufrufer nimmt den alten Weg."""
    zeilen = q.shape[0]
    if zeilen == 0 or laenge < AB or laenge > 32 * ga.GRUPPEN_MAX or ziel.shape[1] != ga.K:
        return False
    if zeilen >= B_AB:
        gb.auswaehlen(q, gew, k, ks, von, bis, laenge, ziel)
        return True
    je = max(1, TABELLE // (4 * laenge) // gb.Q) * gb.Q  # volle Kacheln
    for i in range(0, zeilen, je):
        s = slice(i, i + je)
        tab, hoch = gb.bewerten(q[s], gew[s], k, ks, von[s], bis[s], laenge)
        if not ga.auswahl(tab, bis[s] - von[s], ziel[s], ga.K, hoch):
            raise RuntimeError("GX_LESEKOPF: Auswahl hat die Tabelle nicht angenommen")
        del tab, hoch
    return True
