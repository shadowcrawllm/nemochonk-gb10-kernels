"""Nimmt die Endvektoren auf, aus denen kernels/output_sieve/make_directions.py die Hauptrichtungen rechnet. Einmal noetig, danach wieder herausnehmen.
Aufruf: Server mit GX_SPEICHER=1 GX_SPEICHER_KUNDEN=gx_mitschnitt GX_MITSCHNITT=/ziel/vectors.pt starten, eigene Texte schreiben lassen, bis die Datei da ist.
GX_MITSCHNITT_ZEILEN=6000: so viele Vektoren. Die Datei enthaelt Zwischenwerte der eigenen Texte: nicht weitergeben. Bremst den Server, nicht zum Messen."""
import os

import torch


def bedarf():
    return {}


def einrichten(laeufer):
    ziel, soll, alt, teile = os.environ["GX_MITSCHNITT"], int(os.environ.get("GX_MITSCHNITT_ZEILEN", "6000")), laeufer.sample, []

    def sample(hidden_states, input_batch, grammar_output):
        if sum(t.shape[0] for t in teile) < soll:
            teile.append(hidden_states[input_batch.logits_indices].to(torch.bfloat16).cpu())
            if sum(t.shape[0] for t in teile) >= soll:
                h = torch.cat(teile)[:, None]
                torch.save({"h": h, "n": torch.ones(h.shape[0], dtype=torch.int16)}, ziel + ".neu")
                os.replace(ziel + ".neu", ziel)
                print(f"GX_MITSCHNITT: {h.shape[0]} Vektoren nach {ziel}", flush=True)
        return alt(hidden_states, input_batch, grammar_output)

    laeufer.sample = sample
