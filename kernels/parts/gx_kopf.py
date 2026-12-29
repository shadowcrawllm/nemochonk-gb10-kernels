"""Entwurfskopf ueber das Sieb: Die Entwurfsschicht raet ihr Token grob mit 1 Bit je Gewicht und genau mit den Originalgewichten, statt den 4-Bit-Kopf
ueber 49.152 Tokens ganz zu lesen. Kern und Tafel sind die des Ausgabe-Siebs (gx_ausgabe.py, _sieb_C.so), hier nur mit Temperatur 0 und ohne Entwuerfe.

Schalter (Vorgabe aus, dann aendert dieses Modul nichts):
  GX_KOPF=0|1|pruefe   pruefe: rechnet dazu in jedem Durchgang den genauen Sieger und den heutigen 4-Bit-Kopf und zaehlt an DENSELBEN Stellen, wie oft
                       jeder das Token des Zielmodells getroffen haette (langsam, nicht zum Messen der Zeit)
  GX_KOPF_K=3          Zuschlag in Streuungen; ein verpasster Sieger kostet hoechstens einen Treffer, nie die Richtigkeit
Warum die Antworten gleich verteilt bleiben: Der Entwurf ist auch heute der groesste Wert ohne Wuerfel (sample_draft ohne draft_logits). Das Zielmodell
prueft ihn mit jeder Regel (alte Annahme oder Rennen) gegen seine eigene Verteilung. Ein anderer Entwurf aendert nur, wie oft er gilt.
Speicher: Kunde von gx_speicher, Name "gx_kopf" in GX_SPEICHER_KUNDEN, HINTER gx_ausgabe. Laeuft das Ausgabe-Sieb mit, teilt er dessen Originalzeilen
und braucht 19 MB Tafel und 30 MB Puffer; allein kommen die 49.152 eigenen Zeilen dazu (302 MB, nicht 1,6 GB). Der kleine 4-Bit-Kopf entsteht dann nie.
Der Kern laeuft in der Graphaufnahme der Entwurfsschicht: Alles Feste entsteht in einrichten(), vor der Aufnahme. Im Einsatz seit 29.12.2026."""
import json
import os

import torch

import gx_ausgabe as G

ZAEHLER = ("zeilen", "sieb_nicht_genau", "vierbit_nicht_genau", "sieb_anders_als_vierbit", "stelle1", "treffer1_sieb", "treffer1_vierbit", "treffer1_genau",
           "stelle2", "treffer2_sieb", "treffer2_vierbit", "treffer2_genau", "unstimmig")


def _an():
    return os.environ.get("GX_KOPF", "0") != "0"


def _geteilt():
    """Sind die Originalzeilen des Ausgabe-Siebs da, wenn wir an der Reihe sind?"""
    k = [x.strip() for x in os.environ.get("GX_SPEICHER_KUNDEN", "").split(",")]
    return os.environ.get("GX_AUSGABE", "0") in ("1", "pruefe") and "gx_ausgabe" in k and k.index("gx_ausgabe") < k.index("gx_kopf")


def lade_nummern():
    nr = torch.tensor(json.load(open(os.environ["GX_MTP_DRAFT_VOCAB_IDS"])), dtype=torch.long)
    if nr.numel() != int(os.environ.get("GX_MTP_DRAFT_VOCAB", "0")) or nr.unique().numel() != nr.numel() or int(nr.min()) < 0 or int(nr.max()) >= G.V:
        raise RuntimeError("GX_KOPF: GX_MTP_DRAFT_VOCAB_IDS passt nicht zu GX_MTP_DRAFT_VOCAB")
    return nr


def bedarf():
    if not _an():
        return {}
    n = int(os.environ.get("GX_MTP_DRAFT_VOCAB", "0"))
    if n < 1:
        raise RuntimeError("GX_KOPF: GX_MTP_DRAFT_VOCAB ist nicht gesetzt")
    b = {"kopf_sieb": G.Tafel.bytes_fuer(n), "kopf_puffer": G.lib().gx_sieb_puffer_bytes()}
    return b if _geteilt() else {**b, "kopf_zeilen": n * G.D * 2}


class Kopf:
    """zeilen: geteilt [V, D] nach Token-Nummer oder eigene [N, D] nach Platz. Ergebnis immer Token-Nummern."""

    def __init__(self, zeilen, nr, k=3.0, platz=None, puffer=None):
        self.nr, self.geteilt = nr.to(zeilen.device), zeilen.shape[0] == G.V
        if self.geteilt:
            self.t = G.Tafel(zeilen, ids=self.nr, k=k, platz=platz, puffer=puffer)
        else:                                       # Tafel liest ihre Laenge aus G.V; der Kern selbst kennt nur Plaetze und Gruppen
            v, G.V = G.V, zeilen.shape[0]
            try:
                self.t = G.Tafel(zeilen, k=k, platz=platz, puffer=puffer)
            finally:
                G.V = v

    def ziehe(self, h):
        aus = torch.empty(h.shape[0], dtype=torch.int64, device=h.device)
        self.t.lauf(h, aus)
        return aus if self.geteilt else self.nr[aus]

    def genau(self, h):
        """Der wirkliche groesste Wert ueber dieselbe Auswahl mit den Originalgewichten, unabhaengig vom Kern."""
        hf, best, wer = h.float(), None, None
        for a in range(0, self.nr.numel(), 8192):
            w = self.t.zeilen[self.nr[a:a + 8192]] if self.geteilt else self.t.zeilen[a:a + 8192]
            x, i = (hf @ w.float().T).max(-1)
            i = i + a
            best, wer = (x, i) if best is None else (torch.maximum(best, x), torch.where(x > best, i, wer))
        return self.nr[wer]


class Einbau:
    def __init__(self, laeufer):
        import gx_speicher as S
        from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
        self.modus, sp = os.environ["GX_KOPF"], laeufer.speculator
        if self.modus not in ("1", "pruefe"):
            raise RuntimeError(f"GX_KOPF={self.modus}: erlaubt sind 0, 1, pruefe")
        if not isinstance(sp, DraftModelSpeculator) or type(sp).sample_draft is not DraftModelSpeculator.sample_draft or "sample_draft" in vars(sp):
            raise RuntimeError("GX_KOPF: Der Entwerfer zieht seine Entwuerfe selbst (neuer Entwerfer?), beides zusammen geht nicht")
        if sp.draft_logits is not None or sp.acceptance_estimator is not None or sp.draft_watermarker is not None:
            raise RuntimeError("GX_KOPF: Der Entwerfer braucht die Bewertungen aller Tokens, das Sieb liefert nur den Sieger")
        if sp.max_num_reqs > G.lib().gx_sieb_zeilen_max():
            raise RuntimeError(f"GX_KOPF: {sp.max_num_reqs} Anfragen zugleich, der Kern kann {G.lib().gx_sieb_zeilen_max()}")
        nr = lade_nummern()
        if _geteilt():
            zeilen = S.nimm("ausgabe_zeilen").view(torch.bfloat16).view(G.V, G.D)
        else:
            from safetensors import safe_open
            wurzel = os.environ.get("GX_MTP_DRAFT_VOCAB_PATH", "/model")
            datei = json.load(open(os.path.join(wurzel, "consolidated.safetensors.index.json")))["weight_map"]["output.weight"]
            with safe_open(os.path.join(wurzel, datei), framework="pt", device="cpu") as f:
                zeilen = S.nimm("kopf_zeilen").view(torch.bfloat16).view(nr.numel(), G.D).copy_(f.get_tensor("output.weight")[nr].to(torch.bfloat16))
        self.k = Kopf(zeilen, nr, float(os.environ.get("GX_KOPF_K", "3")), S.nimm("kopf_sieb"), S.nimm("kopf_puffer"))
        self.rufe, self.alt, self.stufen = 0, sp.sample_draft, sp.num_speculative_steps
        if self.modus == "pruefe":
            g, m = laeufer.device, sp.max_num_reqs
            self.z = torch.zeros(len(ZAEHLER), dtype=torch.int64, device=g)
            self.merk = torch.full((3, (m + 1) * self.stufen), -1, dtype=torch.int64, device=g)   # Sieb, 4 Bit, genau; Zeile m = Abfall fuer Fuellzeilen
            self.abfall, self.schritt = m, sp.current_draft_step
            self._treffer_einhaengen(laeufer)
        sp.sample_draft = self.sample_draft
        propose = sp.propose

        def gezaehlt(*a, **kw):                     # sample_draft laeuft im Graphen, Python sieht dort nur die Aufnahme
            r = propose(*a, **kw)
            self.melde()
            return r

        sp.propose = gezaehlt
        t = self.k.t
        print(f"GX_KOPF: bereit, Modus {self.modus}, {nr.numel()} Tokens, Tafel {t.bytes_grob() / 1e6:.1f} MB, k {t.k}, "
              f"Originalzeilen {'mit dem Ausgabe-Sieb geteilt' if self.k.geteilt else 'eigene, %.0f MB' % (zeilen.numel() * 2 / 1e6)}", flush=True)

    def sample_draft(self, hidden_states, sample_src_positions, idx_mapping, temperature, seeds, draft_step, draft_logits, spec_step_idx=0, num_steps=1):
        if draft_logits is not None:
            raise RuntimeError("GX_KOPF: draft_logits ist gesetzt, das Sieb liefert keine Bewertungen")
        tok = self.k.ziehe(hidden_states)
        if self.modus == "pruefe":
            vier = self.alt(hidden_states, sample_src_positions, idx_mapping, temperature, seeds, draft_step, None, spec_step_idx, num_steps)
            genau, m = self.k.genau(hidden_states), idx_mapping.long()
            gilt = m >= 0                           # -1: Fuellzeile des Graphen oder Probelauf
            platz = torch.where(gilt, m, self.abfall) * self.stufen + draft_step
            for i, x in enumerate((tok, vier, genau)):
                self.merk[i].index_copy_(0, platz, x.long())
            self.z[:4].add_(torch.stack((gilt, gilt & (tok != genau), gilt & (vier != genau), gilt & (tok != vier))).sum(-1))
        return tok

    def _treffer_einhaengen(self, laeufer):
        alt = laeufer.sample

        def sample(hidden_states, input_batch, grammar_output):
            r = alt(hidden_states, input_batch, grammar_output)
            if input_batch.num_draft_tokens:
                self.treffer(r[0].sampled_token_ids, r[1], input_batch)
            return r

        laeufer.sample = sample

    def treffer(self, token, zahl, ib):
        """token [Anfragen, Entwuerfe + 1], zahl = ausgegebene Tokens. Stelle j+1 ist gezogen, sobald die Entwuerfe davor galten: Dort steht das Token des
        Zielmodells fest, und beide Koepfe hatten denselben Zustand. Wer es genannt hat, haette getroffen; das gilt auch fuer die alte Annahmeregel."""
        m, laenge = ib.idx_mapping.long(), ib.cu_num_logits[1:] - ib.cu_num_logits[:-1]
        w = []
        for j in range(2):
            if j >= self.stufen or token.shape[1] <= j:
                w += [self.z.new_zeros(())] * 4
                continue
            da, x = (laenge >= j + 2) & (zahl >= j + 1), self.merk[:, m * self.stufen + j]
            w += [da.sum(), *((x == token[:, j]) & da).sum(-1)]
            if j == 0:                              # galt der erste Entwurf, muss er der gemerkte sein, und umgekehrt
                falsch = (da & ((zahl >= 2) != (x[0] == token[:, 0]))).sum()
        self.z[4:].add_(torch.stack((*w, falsch)))

    def melde(self):
        self.rufe += 1
        if self.rufe in (1, 100, 1000) or self.rufe % (200 if self.modus == "pruefe" else 5000) == 0:
            print(f"GX_KOPF: {self.rufe} Entwurfslaeufe, {self.k.t.stand()}" + (f", geprueft {dict(zip(ZAEHLER, self.z.tolist()))}" if self.modus == "pruefe" else ""),
                  flush=True)


def einrichten(laeufer):
    return Einbau(laeufer) if _an() else None
