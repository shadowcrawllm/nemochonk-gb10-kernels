"""Ausgabe-Sieb: Ziehen, Pruefen, Kandidatenliste und min_p; Einbau in den Server. Rechnung: Kopf von kernels/output_sieve/output_sieve.cu.

Schalter (Vorgabe aus, dann aendert dieses Modul nichts):
  GX_AUSGABE=0|regel|1|pruefe
      regel   heutige Ausgabeschicht, aber die eine Pruefregel (Rennen) und die Kandidatenliste; kein zusaetzlicher Speicher fuer Tabellen
      1       Ausgabeschicht ueber das Sieb, wo der Schritt es zulaesst, sonst wie regel
      pruefe  wie 1, dazu rechnet jeder Schritt alles mit den Originalgewichten nach (langsam, nicht zum Messen)
  GX_AUSGABE_K=5            Zuschlag in Streuungen der groben Stufe
  GX_AUSGABE_ZEILEN=32      bis zu so vielen Zeilen je Schritt, darueber der heutige Weg
  GX_AUSGABE_RAND=4.2       Tiefe der breiten Liste in Einheiten von Bewertung / Temperatur (4,2 = ln 64)
  GX_AUSGABE_LISTE=0|1      Liste auch ohne angemeldeten Entwerfer rechnen (nur zum Messen ihres Preises); mit melde_an laeuft sie von selbst
  GX_AUSGABE_MINP=0|1       auch Schritte mit min_p ueber das Sieb (Vorgabe aus: heutiger Weg, bis der Rauchtest rauch-liste bestanden ist)
  GX_AUSGABE_LIB=/gxs/_sieb_C.so, GX_AUSGABE_RICHTUNGEN=richtungen.pt neben dieser Datei, GX_AUSGABE_AUFTEILUNG=-1
Speicher: Kunde von gx_speicher, Name "gx_ausgabe" in GX_SPEICHER_KUNDEN. gpu_worker.py ruft nur gx_speicher.
Anschluss fuer den Entwerfer: gx_ausgabe.melde_an(nach_pruefung). Im Einsatz seit 29.12.2026.
"""
import ctypes as C
import json
import os
from dataclasses import dataclass

import numpy as np
import torch

V, D, KAND = 262144, 3072, 64
ZEIGER = ("tafel", "satz", "haupt", "skala", "ids", "zeilen", "mittel", "vorzeichen", "h", "temperatur", "minp", "seeds", "index", "pos", "entwurf",
          "maske", "maske_zeile", "gesperrt", "cu", "aus", "aus_zahl", "sieger", "kand_tok", "kand_wert", "kand_zahl", "kand_schranke", "bewertungen", "p")
LANG = ("h_schritt", "maske_schritt", "bewertungen_schritt")
GANZ = ("gruppen", "n", "nz", "anfragen", "spalten", "index64", "pos64", "entwurf64", "cu64", "fp32")
KOMMA = ("k_sicher", "spar", "rand")
STAT = ("zeilen", "kandidaten", "genau_gelesen", "gruppen_ungeschrieben", "ohne_sieger", "breite_listen", "schranke_ueber_letztem", "nachgelesen", "anfragen",
        "angenommen", "sieger_gesperrt", "minp_zweiter_durchgang", "breite_entfallen", "breite_enger")


class Arg(C.Structure):  # muss Feld fuer Feld zu struct Arg in sieb.cu passen (Groesse und Lage des letzten Felds werden beim Laden geprueft)
    _fields_ = [(n, C.c_void_p) for n in ZEIGER] + [(n, C.c_int64) for n in LANG] + [(n, C.c_int) for n in GANZ] + [(n, C.c_float) for n in KOMMA]


_lib = None


def lib():
    global _lib
    if _lib is None:
        b = C.CDLL(os.environ.get("GX_AUSGABE_LIB", "/gxs/_sieb_C.so"))
        for n in ("gx_sieb_puffer_bytes", "gx_sieb_stat_versatz", "gx_sieb_lage"):
            getattr(b, n).restype = C.c_longlong
        for n in ("gx_sieb_lauf", "gx_rennen_voll"):
            getattr(b, n).argtypes = [C.c_void_p, C.c_void_p]
        b.gx_sieb_lauf_bis.argtypes = [C.c_void_p, C.c_void_p, C.c_int]
        b.gx_rauschen.argtypes = [C.c_void_p] * 4 + [C.c_int, C.c_void_p]
        if b.gx_sieb_arg_bytes() != C.sizeof(Arg) or b.gx_sieb_arg_rand() != Arg.rand.offset:
            raise RuntimeError(f"Arg passt nicht: Kern {b.gx_sieb_arg_bytes()}, Python {C.sizeof(Arg)} Byte")
        _lib = b
    return _lib


def _strom():
    return torch.cuda.current_stream().cuda_stream


def _z(t):
    return None if t is None else t.data_ptr()


def _lang(t):
    return int(t is not None and t.dtype == torch.int64)


# ---------------------------------------------------------------- Drehung wie im Kern "vorbereiten"
def _hadamard(x):
    n = x.shape[0]
    x = x.reshape(n, 3, 1024)
    h = 1
    while h < 1024:
        x = x.reshape(n, 3, 1024 // (2 * h), 2, h)
        x = torch.stack((x[:, :, :, 0] + x[:, :, :, 1], x[:, :, :, 0] - x[:, :, :, 1]), 3)
        h *= 2
    return x.reshape(n, 3, 1024) / 32.0


def drehe(x, vz):
    """x [n, 3072] FP32, vz [2, 3072] mit +-1. Orthogonal: Laengen und Skalarprodukte bleiben."""
    x = _hadamard(x * vz[0])
    u, v, w = x[:, 0], x[:, 1], x[:, 2]
    x = torch.stack(((u + v + w) * 3 ** -0.5, (u - w) * 2 ** -0.5, (u - 2 * v + w) * 6 ** -0.5), 1)
    return _hadamard(x.reshape(-1, D) * vz[1]).reshape(-1, D)


class Listen:
    """Feste Felder fuer die Kandidaten; gelten bis zur naechsten Pruefung."""

    def __init__(self, zeilen, geraet):
        self.tok = torch.full((zeilen, KAND), -1, dtype=torch.int32, device=geraet)
        self.wert = torch.zeros((zeilen, KAND), dtype=torch.float32, device=geraet)
        self.zahl = torch.zeros(zeilen, dtype=torch.int32, device=geraet)
        self.schranke = torch.zeros(zeilen, dtype=torch.float32, device=geraet)


class Rennen:
    """Die Pruefregel ueber fertige Bewertungen und, wenn eine Tafel da ist, ueber das Sieb. Alle Felder leben bis zum Ende des Laufs."""

    def __init__(self, geraet="cuda", rand=4.2, puffer=None):
        self.rand = rand
        self.puffer = torch.zeros(lib().gx_sieb_puffer_bytes(), dtype=torch.uint8, device=geraet) if puffer is None else puffer
        self.listen = Listen(lib().gx_rennen_zeilen_max(), geraet)

    def _arg(self, n, aus, temperatur, minp, seeds, index, pos, entwurf, gesperrt, cu, aus_zahl, sieger, liste):
        for t, d in ((temperatur, torch.float32), (minp, torch.float32), (seeds, torch.int64), (aus_zahl, torch.int32), (sieger, torch.int64), (aus, torch.int64)):
            assert t is None or (t.dtype == d and t.is_contiguous()), (t.dtype, d)
        for t in (index, pos, entwurf, cu):
            assert t is None or (t.dtype in (torch.int32, torch.int64) and t.is_contiguous()), t.dtype
        assert gesperrt is None or (gesperrt.dtype in (torch.bool, torch.uint8) and gesperrt.is_contiguous())
        a = Arg(p=_z(self.puffer), temperatur=_z(temperatur), minp=_z(minp), seeds=_z(seeds), index=_z(index), pos=_z(pos), entwurf=_z(entwurf),
                gesperrt=_z(gesperrt), cu=_z(cu), aus=_z(aus), aus_zahl=_z(aus_zahl), sieger=_z(sieger), n=n, rand=self.rand,
                anfragen=0 if cu is None else cu.numel() - 1, spalten=0 if cu is None else aus.shape[1],
                index64=_lang(index), pos64=_lang(pos), entwurf64=_lang(entwurf), cu64=_lang(cu))
        if liste:
            li = self.listen
            a.kand_tok, a.kand_wert, a.kand_zahl, a.kand_schranke = _z(li.tok), _z(li.wert), _z(li.zahl), _z(li.schranke)
        return a

    def voll(self, bewertungen, aus, *, temperatur=None, seeds=None, index=None, pos=None, entwurf=None, gesperrt=None, cu=None, aus_zahl=None,
             sieger=None, liste=False):
        """bewertungen [n, V] BF16 oder FP32, Temperatur und Masken schon angewandt."""
        b = bewertungen
        assert b.shape[1] == V and b.stride(1) == 1 and b.dtype in (torch.bfloat16, torch.float32), (b.shape, b.dtype)
        a = self._arg(b.shape[0], aus, temperatur, None, seeds, index, pos, entwurf, gesperrt, cu, aus_zahl, sieger, liste)
        a.bewertungen, a.bewertungen_schritt, a.fp32 = _z(b), b.stride(0) if b.shape[0] > 1 else V, int(b.dtype == torch.float32)
        rc = lib().gx_rennen_voll(C.byref(a), _strom())
        if rc:
            raise RuntimeError(f"gx_rennen_voll: {rc}")
        return aus

    def stand(self, leeren=False):
        o = lib().gx_sieb_stat_versatz()
        s = self.puffer[o:o + 128].view(torch.int64)
        v = s.tolist()
        if leeren:
            s.zero_()
        return dict(zip(STAT, v))


def _auf(x):
    """positive FP32 nach BF16, aufgerundet: (Bitmuster int64, Wert FP32)"""
    b = (x.float().clamp_min(0).contiguous().view(torch.int32).long() + 0xFFFF) >> 16
    return b, (b << 16).int().view(torch.float32)


class Tafel(Rennen):
    """Vorstufe (K Hauptrichtungen in 4 Bit, M gedrehte Vorzeichen), Nachlesesatz je Token, dazu die gemeinsamen Originalzeilen in BF16. Alle Tokens
    (ids=None) oder eine Auswahl. K und M stehen in der Bibliothek fest; richtungen: Datei von kernels/output_sieve/make_directions.py, nur noetig bei K > 0."""

    @staticmethod
    def bytes_fuer(n):
        g = (n + 63) // 64
        return g * lib().gx_sieb_gruppe_bytes() + g * 64 * lib().gx_sieb_satz_bytes()

    def __init__(self, zeilen, ids=None, k=5.0, saat=20261228, rand=4.2, platz=None, puffer=None, richtungen=None, spar=.6):
        assert zeilen.dtype == torch.bfloat16 and tuple(zeilen.shape) == (V, D) and zeilen.is_contiguous(), (zeilen.dtype, zeilen.shape)
        g, L = zeilen.device, lib()
        super().__init__(g, rand, puffer)
        self.zeilen, self.ids, self.k, self.spar = zeilen, None, k, spar
        self.K, self.M, self.GB, self.SATZ = L.gx_sieb_k(), L.gx_sieb_m(), L.gx_sieb_gruppe_bytes(), L.gx_sieb_satz_bytes()
        K, M = self.K, self.M
        vz = (torch.randint(0, 2, (2, D), generator=torch.Generator().manual_seed(saat)) * 2 - 1)
        zwei = 2 ** torch.arange(32, dtype=torch.int64)
        self.vorzeichen = self._u32(((vz < 0).long().view(2, 96, 32) * zwei).sum(-1)).to(g).contiguous()
        self.vz = vz = vz.float().to(g)
        zwei = zwei.to(g)
        n = V if ids is None else int(ids.numel())
        self.gruppen = (n + 63) // 64
        if ids is not None:
            self.ids = torch.zeros(self.gruppen * 64, dtype=torch.int32, device=g)
            self.ids[:n] = ids.to(g).int()
        nr = torch.arange(V, device=g) if ids is None else ids.to(g).long()
        s = torch.zeros(D, dtype=torch.float64, device=g)
        for a in range(0, n, 8192):
            s += zeilen[nr[a:a + 8192]].double().sum(0)
        self.mittel = (s / n).float()
        self.haupt = self.skala = None
        if K:
            r = torch.load(richtungen or os.environ.get("GX_AUSGABE_RICHTUNGEN", os.path.join(os.path.dirname(os.path.abspath(__file__)), "richtungen.pt")), map_location="cpu")
            assert r["haupt"].shape[0] >= K and r["haupt"].shape[1] == D
            self.haupt = torch.linalg.qr(r["haupt"][:K].double().T)[0].T          # genau orthonormal, gleiche Reihenfolge
            self.haupt = (self.haupt * torch.sign((self.haupt * r["haupt"][:K]).sum(1, keepdim=True))).float().to(g).contiguous()
            self.stauch = r["stauchung"][:K].float().to(g)
            self.versatz = torch.rand(K, generator=torch.Generator().manual_seed(saat + 1)).to(g) - .5
            self.skala = torch.stack((1 / self.stauch, 8 + self.versatz), 1).contiguous()
        if platz is None:
            platz = torch.zeros(self.bytes_fuer(n), dtype=torch.uint8, device=g)
        b = self.gruppen * self.GB
        self.tafel, self.satz = platz[:b].view(self.gruppen, self.GB), platz[b:b + self.gruppen * 64 * self.SATZ].view(self.gruppen * 64, self.SATZ)
        # Lagekarten: welches Token und welche Richtung steckt in Faden, Wort, Bit (Rechnung wie die Matrixbloecke in "grob")
        fa, wo, bi = torch.meshgrid(torch.arange(32), torch.arange(8), torch.arange(32), indexing="ij")
        bl, i = 2 * (wo % 2) + bi % 8 // 4, bi % 4
        karte_m = ((16 * bl + fa // 4 + 8 * (i // 2)) * 128 + 32 * (wo // 2) + 4 * (fa % 4) + bi // 8 + 16 * (i % 2)).flatten().to(g)
        fa, wo, ni = torch.meshgrid(torch.arange(32), torch.arange(8), torch.arange(8), indexing="ij")
        karte_k = ((16 * (wo // 2) + fa // 4 + 8 * (wo % 2)) * 32 + 4 * (fa % 4) + ni // 2 + 16 * (ni % 2)).flatten().to(g)
        vier = 16 ** torch.arange(8, device=g)
        for a in range(0, self.gruppen * 64, 8192):                  # ganze Gruppen; Plaetze hinter n bleiben leer (Beiwert 0)
            m = min(8192, self.gruppen * 64 - a)
            w = torch.zeros((m, D), device=g)
            hier = nr[a:min(a + m, n)]
            w[:hier.numel()] = zeilen[hier].float() - self.mittel
            G = m // 64
            tafel, satz = self.tafel[a // 64:a // 64 + G], self.satz[a:a + m]
            sk_bits, sk = torch.zeros(m, dtype=torch.int64, device=g), torch.zeros(m, device=g)
            if K:
                wk = w @ self.haupt.T
                w = w - wk @ self.haupt
                u = wk * self.stauch
                sk_bits, sk = _auf(u.abs().amax(1) / 7)
                code = ((u / sk.clamp_min(1e-30)[:, None] + self.versatz).round().clamp(-8, 7) + 8).long()
                k_teil = (code.view(G, 64, K // 32, 32).transpose(1, 2).reshape(G, K // 32, 2048)[:, :, karte_k].view(G, K // 32, 256, 8) * vier).sum(-1)
                tafel[:, 512:512 + K // 32 * 1024] = self._u32(k_teil).contiguous().view(torch.uint8).view(G, -1)
                satz[:, 384:384 + K // 2] = self._u32((code.view(m, K // 8, 8) * vier).sum(-1)).contiguous().view(torch.uint8).view(m, -1)
            w = drehe(w, vz)
            plus = (w > 0).long()
            m_teil = (plus[:, :M].reshape(G, 64, M // 128, 128).transpose(1, 2).reshape(G, M // 128, 8192)[:, :, karte_m].view(G, M // 128, 256, 32) * zwei).sum(-1)
            tafel[:, 512 + K // 32 * 1024:] = self._u32(m_teil).contiguous().view(torch.uint8).view(G, -1)
            satz[:, :384] = self._u32((plus.view(m, 96, 32) * zwei).sum(-1)).contiguous().view(torch.uint8).view(m, -1)
            l2 = (w * w).sum(-1)
            for grob, breite in ((True, M), (False, D)):
                l1 = w[:, :breite].abs().sum(-1)
                gut = l1 > 0
                f = torch.where(gut, l2 / l1.clamp_min(1e-30), 0)
                c2 = torch.where(gut, l1 ** 2 / (breite * l2.clamp_min(1e-30)), 1.0).clamp(max=1.0)
                e = (l2 * (1 - c2) / c2 / (D - 1)).clamp_min(0).sqrt()
                if grob:
                    e_bits = _auf(e)[0]
                    tafel[:, :512] = torch.stack((f.contiguous().view(torch.int32), self._u32(e_bits | (sk_bits << 16))), 1).contiguous().view(torch.uint8).view(G, 512)
                else:
                    o = 384 + K // 2
                    satz[:, o:o + 12] = torch.stack((f, e, sk), 1).contiguous().view(torch.uint8).view(m, 12)

    @staticmethod
    def _u32(x):
        return torch.where(x >= 2 ** 31, x - 2 ** 32, x).int()

    def bytes_grob(self):
        return self.tafel.numel()

    def zwischen(self, was, form, art):
        """Zwischenwerte des letzten Laufs aus dem Puffer (nur Probe): 0 gkey, 1 o, 2 hk, 3 qm, 4 qb."""
        o, n = lib().gx_sieb_lage(was), int(np.prod(form)) * torch.empty(0, dtype=art).element_size()
        return self.puffer[o:o + n].view(art).view(*form)

    def lauf(self, h, aus, *, temperatur=None, minp=None, seeds=None, index=None, pos=None, entwurf=None, maske=None, maske_zeile=None, gesperrt=None,
             cu=None, aus_zahl=None, sieger=None, liste=False, bis=0):
        """h [n, 3072] BF16. aus int64 [n] oder [anfragen, spalten] mit cu. maske [m, V/32] int32 mit maske_zeile [n]. Mit minp hoechstens 16 Zeilen."""
        assert h.dtype == torch.bfloat16 and h.shape[1] == D and h.stride(1) == 1, (h.dtype, h.shape)
        a = self._arg(h.shape[0], aus, temperatur, minp, seeds, index, pos, entwurf, gesperrt, cu, aus_zahl, sieger, liste)
        a.tafel, a.satz, a.haupt, a.skala, a.ids, a.zeilen, a.mittel, a.vorzeichen = (_z(x) for x in (
            self.tafel, self.satz, self.haupt, self.skala, self.ids, self.zeilen, self.mittel, self.vorzeichen))
        a.h, a.h_schritt, a.gruppen, a.k_sicher, a.spar = _z(h), h.stride(0) if h.shape[0] > 1 else D, self.gruppen, self.k * 1.02, self.spar
        if maske is not None:
            assert maske.dtype == torch.int32 and maske_zeile.dtype == torch.int32 and maske_zeile.numel() == h.shape[0]
            a.maske, a.maske_zeile, a.maske_schritt = _z(maske), _z(maske_zeile), maske.stride(0) if maske.shape[0] > 1 else maske.shape[1]
        rc = lib().gx_sieb_lauf_bis(C.byref(a), _strom(), bis)
        if rc:
            raise RuntimeError(f"gx_sieb_lauf: {rc}")
        return aus


def rauschen(seed, pos, tok):
    """Das Rauschen der Kerne an festen Tripeln, zum Vergleich mit dem Fork und dem Entwerfer."""
    aus = torch.empty(seed.numel(), dtype=torch.float32, device=seed.device)
    rc = lib().gx_rauschen(_z(seed), _z(pos), _z(tok), _z(aus), seed.numel(), _strom())
    if rc:
        raise RuntimeError(f"gx_rauschen: {rc}")
    return aus


def lade_zeilen(geraet="cuda", wurzel=None, ziel=None):
    from safetensors import safe_open
    wurzel = wurzel or os.environ.get("GX_MTP_DRAFT_VOCAB_PATH", "/model")
    datei = json.load(open(os.path.join(wurzel, "consolidated.safetensors.index.json")))["weight_map"]["output.weight"]
    with safe_open(os.path.join(wurzel, datei), framework="pt", device="cpu") as f:
        w = f.get_tensor("output.weight").to(torch.bfloat16)
        return w.to(geraet).contiguous() if ziel is None else ziel.view(torch.bfloat16).view(V, D).copy_(w)


# ---------------------------------------------------------------- Anschluss fuer den Entwerfer
@dataclass
class Pruefung:
    """Was nach jeder Pruefung mit Entwuerfen feststeht. Alles GPU-Felder, gueltig bis zur naechsten Pruefung; nichts davon festhalten.
    Zeilen = Textstellen des Schritts, nach Anfrage geordnet (cu). Bewertung = Bewertung / Temperatur nach allen Filtern, ohne Rauschen."""
    sieger: torch.Tensor        # int64 [Zeilen]
    kand_tok: torch.Tensor      # int32 [Zeilen, 64], absteigend nach Bewertung + Rauschen, -1 = leer
    kand_wert: torch.Tensor     # fp32  [Zeilen, 64]
    kand_zahl: torch.Tensor     # int32 [Zeilen]
    schranke: torch.Tensor      # fp32  [Zeilen]: Bewertung + Rauschen jedes nicht gelisteten Tokens liegt hoechstens hier
    zahl: torch.Tensor          # int32 [Anfragen]: angenommene Entwuerfe + 1. Zeugen sind die Zeilen cu[i] + zahl[i] und folgende
    entwurf: torch.Tensor       # [Zeilen] Eingabe-Token je Zeile, -1 = Platzhalter
    gesperrt: torch.Tensor | None
    cu: torch.Tensor
    pos: torch.Tensor
    idx_mapping: torch.Tensor
    expanded_idx_mapping: torch.Tensor
    temperatur: torch.Tensor
    seeds: torch.Tensor


_haken, _mit_sperre = [], False


def melde_an(nach_pruefung, sperrt=False):
    """nach_pruefung(Pruefung) wird nach JEDER Pruefung mit Entwuerfen gerufen, auf jedem Weg, ausserhalb der Graphen, vor dem naechsten Entwurf.
    sperrt=True: input_batch.is_padding kennzeichnet gesperrte Zeilen und wird beachtet. Ab der Anmeldung gibt es keinen Weg mehr mit der alten Regel."""
    global _mit_sperre
    if os.environ.get("GX_AUSGABE", "0") == "0":
        raise RuntimeError("gx_ausgabe.melde_an: GX_AUSGABE ist aus, die gemeinsame Pruefregel laeuft nicht")
    _haken.append(nach_pruefung)
    _mit_sperre = _mit_sperre or sperrt


# ---------------------------------------------------------------- Speicher (Kunde von gx_speicher)
def bedarf():
    if os.environ.get("GX_AUSGABE", "0") not in ("1", "pruefe"):
        return {}
    return {"ausgabe_zeilen": V * D * 2, "ausgabe_sieb": Tafel.bytes_fuer(V), "ausgabe_puffer": lib().gx_sieb_puffer_bytes()}


def einrichten(laeufer):
    return einhaengen(laeufer)


# ---------------------------------------------------------------- Einbau in den Server
class Ausgabe:
    def __init__(self, laeufer):
        self.l, self.modus = laeufer, os.environ["GX_AUSGABE"]
        if self.modus not in ("regel", "1", "pruefe"):
            raise RuntimeError(f"GX_AUSGABE={self.modus}: erlaubt sind 0, regel, 1, pruefe")
        g, rand = laeufer.device, float(os.environ.get("GX_AUSGABE_RAND", "4.2"))
        self.immer_liste, self.minp_an = (os.environ.get(n, "0") == "1" for n in ("GX_AUSGABE_LISTE", "GX_AUSGABE_MINP"))
        self.max_zeilen, self.max_voll = min(int(os.environ.get("GX_AUSGABE_ZEILEN", "32")), lib().gx_sieb_zeilen_max()), lib().gx_rennen_zeilen_max()
        self.sieb = self.modus != "regel"
        auf = int(os.environ.get("GX_AUSGABE_AUFTEILUNG", "-1"))
        if auf >= 0 and lib().gx_sieb_aufteilung(auf):
            raise RuntimeError("GX_AUSGABE_AUFTEILUNG nicht angenommen")
        if self.sieb:
            import gx_speicher as S
            if not S.an():
                raise RuntimeError("GX_AUSGABE braucht GX_SPEICHER=1 mit dem Kunden gx_ausgabe")
            self.r = Tafel(lade_zeilen(ziel=S.nimm("ausgabe_zeilen")), k=float(os.environ.get("GX_AUSGABE_K", "5")), rand=rand, platz=S.nimm("ausgabe_sieb"),
                           puffer=S.nimm("ausgabe_puffer"))
        else:
            self.r = Rennen(g, rand)
        self.sieger = torch.zeros(self.max_voll, dtype=torch.int64, device=g)
        self.gesperrt, self.schritte, self.umgangen, self.gruende, self.p = None, 0, 0, {}, dict.fromkeys(("zeilen", "falsch", "knapp", "listen", "fehlt", "annahme", "vier_bit"), 0)
        self.fremd = self._merke_filter(laeufer.sampler)
        self._regel_einhaengen()
        print(f"GX_AUSGABE: bereit, Modus {self.modus}" + (f", grobe Tafel {self.r.bytes_grob() / 1e6:.0f} MB, K {self.r.K}, M {self.r.M}, bis {self.max_zeilen} Zeilen"
                                                         if self.sieb else ""), flush=True)

    @staticmethod
    def _merke_filter(s):
        """fremd[Platz] = diese Anfrage nutzt Strafen, Verbote, Denkbudget oder eigene Filter. Gefragt werden die Filter selbst: add_request sagt es."""
        fremd = np.zeros(len(s.needs_logits_processing), dtype=bool)

        def huelle(alt):
            def neu(i, p):
                ja = alt(i, p)
                fremd[i] |= bool(ja)
                return ja
            return neu

        for q in (s.thinking_budget_state, *s.logits_processors):
            q.add_request = huelle(q.add_request)
        alle = s.add_request

        def add_request(i, p):
            fremd[i] = False
            return alle(i, p)

        s.add_request = add_request
        return fremd

    def liste_noetig(self):
        return bool(_haken) or self.immer_liste

    def _melden(self, zahl, entwurf, cu, pos, idx, exp, temperatur, seeds):
        n, li = entwurf.shape[0], self.r.listen
        if _haken:
            p = Pruefung(self.sieger[:n], li.tok[:n], li.wert[:n], li.zahl[:n], li.schranke[:n], zahl, entwurf, self.gesperrt, cu, pos, idx, exp, temperatur, seeds)
            for f in _haken:
                f(p)

    def _regel_einhaengen(self):
        """Ersetzt die Pruefung des heutigen Wegs durch dieselbe Regel, derselbe Kern "abschluss"."""
        from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs
        alt = rs.rejection_sample

        def regel(bewertungen, draft_logits_cache, draft_sampled, cu_num_logits, pos, idx_mapping, expanded_idx_mapping, expanded_local_pos, temperature, seed,
                  num_speculative_steps, synthetic_conditional_rates=None, **rest):
            fremd = (draft_logits_cache is not None or synthetic_conditional_rates is not None or rest.get("contexts") is not None or rest.get("use_fp64")
                     or rest.get("use_block_verification") or rest.get("fly_window_size") or bewertungen.shape[1] != V or bewertungen.shape[0] > self.max_voll)
            if fremd:
                if _haken:
                    raise RuntimeError("GX_AUSGABE: Pruefung verlangt eine andere Regel, der Entwerfer kennt aber das Rauschen")
                return alt(bewertungen, draft_logits_cache, draft_sampled, cu_num_logits, pos, idx_mapping, expanded_idx_mapping, expanded_local_pos,
                           temperature, seed, num_speculative_steps, synthetic_conditional_rates, **rest)
            n, b = draft_sampled.shape[0], cu_num_logits.shape[0] - 1
            aus = torch.empty((b, num_speculative_steps + 1), dtype=torch.int64, device=pos.device)
            zahl = torch.empty(b, dtype=torch.int32, device=pos.device)
            self.r.voll(bewertungen, aus, temperatur=temperature, seeds=seed, index=expanded_idx_mapping, pos=pos, entwurf=draft_sampled, gesperrt=self.gesperrt,
                        cu=cu_num_logits, aus_zahl=zahl, sieger=self.sieger[:n], liste=self.liste_noetig())
            self._melden(zahl, draft_sampled, cu_num_logits, pos, idx_mapping, expanded_idx_mapping, temperature, seed)
            return aus, zahl

        rs.rejection_sample = regel

    def hindernis(self, ib):
        """Grund, warum dieser Schritt die heutige Ausgabeschicht braucht, sonst None. Nur CPU-Felder, kein Warten auf die GPU."""
        l, s = self.l, self.l.sampler
        if not self.sieb:
            return "modus"
        if l.batch_sharder is not None or l.masked_token_ids is not None or l.adaptive_verification is not None or l.pcp_manager is not None:
            return "aufbau"
        if ib.num_reqs < 1 or not 1 <= ib.logits_indices.shape[0] <= self.max_zeilen:
            return "zeilenzahl"
        if s.compute_nans or s.trace_replay_state is not None or s.return_sampling_mask or s.use_fp64_gumbel:
            return "pruefmodus"
        m, st = ib.idx_mapping_np, s.sampling_states
        if self.fremd[m].any():
            return "filter"
        if ((st.temperature.np[m] != 0) & ((st.top_k.np[m] != st.vocab_size) | (st.top_p.np[m] != 1))).any():
            return "top_k_top_p"
        if st.min_p.np[m].any() and (not self.minp_an or 2 * ib.logits_indices.shape[0] > lib().gx_sieb_zeilen_max()):
            return "min_p"
        if s.get_logprobs_dims(m) is not None:
            return "logprobs"
        r = l.rejection_sampler
        if r is not None and (r.watermark_key is not None or r.use_block_verification or r.fly_window_size or r.synthetic_conditional_rates is not None):
            return "annahmeregel"
        if ib.num_draft_tokens and (r is None or l.speculator is None or l.speculator.draft_logits is not None):
            return "gewuerfelte_entwuerfe"
        return None

    def _maske(self, ib, g):
        """Grammatik: Bitmasken wie apply_grammar_bitmask, dazu je Zeile die Nummer ihrer Maske. Beides liest der Kern direkt aus dem CPU-Speicher."""
        if g is None or not g.structured_output_request_ids:
            return {}
        w = self.l.structured_outputs_worker
        cu, platz = ib.cu_num_logits_np, {r: i for i, r in enumerate(ib.req_ids)}
        zeile, k = np.full(int(cu[-1]), -1, dtype=np.int32), 0
        for rid in g.structured_output_request_ids:
            b = platz[rid]
            for j in range(w.mask_stride):
                if cu[b] + j < cu[b + 1]:
                    zeile[cu[b] + j] = k
                k += 1
        assert k == g.grammar_bitmask.shape[0], (k, g.grammar_bitmask.shape)
        return dict(maske=w.grammar_bitmask.copy_to_uva(g.grammar_bitmask), maske_zeile=w.logits_indices.copy_to_uva(zeile))

    def ziehen(self, hidden_states, ib, g):
        from vllm.v1.worker.gpu.sample.output import SamplerOutput
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled, get_num_sampled_and_rejected
        s = self.l.sampler
        st, voraus = s.sampling_states, s.req_states.prefill_len.gpu
        h = hidden_states[ib.logits_indices]
        eingabe, pos = gather_draft_sampled(ib.input_ids, ib.positions, ib.logits_indices, ib.expanded_idx_mapping, ib.expanded_local_pos, voraus)
        n, mit = h.shape[0], ib.num_draft_tokens > 0
        aus = torch.empty((ib.num_reqs, self.l.rejection_sampler.num_speculative_steps + 1 if mit else 1), dtype=torch.int64, device=h.device)
        zahl = torch.empty(ib.num_reqs, dtype=torch.int32, device=h.device)
        self.r.lauf(h, aus, temperatur=st.temperature.gpu, minp=st.min_p.gpu if st.min_p.np[ib.idx_mapping_np].any() else None, seeds=st.seeds.gpu,
                    index=ib.expanded_idx_mapping, pos=pos, entwurf=eingabe if mit else None, gesperrt=self.gesperrt, cu=ib.cu_num_logits, aus_zahl=zahl,
                    sieger=self.sieger[:n], liste=mit and self.liste_noetig(), **self._maske(ib, g))
        if self.modus == "pruefe":
            self.pruefe(h, ib, g, eingabe, pos, aus, zahl, mit)
        if mit:
            self._melden(zahl, eingabe, ib.cu_num_logits, pos, ib.idx_mapping, ib.expanded_idx_mapping, st.temperature.gpu, st.seeds.gpu)
        zahl, verworfen = get_num_sampled_and_rejected(zahl, ib.seq_lens, ib.cu_num_logits, ib.idx_mapping, voraus)
        return SamplerOutput(sampled_token_ids=aus, logprobs_tensors=None, num_nans=None, num_sampled=zahl, num_rejected=verworfen, sampling_mask_tensors=None)

    def melde(self):
        self.schritte += 1
        if self.schritte in (1, 100, 1000) or self.schritte % (200 if self.modus == "pruefe" else 5000) == 0:
            print(f"GX_AUSGABE: {self.schritte} Schritte ueber das Sieb, {self.umgangen} auf dem heutigen Weg {self.gruende}, {self.r.stand()}"
                  + (f", geprueft {self.p}" if self.modus == "pruefe" else ""), flush=True)

    def pruefe(self, h, ib, g, eingabe, pos, aus, zahl, mit):
        """Dieselbe Aufgabe mit den Originalgewichten ueber den ganzen Wortschatz, dieselben Filter des Forks, dann gx_rennen_voll. Wartet auf die GPU."""
        s, st, n, p = self.l.sampler, self.l.sampler.sampling_states, h.shape[0], self.p
        z = torch.empty((n, V), dtype=torch.float32, device=h.device)
        for a in range(0, V, 32768):
            z[:, a:a + 32768] = h.float() @ self.r.zeilen[a:a + 32768].float().T
        p["vier_bit"] += int((self.l.model.compute_logits(h).argmax(-1) != z.argmax(-1)).sum())
        if g is not None and g.structured_output_request_ids:
            self.l.structured_outputs_worker.apply_grammar_bitmask(z, ib, g.structured_output_request_ids, g.grammar_bitmask)
        z = s.apply_sampling_params(z, ib.expanded_idx_mapping, ib.idx_mapping, ib.idx_mapping_np, pos, eingabe, ib.expanded_local_pos,
                                    ib.seq_lens_cpu_upper_bound.numpy(), skip_top_k_top_p=True)
        if not hasattr(self, "gegen"):
            self.gegen = Rennen(h.device, self.r.rand)
        aus2, zahl2, sieger2 = torch.empty_like(aus), torch.empty_like(zahl), torch.empty(n, dtype=torch.int64, device=h.device)
        self.gegen.voll(z, aus2, temperatur=st.temperature.gpu, seeds=st.seeds.gpu, index=ib.expanded_idx_mapping, pos=pos, entwurf=eingabe if mit else None,
                        gesperrt=self.gesperrt, cu=ib.cu_num_logits, aus_zahl=zahl2, sieger=sieger2, liste=mit)
        p["zeilen"] += n
        eins = self.sieger[:n]
        heiss = st.temperature.gpu[ib.expanded_idx_mapping.long()] > 0
        saat = st.seeds.gpu[ib.expanded_idx_mapping.long()]

        def summe(tok):                                               # Bewertung + Rauschen dieses Tokens je Zeile
            return z.gather(1, tok[:, None])[:, 0] + torch.where(heiss, rauschen(saat, pos.long().contiguous(), tok.contiguous()), 0)

        anders = eins != sieger2
        if bool(anders.any()):
            abstand = (summe(sieger2) - summe(eins))[anders]
            p["knapp"] += int((abstand < 5e-3).sum())
            p["falsch"] += int((~(abstand < 5e-3)).sum())
        elif not torch.equal(aus, aus2) or not torch.equal(zahl, zahl2):
            p["annahme"] += 1                                         # gleiche Sieger, andere Annahme: darf nie vorkommen
        if mit and self.liste_noetig() and not bool(anders.any()):
            a, b, cu = self.r.listen, self.gegen.listen, ib.cu_num_logits.tolist()
            for i, k in enumerate(zahl.tolist()):
                for r in range(cu[i] + k, cu[i + 1]):
                    if int(eingabe[r]) < 0 or not bool(heiss[r]) or (self.gesperrt is not None and bool(self.gesperrt[r])):
                        continue
                    p["listen"] += 1
                    hier = set(a.tok[r, :int(a.zahl[r])].tolist())
                    m = b.tok[r, :int(b.zahl[r])].long()
                    w = b.wert[r, :m.numel()] + rauschen(saat[r].expand(m.numel()).contiguous(), pos[r].long().expand(m.numel()).contiguous(), m)
                    p["fehlt"] += sum(1 for t, x in zip(m.tolist(), w.tolist()) if x > float(a.schranke[r]) + 5e-3 and t not in hier)


def einhaengen(laeufer):
    """Einmal je ModelRunner nach dem Laden der Gewichte und VOR der Bestimmung des freien Speichers rufen (macht gx_speicher.nach_dem_laden)."""
    if os.environ.get("GX_AUSGABE", "0") == "0":
        return None
    a, alt = Ausgabe(laeufer), laeufer.sample

    def sample(hidden_states, input_batch, grammar_output):
        a.gesperrt = input_batch.is_padding[input_batch.logits_indices] if _mit_sperre and input_batch.num_draft_tokens else None
        grund = a.hindernis(input_batch)
        if grund:
            a.umgangen += 1
            a.gruende[grund] = a.gruende.get(grund, 0) + 1
            return alt(hidden_states, input_batch, grammar_output)
        o = a.ziehen(hidden_states, input_batch, grammar_output)
        a.melde()
        return o, o.num_sampled, o.num_rejected

    laeufer.sample = sample
    return a
