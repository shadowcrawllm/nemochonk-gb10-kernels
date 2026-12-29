# Die Rechnung je Token (Abklingen, drei Spiegelungen, Ausgabe) ist aus vllm/models/mistral/mistral_large5/nvidia/gdp_decode_triton.py uebernommen
# (Apache-2.0, Copyright contributors to the vLLM project), geaendert 2026 fuer den GB10.
"""Delta-Zustand mit faulem Grundbild: Statt nach jedem Token ein volles Zustandsbild zu schreiben (786 KB je Schicht), bleibt ein Grundbild liegen,
und je Token kommen nur Abklingfaktor, k und u dazu (37 KB). Der naechste Schritt laedt das Grundbild, spielt die angenommenen Tokens nach und rechnet
weiter: dieselben Befehle, dieselben Zahlen. Erst nach GX_DELTA_FAUL Tokens entsteht ein neues Grundbild. (Fuer Mamba2 hat der Fork dasselbe Prinzip
eingebaut, "ReplaySSM"; fuer diese Delta-Schicht gibt es das dort nicht.)

Schalter (Vorgabe aus, dann aendert dieses Modul nichts):
  GX_DELTA=0|1|pruefe   pruefe: schreibt daneben alle Bilder wie heute in einen Schatten und vergleicht jedes nachgespielte Bit (1,2 GB mehr, langsamer)
  GX_DELTA_FAUL=8       so viele Tokens darf das Grundbild alt sein, bevor es neu geschrieben wird; 1 = Grundbild in jedem Schritt

Woran niemand vorbeikommt (jede Kachel entscheidet selbst, auf der GPU, ohne Warten auf die CPU):
  1. Das Grundbild liegt immer in Spalte 0 des Fensters. Der Kopf je Anfrage, Schicht und Kachel merkt sich Platznummer, Tokenzahl und Pruefsumme.
     Schreibt irgendwer anders dorthin (Einlesen, Kopie an der Blockgrenze, Treffer im Zwischenspeicher), passt die Pruefsumme nicht mehr, und das Bild
     gilt so wie heute. Dieselbe Pruefsumme bei alter Mitschrift (gleicher Prompt noch einmal) faellt an der Tokenzahl auf.
  2. In den letzten RAND Tokens vor einer Blockgrenze schreibt jeder Schritt alle Bilder wie heute: Dort lesen mamba_utils.py (Sichern der Grenze,
     Umzug in den naechsten Block) und der Zwischenspeicher.
  3. Endet eine Anfrage, wird Spalte 0 ausgeschrieben, mit dem Zustand nach dem ersten Token des zuletzt gelaufenen Schritts, genau wie heute.
Eingehaengt zur Laufzeit in MistralGDPAttention._decode, ModelState.preprocess_state und ModelRunner.finish_requests; gdp.py bleibt unveraendert.
Im Einsatz seit 29.12.2026 (Runde 7). Braucht gx_speicher.py im selben Ordner."""
import hashlib
import inspect
import os

import torch

from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.torch_utils import async_tensor_h2d

H, V, D, BV, KACHELN, FENSTER = 24, 64, 128, 32, 2, 3
EINTRAG = 416                    # 32-Bit-Worte je Token und Kopf: 1 Abklingfaktor, 3 Teiler, 3 x 64 u in FP32, 3 x 128 k in BF16, Rest frei (13 Zeilen zu 128 Byte)
KOPF = 8                         # Worte je Kachel: Platz des Grundbilds (-1: keins), Tokens darin, Tokens vor dem letzten Schritt, dessen Laenge, Pruefsumme
RAND = 10                        # zwei Fenster und etwas Luft: groesstes Fenster des Kerns ist 4
ZAEHLER = ("nachgespielt", "bild_wie_heute", "neues_grundbild", "volle_schritte", "unmoeglich", "verglichen", "falsche_zahlen", "ausgeschrieben")
STEMPEL_DECODE = "ee3791f92dfd4cf9"   # Quelltext von MistralGDPAttention._decode in gdp.py nach allen Patches dieses Repos, darauf ist der Ersatz gebaut


@triton.jit(do_not_specialize=["num_slots", "num_tokens"])
def _gdp_faul_kernel(
    Q, K, V_, G, Beta, A_log_ptr, Dt_bias_ptr, DECAY_LOWER_BOUND, State, Slots, Offsets, Accepted, Out, Pos, Voll, Platz, Kopf, Log, Zaehler, Schatten,
    num_slots, num_tokens,
    Q_STRIDES: tl.constexpr, K_STRIDES: tl.constexpr, V_STRIDES: tl.constexpr, G_STRIDES: tl.constexpr, BETA_STRIDES: tl.constexpr, SLOT_STRIDES: tl.constexpr,
    STATE_STRIDE: tl.constexpr, WINDOW: tl.constexpr, H: tl.constexpr, BK: tl.constexpr, VALUE_DIM: tl.constexpr, BV: tl.constexpr, KACHELN: tl.constexpr,
    SCALE: tl.constexpr, HAS_LOWER_BOUND: tl.constexpr, RING: tl.constexpr, FAUL: tl.constexpr, EINTRAG: tl.constexpr, KOPF: tl.constexpr, PRUEFE: tl.constexpr,
):
    seq, head, tile_v = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    start = tl.load(Offsets + seq).to(tl.int64)
    end = tl.load(Offsets + seq + 1).to(tl.int64)
    if start < 0 or end > num_tokens or end <= start or end - start > WINDOW:
        return
    slots = Slots + seq.to(tl.int64) * SLOT_STRIDES[0]
    src_col = tl.load(Accepted + seq).to(tl.int64) - 1
    if src_col < 0 or src_col >= WINDOW:
        return
    src_slot = tl.load(slots + src_col * SLOT_STRIDES[1]).to(tl.int64)
    if src_slot <= 0 or src_slot >= num_slots:
        return
    basis = tl.load(slots).to(tl.int64)

    key = tl.arange(0, BK)
    value = tile_v * BV + tl.arange(0, BV)
    kachel = (head * VALUE_DIM + value[:, None]) * BK + key[None, :]
    state_tile = State + kachel
    platz = tl.load(Platz + seq).to(tl.int64)
    c = tl.load(Pos + seq).to(tl.int64)
    if platz < 0:
        return
    voll_zahl = tl.load(Voll + seq)
    voll, spart = voll_zahl != 0, voll_zahl == 0
    kopf = Kopf + ((platz * H + head) * KACHELN + tile_v) * KOPF
    log = Log + (platz * RING * H + head) * EINTRAG
    zaehlt = head == 0 and tile_v == 0

    # Gilt die Mitschrift? Platz und Pruefsumme des Grundbilds, dazu die Tokenzahl
    k_platz = tl.load(kopf).to(tl.int64)
    k_basis = tl.load(kopf + 1).to(tl.int64)
    k_c = tl.load(kopf + 2).to(tl.int64)
    k_laenge = tl.load(kopf + 3).to(tl.int64)
    k_summe = tl.load(kopf + 4)
    state = tl.load(state_tile + basis * STATE_STRIDE)
    summe = tl.sum(tl.sum(state.to(tl.int32, bitcast=True), 1), 0)
    gleich = k_platz == basis and k_summe == summe
    faul = gleich and c >= k_c and c <= k_c + k_laenge and k_basis <= k_c
    if gleich and (c < k_c or c > k_c + k_laenge or k_basis > k_c):
        if c != k_basis or src_col != 0:            # Grundbild unberuehrt, aber die Tokenzahl passt nicht: darf nie vorkommen
            tl.atomic_add(Zaehler + 4, 1)
    neu = False
    if faul:
        for p in range(k_basis, c):
            e = log + (p % RING) * (H * EINTRAG)
            state *= tl.load(e)
            for update in tl.static_range(3):
                k = tl.load(e.to(tl.pointer_type(tl.bfloat16)) + (4 + 3 * VALUE_DIM) * 2 + update * BK + key).to(tl.float32)
                k = k / tl.load(e + 1 + update)
                u = tl.load(e + 4 + update * VALUE_DIM + value)
                state = tl.math.fma(u[:, None].broadcast_to(BV, BK), k[None, :].broadcast_to(BV, BK), state)   # ausdruecklich fma, sonst weichen die letzten Bits ab
        neu = c - k_basis >= FAUL
        if zaehlt:
            tl.atomic_add(Zaehler, 1)
        if PRUEFE:
            if c > k_c:
                sch = tl.load(Schatten + (platz * WINDOW + c - k_c - 1) * (H * VALUE_DIM * BK) + kachel)
                falsch = tl.sum(tl.sum((state.to(tl.int32, bitcast=True) != sch.to(tl.int32, bitcast=True)).to(tl.int32), 1), 0)
                tl.atomic_add(Zaehler + 5, 1)
                if falsch > 0:
                    tl.atomic_add(Zaehler + 6, falsch.to(tl.int64))
    else:
        k_basis = c
        if src_col > 0:
            state = tl.load(state_tile + src_slot * STATE_STRIDE)
            neu = True
        if zaehlt:
            tl.atomic_add(Zaehler + 1, 1)
    if voll:
        neu = False
        if zaehlt:
            tl.atomic_add(Zaehler + 3, 1)
    if neu:
        tl.store(state_tile + basis * STATE_STRIDE, state)
        summe = tl.sum(tl.sum(state.to(tl.int32, bitcast=True), 1), 0)
        k_basis = c
        if zaehlt:
            tl.atomic_add(Zaehler + 2, 1)

    # Match PyTorch FP32 gate rounding before the recurrent updates.
    neg_exp_a = -tldevice.exp(tl.load(A_log_ptr + head).to(tl.float32))
    dt_b = tl.load(Dt_bias_ptr + head).to(tl.float32)
    for token in range(start, end):
        g = tl.load(G + token * G_STRIDES[0] + head * G_STRIDES[1])
        x = g.to(tl.float32) + dt_b
        softplus = tl.where(x <= 20.0, tldevice.log1p(tldevice.exp(x)), x)
        g = neg_exp_a * softplus
        if HAS_LOWER_BOUND:
            g = tl.maximum(g, DECAY_LOWER_BOUND)
        abkling = exp(g)
        # Der Ring hat Platz fuer die alten und die neuen Tokens zugleich: Die andere Kachel dieses Kopfs darf die alten noch lesen
        e = log + ((c + token - start) % RING) * (H * EINTRAG)
        schreibe_k = tile_v == 0 and spart
        if schreibe_k:
            tl.store(e, abkling)
        state *= abkling
        k_ptr = K + token * K_STRIDES[0] + head * K_STRIDES[1] + key
        v_ptr = V_ + token * V_STRIDES[0] + head * V_STRIDES[1] + value
        beta_ptr = Beta + token * BETA_STRIDES[0] + head * BETA_STRIDES[1]
        for update in tl.static_range(3):
            k_roh = tl.load(k_ptr + update * K_STRIDES[2])
            k = k_roh.to(tl.float32)
            v = tl.load(v_ptr + update * V_STRIDES[2]).to(tl.float32)
            beta = tl.load(beta_ptr + update * BETA_STRIDES[2])
            beta = tldevice.div_rn(1.0, 1.0 + tldevice.exp(-beta.to(tl.float32)))
            teiler = tl.sqrt(tl.sum(k * k) + 1e-6)
            k = k / teiler
            v -= tl.sum(state * k[None, :], 1)
            v *= beta
            if schreibe_k:
                tl.store(e + 1 + update, teiler)
                tl.store(e.to(tl.pointer_type(tl.bfloat16)) + (4 + 3 * VALUE_DIM) * 2 + update * BK + key, k_roh)
            if spart:
                tl.store(e + 4 + update * VALUE_DIM + value, v)
            state = tl.math.fma(v[:, None].broadcast_to(BV, BK), k[None, :].broadcast_to(BV, BK), state)

        q = tl.load(Q + token * Q_STRIDES[0] + head * Q_STRIDES[1] + key)
        q = q.to(tl.float32)
        q = q / tl.sqrt(tl.sum(q * q) + 1e-6)
        q *= SCALE
        result = tl.sum(state * q[None, :], 1)
        tl.store(Out + (token * H + head) * VALUE_DIM + value, result)
        if voll:
            dst_slot = tl.load(slots + (token - start) * SLOT_STRIDES[1]).to(tl.int64)
            if dst_slot > 0 and dst_slot < num_slots:
                tl.store(state_tile + dst_slot * STATE_STRIDE, state)
        if PRUEFE:
            tl.store(Schatten + (platz * WINDOW + token - start) * (H * VALUE_DIM * BK) + kachel, state)

    if voll:
        tl.store(kopf, -1)
    else:
        tl.store(kopf, basis.to(tl.int32))
        tl.store(kopf + 1, k_basis.to(tl.int32))
        tl.store(kopf + 2, c.to(tl.int32))
        tl.store(kopf + 3, (end - start).to(tl.int32))
        tl.store(kopf + 4, summe)


@triton.jit
def _ausschreiben_kernel(State, Platz, Kopf, Log, Zaehler, STATE_STRIDE: tl.constexpr, H: tl.constexpr, BK: tl.constexpr, VALUE_DIM: tl.constexpr, BV: tl.constexpr,
                         KACHELN: tl.constexpr, RING: tl.constexpr, EINTRAG: tl.constexpr, KOPF: tl.constexpr):
    """Spalte 0 so hinterlassen wie heute: Zustand nach dem ersten Token des letzten Schritts. Ohne gueltige Mitschrift steht er dort schon."""
    head, tile_v = tl.program_id(1), tl.program_id(2)
    platz = tl.load(Platz + tl.program_id(0)).to(tl.int64)
    kopf = Kopf + ((platz * H + head) * KACHELN + tile_v) * KOPF
    basis = tl.load(kopf).to(tl.int64)
    if basis <= 0:
        return
    k_basis = tl.load(kopf + 1).to(tl.int64)
    k_c = tl.load(kopf + 2).to(tl.int64)
    key = tl.arange(0, BK)
    value = tile_v * BV + tl.arange(0, BV)
    ziel = State + basis * STATE_STRIDE + (head * VALUE_DIM + value[:, None]) * BK + key[None, :]
    state = tl.load(ziel)
    summe = tl.load(kopf + 4)
    tl.store(kopf, -1)                               # in jedem Fall: Die naechste Anfrage auf diesem Platz findet nie eine alte Mitschrift
    if tl.sum(tl.sum(state.to(tl.int32, bitcast=True), 1), 0) != summe:
        return                                       # inzwischen hat jemand anders dorthin geschrieben, das Bild gilt
    log = Log + (platz * RING * H + head) * EINTRAG
    for p in range(k_basis, k_c + 1):
        e = log + (p % RING) * (H * EINTRAG)
        state *= tl.load(e)
        for update in tl.static_range(3):
            k = tl.load(e.to(tl.pointer_type(tl.bfloat16)) + (4 + 3 * VALUE_DIM) * 2 + update * BK + key).to(tl.float32)
            k = k / tl.load(e + 1 + update)
            u = tl.load(e + 4 + update * VALUE_DIM + value)
            state = tl.math.fma(u[:, None].broadcast_to(BV, BK), k[None, :].broadcast_to(BV, BK), state)
    tl.store(ziel, state)
    if head == 0 and tile_v == 0:
        tl.atomic_add(Zaehler + 7, 1)


@triton.jit(do_not_specialize=["n"])
def _zeilen_kernel(Idx, Berechnet, Pos, Voll, Platz, n, BLOCK: tl.constexpr, RAND: tl.constexpr):
    """Je Zeile des Schritts: Tokens im Zustand vor dem Schritt, Platz der Anfrage, und ob die naechste Blockgrenze so nah ist, dass andere mitlesen."""
    z = tl.arange(0, 64)
    m = z < n
    idx = tl.load(Idx + z, mask=m, other=0)
    c = tl.load(Berechnet + idx, mask=m & (idx >= 0), other=0).to(tl.int32)
    tl.store(Pos + z, c, mask=m)
    tl.store(Platz + z, idx.to(tl.int32), mask=m)
    tl.store(Voll + z, (BLOCK - c % BLOCK <= RAND).to(tl.int32), mask=m)


class Speicher:
    """Koepfe und Mitschrift aller Schichten; lebt bis zum Ende des Servers, damit die Zeiger in den Graphen gelten."""

    def __init__(self, anfragen, schichten, faul=8, pruefe=False, geraet="cuda", roh=None, schatten=None):
        if not 1 <= faul <= 57:
            raise RuntimeError(f"GX_DELTA_FAUL={faul}: erlaubt sind 1 bis 57")
        self.anfragen, self.schichten, self.faul, self.pruefe, self.ring = anfragen, schichten, faul, pruefe, self.ringlaenge(faul)
        roh = torch.zeros(self.bytes_fuer(anfragen, schichten, faul), dtype=torch.uint8, device=geraet) if roh is None else roh
        self.log = roh.view(torch.float32).view(schichten, anfragen * self.ring * H * EINTRAG)
        i32 = lambda *f: torch.zeros(f, dtype=torch.int32, device=geraet)
        self.kopf = i32(schichten, anfragen * H * KACHELN * KOPF)
        self.kopf[:, ::KOPF] = -1
        self.pos, self.voll, self.platz = i32(64), i32(64), i32(64)
        self.zaehler = torch.zeros(8, dtype=torch.int64, device=geraet)
        self.schatten = None
        if pruefe:
            s = torch.zeros(self.schatten_bytes(anfragen, schichten), dtype=torch.uint8, device=geraet) if schatten is None else schatten
            self.schatten = s.view(torch.float32).view(schichten, -1)

    @staticmethod
    def ringlaenge(faul):                           # alte (hoechstens faul - 1 + 4) und neue Tokens (hoechstens 4) zugleich
        return triton.next_power_of_2(faul + 7)

    @staticmethod
    def bytes_fuer(anfragen, schichten, faul):
        return schichten * anfragen * Speicher.ringlaenge(faul) * H * EINTRAG * 4

    @staticmethod
    def schatten_bytes(anfragen, schichten):
        return schichten * anfragen * FENSTER * H * V * D * 4

    def zeilen(self, idx, berechnet, n, block):
        _zeilen_kernel[(1,)](idx, berechnet, self.pos, self.voll, self.platz, n, BLOCK=block, RAND=RAND, num_warps=2)

    def rechne(self, schicht, q, k, v, g, beta, state, plaetze, grenzen, angenommen, aus, a_log, dt_bias, untergrenze, zeilen=None):
        """Wie try_gdp_decode_triton mit verschmolzenen Toren; zeilen: Zeilennummern im Schritt, None = der Reihe nach."""
        n, fenster = plaetze.shape
        pos, voll, platz = (self.pos[:n], self.voll[:n], self.platz[:n]) if zeilen is None else (x[zeilen] for x in (self.pos, self.voll, self.platz))
        N = q.shape[0]
        gut = (q.shape == (N, H, D) and k.shape == (N, H, 3, D) and v.shape == (N, H, 3, V) and g.shape == (N, H) and beta.shape == (N, H, 3)
               and aus.shape == (N, H, V) and aus.is_contiguous() and k.dtype == torch.bfloat16 and state.dtype == torch.float32 and state.shape[1:] == (H, V, D)
               and state.stride()[1:] == (V * D, D, 1) and all(t.stride(-1) == 1 for t in (q, k, v)) and 1 <= fenster <= FENSTER and n <= 64
               and a_log.is_contiguous() and dt_bias.is_contiguous() and grenzen.is_contiguous() and angenommen.is_contiguous())
        if not gut:
            raise RuntimeError(f"GX_DELTA: unerwartete Formen q {tuple(q.shape)} {q.dtype}, k {tuple(k.shape)} {k.dtype}, Fenster {fenster}, Zustand {tuple(state.shape)}")
        _gdp_faul_kernel[(n, H, KACHELN)](
            q, k, v, g, beta, a_log, dt_bias, 0.0 if untergrenze is None else untergrenze, state, plaetze, grenzen, angenommen, aus, pos, voll, platz,
            self.kopf[schicht], self.log[schicht], self.zaehler, self.schatten[schicht] if self.pruefe else None, state.shape[0], N,
            Q_STRIDES=q.stride(), K_STRIDES=k.stride(), V_STRIDES=v.stride(), G_STRIDES=g.stride(), BETA_STRIDES=beta.stride(), SLOT_STRIDES=plaetze.stride(),
            STATE_STRIDE=state.stride(0), WINDOW=fenster, H=H, BK=D, VALUE_DIM=V, BV=BV, KACHELN=KACHELN, SCALE=D ** -0.5, HAS_LOWER_BOUND=untergrenze is not None,
            RING=self.ring, FAUL=self.faul, EINTRAG=EINTRAG, KOPF=KOPF, PRUEFE=self.pruefe, num_warps=4)

    def ausschreiben(self, schicht, state, platz, n):
        _ausschreiben_kernel[(n, H, KACHELN)](state, platz, self.kopf[schicht], self.log[schicht], self.zaehler, STATE_STRIDE=state.stride(0), H=H, BK=D, VALUE_DIM=V,
                                              BV=BV, KACHELN=KACHELN, RING=self.ring, EINTRAG=EINTRAG, KOPF=KOPF, num_warps=4)

    def stand(self):
        return dict(zip(ZAEHLER, self.zaehler.tolist()))


# ---------------------------------------------------------------- Einbau in den Server
def _an():
    return os.environ.get("GX_DELTA", "0") != "0"


def _faul():
    return int(os.environ.get("GX_DELTA_FAUL", "8"))


def bedarf():
    if not _an():
        return {}
    n, s = int(os.environ.get("MAXSEQS", "16")), int(os.environ.get("GX_DELTA_SCHICHTEN", "32"))
    b = {"delta_log": Speicher.bytes_fuer(n, s, _faul())}
    return {**b, "delta_schatten": Speicher.schatten_bytes(n, s)} if os.environ["GX_DELTA"] == "pruefe" else b


class Einbau:
    def __init__(self, laeufer):
        import gx_speicher as S
        from vllm import envs
        from vllm.models.mistral.mistral_large5.nvidia import gdp
        modus = os.environ["GX_DELTA"]
        if modus not in ("1", "pruefe"):
            raise RuntimeError(f"GX_DELTA={modus}: erlaubt sind 0, 1, pruefe")
        self.l, self.gdp, ms = laeufer, gdp, laeufer.model_state
        self.schichten = [m for m in laeufer.model.modules() if isinstance(m, gdp.MistralGDPAttention)]
        n, s = int(os.environ.get("MAXSEQS", "16")), int(os.environ.get("GX_DELTA_SCHICHTEN", "32"))
        fehlt = [t for t, ok in (
            (f"{s} Delta-Schichten, gefunden {len(self.schichten)}", len(self.schichten) == s), (f"hoechstens {n} Anfragen", laeufer.max_num_reqs <= n),
            ("VLLM_ML5_FAST_GDP_DECODE und VLLM_ML5_GDP_DECODE_FUSE_GATES", envs.VLLM_ML5_FAST_GDP_DECODE and envs.VLLM_ML5_GDP_DECODE_FUSE_GATES),
            ("kein Cake-Kern", all(not m.cake_windows for m in self.schichten)), ("Zwischenspeicher an", getattr(ms, "prefix_caching", False)),
            ("Fenster hoechstens 3", all(m.num_spec + 1 <= FENSTER for m in self.schichten)), ("eine GPU", all(m.tp_size == 1 for m in self.schichten)),
            ("kein ReplaySSM", not ms.cache_config.use_replayssm)) if not ok]
        if fehlt:
            raise RuntimeError("GX_DELTA: Voraussetzung fehlt: " + "; ".join(fehlt))
        # _decode wird ersetzt. Hat jemand den Schreibweg in gdp.py geaendert, muss das hier nachgezogen werden, statt es still zu verlieren
        quelle = hashlib.sha256(inspect.getsource(gdp.MistralGDPAttention._decode).encode()).hexdigest()[:16]
        if quelle != STEMPEL_DECODE:
            raise RuntimeError(f"GX_DELTA: _decode in gdp.py hat sich geaendert (Stempel {quelle}, erwartet {STEMPEL_DECODE}): Ersatz hier nachziehen")
        self.block = ms.cache_config.mamba_block_size
        self.s = Speicher(n, s, _faul(), modus == "pruefe", laeufer.device, S.nimm("delta_log"), S.nimm("delta_schatten") if modus == "pruefe" else None)
        self.rufe, self._gruppe = 0, (None, None)
        for i, m in enumerate(self.schichten):
            m._gx_delta_nr = i
        self._haken(ms)
        print(f"GX_DELTA: bereit, Modus {modus}, Grundbild bis {self.s.faul} Tokens alt, Ring {self.s.ring}, Mitschrift {self.s.log.numel() * 4 / 1e6:.0f} MB, "
              f"{s} Schichten, Block {self.block}", flush=True)

    def _haken(self, ms):
        alt_decode, vorher, ende, ich = self.gdp.MistralGDPAttention._decode, ms.preprocess_state, self.l.finish_requests, self

        def _decode(m, mixed_qkv, decay, beta_logits, state_indices, query_start_loc, num_accepted_tokens, output, kv_out=None, window_slots=None):
            nr = getattr(m, "_gx_delta_nr", None)
            if nr is None or num_accepted_tokens is None:      # fremde Schicht, oder eine Zeile ohne Fenster: Rest eines Prompts, liest und schreibt volle Bilder
                return alt_decode(m, mixed_qkv, decay, beta_logits, state_indices, query_start_loc, num_accepted_tokens, output, kv_out, window_slots)
            q, k, v = m._split_qkv(mixed_qkv)
            if kv_out is not None:
                k, v = kv_out[0].transpose(1, 2), kv_out[1].transpose(1, 2)
            ich.s.rechne(nr, q, k, v, decay, beta_logits, m.kv_cache[1], state_indices, query_start_loc, num_accepted_tokens, output, m.A_log, m.dt_bias,
                         m.decay_lower_bound, ich._zeilen(m._metadata(), state_indices.shape[0]))

        def preprocess_state(input_batch, block_tables, kv_cache_config, num_computed_tokens):
            r = vorher(input_batch, block_tables, kv_cache_config, num_computed_tokens)
            if input_batch.num_reqs:
                ich.s.zeilen(input_batch.idx_mapping, num_computed_tokens, input_batch.num_reqs, ich.block)
                ich.melde()
            return r

        def finish_requests(scheduler_output):
            ich.beende(set(scheduler_output.finished_req_ids) | set(scheduler_output.preempted_req_ids or ()))
            return ende(scheduler_output)

        self.gdp.MistralGDPAttention._decode, ms.preprocess_state, self.l.finish_requests = _decode, preprocess_state, finish_requests

    def _zeilen(self, meta, n):
        """None, wenn die Fenster in der Reihenfolge des Schritts liegen (reines Schreiben, immer im Graphen); sonst ihre Zeilennummern, einmal je Schritt."""
        if meta.num_prefills == 0 and meta.num_decodes == 0:
            return None
        maske = meta.spec_sequence_masks_cpu
        if self._gruppe[0] is not maske:
            nr = maske.nonzero()[:, 0]
            assert nr.numel() == n, (nr.numel(), n)
            self._gruppe = (maske, async_tensor_h2d(nr.tolist(), self.s.pos.device, torch.int64))
        return self._gruppe[1]

    @torch.inference_mode()
    def beende(self, namen):
        """Vor dem Freigeben der Bloecke: Spalte 0 jeder beendeten Anfrage auf den Stand bringen, den sie heute haette."""
        tab = self.l.req_states.req_id_to_index
        platz = [tab[r] for r in sorted(namen) if r in tab]
        if platz:
            t = async_tensor_h2d(platz, self.s.pos.device, torch.int32)
            for i, m in enumerate(self.schichten):
                self.s.ausschreiben(i, m.kv_cache[1], t, len(platz))

    def melde(self):
        self.rufe += 1
        if self.rufe in (1, 100, 1000) or self.rufe % (500 if self.s.pruefe else 5000) == 0:
            print(f"GX_DELTA: {self.rufe} Schritte, {self.s.stand()}", flush=True)


def einrichten(laeufer):
    return Einbau(laeufer) if _an() else None
