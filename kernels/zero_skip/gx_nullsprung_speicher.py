"""Zweite Expertentabelle nur einmal im Speicher: Die Humming-Ablage wird beim ersten Aufruf an Ort und Stelle in die Spaltenablage des
Nullsprung-Kernels umsortiert (zurueckgerechnet und mit dem Original verglichen). Danach rechnet nur noch Nullsprung aus dieser Tabelle:
bis GX_NULLSPRUNG_MAX Positionen mit Maske (nullsprung.py, ueberspringt Nullspalten), darueber dicht (gx_nullsprung_dicht.py).
Humming kann eine umsortierte Tabelle nicht mehr lesen; passt ein spaeterer Aufruf nicht, bricht er mit Fehler ab, statt falsch zu rechnen.
Die Skalen liegen in beiden Ablagen gleich und bleiben, wo sie sind. Zusaetzlicher Speicher: keiner.
Schalter: GX_NULLSPRUNG=1 · GX_NULLSPRUNG_MAX (Positionen, Standard 64) · GX_NULLSPRUNG_V (Voraus mit Maske, 8) · GX_NULLSPRUNG_DICHT "Art,MB,V,NW,QW[@bis Positionen];…" (d,32,4,4,4; Art s = gestuft, r = Ring mit R,AUSG,CPS dahinter; mehrere Fassungen nach Groesse) · GX_NULLSPRUNG_ERSATZ (dichte Fassung, falls gestuft nicht geht)."""
import ctypes, os
import torch
import cuda.bindings.driver as cbd
from humming.jit.runtime import KernelRuntime

KOPF = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "umsortieren.h")).read()
CODE = r"""
#define NATIV %(NATIV)d
""" + KOPF.replace("%", "%%") + r"""
#define K %(K)d
#define N %(N)d
#define NT (N/64)
#define KG (K/16)
#define WG (N*2)          // Woerter je 16er-Gruppe
typedef unsigned int u32;
// 32*NT Faeden bearbeiten eine 16er-Gruppe eines Experten: Faden = (T, r, t)
#define ORTE const int T = threadIdx.x >> 5, r = (threadIdx.x >> 2) & 7, t = threadIdx.x & 3; \
  const int wo[4] = {(2*t)*NT*8 + T*8 + r, (2*t+1)*NT*8 + T*8 + r, (2*t+8)*NT*8 + T*8 + r, (2*t+9)*NT*8 + T*8 + r}; const int ho = T*128 + (r*4+t)*4;

extern "C" __global__ void an_ort(u32* p, int e0) {     // Humming -> Spalten, an Ort und Stelle
  ORTE
  u32* q = p + (size_t)(e0 + blockIdx.y) * KG * WG + (size_t)blockIdx.x * WG;
  u32 o[4], w[4];
  #pragma unroll
  for (int i = 0; i < 4; i++) o[i] = q[ho + i];
  nach_spalten(o, w);
  __syncthreads();                                       // alle haben gelesen, erst dann schreiben
  #pragma unroll
  for (int i = 0; i < 4; i++) q[wo[i]] = w[i];
}
__device__ __forceinline__ void zurueck_gruppe(const u32* __restrict__ p, u32* __restrict__ z, size_t ab_p, size_t ab_z) {
  ORTE
  u32 o[4], w[4];
  #pragma unroll
  for (int i = 0; i < 4; i++) w[i] = p[ab_p + wo[i]];
  nach_humming(w, o);
  *(uint4*)(z + ab_z + ho) = make_uint4(o[0], o[1], o[2], o[3]);
}
// Spalten -> Humming fuer die Experten der gueltigen Bloecke; aufeinanderfolgende Bloecke desselben Experten nur einmal
extern "C" __global__ void zurueck(const u32* __restrict__ p, u32* __restrict__ z, const int* __restrict__ ex, const int* __restrict__ np, int mb) {
  const int b = blockIdx.y;
  if ((long long)b * mb >= np[0]) return;
  const int e = ex[b];
  if (e < 0 || (b > 0 && ex[b - 1] == e)) return;
  const size_t ab = (size_t)e * KG * WG + (size_t)blockIdx.x * WG;
  zurueck_gruppe(p, z, ab, ab);
}
extern "C" __global__ void zurueck_alle(const u32* __restrict__ p, u32* __restrict__ z, int e0) {   // nur Pruefung beim Start
  zurueck_gruppe(p, z, (size_t)(e0 + blockIdx.y) * KG * WG + (size_t)blockIdx.x * WG, (size_t)blockIdx.y * KG * WG + (size_t)blockIdx.x * WG);
}
"""


class _Um(KernelRuntime):
    disable_fast_math = True

    def __init__(self, K, N, nativ):
        if self.inited:
            return
        self.K, self.N, self.nativ = K, N, nativ
        self.__post_init__()

    def init_kernel(self):
        from humming.jit.compiler import NVRTCCompiler

        datei = NVRTCCompiler.compile(CODE % dict(K=self.K, N=self.N, NATIV=int(self.nativ)), sm_version=self.sm_version_str, kernel_expr=None, disable_fast_math=True)
        r, m = cbd.cuModuleLoad(datei.encode()); assert r == 0, repr(r)
        self.f = {}
        for n in ("an_ort", "zurueck", "zurueck_alle"):
            r, f = cbd.cuModuleGetFunction(m, n.encode()); assert r == 0, (n, repr(r)); self.f[n] = f


def _start(f, grid, block, args):
    werte = tuple(a.data_ptr() if isinstance(a, torch.Tensor) else a for a in args)
    typen = tuple(ctypes.c_void_p if isinstance(a, torch.Tensor) else ctypes.c_int for a in args)
    r = cbd.cuLaunchKernel(f, *grid, *block, 0, torch.cuda.current_stream().cuda_stream, (werte, typen), 0)
    assert (r[0] if isinstance(r, tuple) else r) == 0, repr(r)


def umsortieren(gewicht, K, N, nativ, je=32):
    """Humming -> Spalten an Ort und Stelle, in Stuecken von `je` Experten; jedes Stueck wird zurueckgerechnet und mit dem Original verglichen."""
    k = _Um(K, N, nativ); E = gewicht.shape[0]; w = gewicht.view(E, -1); probe = torch.empty_like(w[:je])
    for e in range(0, E, je):
        n = min(je, E - e); alt = w[e:e + n].clone()
        _start(k.f["an_ort"], (K // 16, n, 1), (N // 2, 1, 1), (w, e))
        _start(k.f["zurueck_alle"], (K // 16, n, 1), (N // 2, 1, 1), (w, probe, e))
        if not torch.equal(alt, probe[:n]):
            raise RuntimeError(f"Umsortieren der zweiten Expertentabelle nicht umkehrbar (Experten {e} bis {e + n - 1})")


def zurueck(gewicht, ziel, ex, np, mb, K, N, nativ):
    _start(_Um(K, N, nativ).f["zurueck"], (K // 16, ex.numel(), 1), (N // 2, 1, 1), (gewicht, ziel, ex, np, mb))
    return ziel


_Z = {"tabellen": {}, "gemeldet": set(), "wahl": None}
K_, N_ = 4096, 768
# Merkmale der Humming-Ablage, fuer die das Umsortieren geprueft ist (Kurztests vom 22.12.2026). Weicht eines ab, bleibt Humming.
ERWARTET = {"use_fused_e8m0_scale": False, "use_raw_weight": False, "use_flat_weight": False, "use_ldmatrix_dequant": False, "use_packed_k_layout": False,
            "has_zero_point": False, "weight_scale_group_size": 32, "pad_shape_n": 0, "pad_shape_k": 0}


def _melde(*a):
    if a not in _Z["gemeldet"] and len(_Z["gemeldet"]) < 200:
        _Z["gemeldet"].add(a); print("GX_GDP_DIRECT: Nullsprung", *a, flush=True)


def _fassung(text):
    """ "Art,MB,V,NW,QW" (Art d = dicht, s = gestuft) oder "r,MB,V,NW,QW,R,AUSG,CPS" (Ring), wahlweise mit "@Obergrenze" in Positionen."""
    text, _, bis = text.partition("@"); t = text.split(","); art = t[0] if t[0] in ("d", "s", "r") else "d"; z = tuple(int(v) for v in t[1 if t[0] == art else 0:])
    assert len(z) == (7 if art == "r" else 4), "erwartet wird Art,MB,V,NW,QW (bei r dazu R,AUSG,CPS)"
    return (int(bis) if bis else 1 << 62, art, *z)


def _wahl():
    """(Grenze fuer die Maske, Voraus, Stufen fuer lange Aufrufe nach Obergrenze, dichte Ersatzfassung)."""
    if _Z["wahl"] is None:
        stufen = sorted(_fassung(t) for t in os.environ.get("GX_NULLSPRUNG_DICHT", "d,32,4,4,4").split(";") if t.strip())
        ersatz = _fassung(os.environ.get("GX_NULLSPRUNG_ERSATZ", "d,32,4,4,4"))[1:]
        assert stufen and stufen[-1][0] == 1 << 62, "GX_NULLSPRUNG_DICHT: die letzte Fassung darf keine Obergrenze haben"
        assert ersatz[0] == "d", "GX_NULLSPRUNG_ERSATZ muss eine dichte Fassung sein"
        _Z["wahl"] = (int(os.environ.get("GX_NULLSPRUNG_MAX", "64")), int(os.environ.get("GX_NULLSPRUNG_V", "8")), stufen, ersatz)
    return _Z["wahl"]


def _vorbereiten():
    """Alle gewaehlten Kernel einmal uebersetzen und laden, damit weder die Graphaufnahme noch der erste lange Text darauf wartet."""
    import nullsprung as ns
    import gx_nullsprung_dicht as nd

    _, voraus, stufen, ersatz = _wahl()
    for mb in (8, 16):
        ns._Kern(K_, N_, mb, voraus)
    for art, mb, v, nw, qw, *rest in {st[1:] for st in stufen} | {ersatz}:
        if art == "r":
            nd._Ring(K_, N_, mb, v, nw, qw, rest[0], bool(rest[1]))
        elif art == "s":
            nd._Gestuft(K_, N_, mb, v, nw, qw)
        else:
            nd._Dicht(K_, N_, mb, v, nw, qw, False)


def _hindernis_tabelle(cfg, gewicht, skala):
    """Einmal je Tabelle: Grund, warum sie bei Humming bleibt, oder None."""
    if gewicht.dtype != torch.int32 or gewicht.ndim != 3 or tuple(gewicht.shape[1:]) != (K_ // 16, N_ * 2) or not gewicht.is_contiguous():
        return f"Tabelle {gewicht.dtype} {tuple(gewicht.shape)}"
    if skala is None or skala.element_size() != 1 or skala.numel() != gewicht.shape[0] * (K_ // 32) * N_ or not skala.is_contiguous():
        return "Skalen haben eine andere Form"
    if int(skala.view(torch.uint8).max()) > 128:
        return "Skala ueber 128 (wert() setzt Skala + 126 als Exponent ein)"
    for name, soll in ERWARTET.items():
        ist = getattr(cfg, name, None)
        if (ist or 0) != soll:
            return f"Humming-Ablage: {name} = {ist}, geprueft ist {soll}"
    return None


def _hindernis_aufruf(inputs, outputs, expert_map, meta, scatter_idx, kw):
    """Je Aufruf, billig: Grund, warum Nullsprung diesen Aufruf nicht rechnen kann, oder None."""
    if inputs.dtype != torch.bfloat16 or outputs.dtype != torch.bfloat16 or inputs.shape[-1] != K_ or outputs.shape[-1] != N_:
        return f"Eingabe {inputs.dtype} {tuple(inputs.shape)}, Ausgabe {outputs.dtype} {tuple(outputs.shape)}"
    if expert_map is not None or scatter_idx is not None or getattr(meta, "rank_expert_offset", None) is not None:
        return "Experten sind auf mehrere Geraete verteilt"
    if kw.get("sorted_ids") is None or kw.get("expert_ids") is None or kw.get("num_tokens_padded") is None:
        return "Blockangaben fehlen"
    return None


def zweite_tabelle(experten, cfg, gewicht, skala, inputs, outputs, topk_ids, expert_map, meta, scatter_idx, kw) -> bool:
    """True = gerechnet. False = diese Tabelle ist unveraendert, Humming rechnet."""
    schl = gewicht.data_ptr(); eintrag = _Z["tabellen"].get(schl)
    if eintrag is None:
        grund = _hindernis_aufruf(inputs, outputs, expert_map, meta, scatter_idx, kw) or _hindernis_tabelle(cfg, gewicht, skala)
        if grund is None and torch.cuda.is_current_stream_capturing():
            # Ein hier aufgenommener Graph spielt Humming auf dieser Tabelle immer wieder ab; sie darf deshalb nie mehr umsortiert werden.
            grund = "erster Aufruf erst waehrend der Graphaufnahme"
        if grund is None:
            umsortieren(gewicht, K_, N_, bool(cfg.use_native_dequant))
            if not any(g is None for _, g in _Z["tabellen"].values()):
                _vorbereiten()
        # Die Tabelle bleibt hier gehalten, damit ihre Adresse nicht fuer eine andere, nicht umsortierte Tabelle wiederverwendet wird.
        eintrag = _Z["tabellen"][schl] = (gewicht, grund)
        n = sum(1 for _, g in _Z["tabellen"].values() if g is None)
        print(f"GX_GDP_DIRECT: Nullsprung, Tabelle {'ersetzt und geprueft' if grund is None else 'bleibt bei Humming (' + grund + ')'}, ersetzt sind {n}", flush=True)
    if eintrag[1] is not None:
        return False
    grund = _hindernis_aufruf(inputs, outputs, expert_map, meta, scatter_idx, kw)
    if grund is not None:
        raise RuntimeError(f"Nullsprung: Tabelle ist umsortiert, der Aufruf passt aber nicht mehr ({grund})")
    import nullsprung as ns
    import gx_nullsprung_dicht as nd

    E, P = gewicht.shape[0], topk_ids.shape[0]; grenze, voraus, stufen, ersatz = _wahl()
    haupt = next(st[1:] for st in stufen if P <= st[0])
    x = inputs if inputs.is_contiguous() else inputs.contiguous()
    W = gewicht.view(E, K_, N_ // 64, 8); S = skala.view(torch.uint8).view(E, K_ // 32, N_ // 64, 8, 8)
    # gestuft und Ring arbeiten in 16-Byte-Stuecken und brauchen ausgerichtete Zeiger; sonst rechnet die dichte Ersatzfassung
    geht = haupt[0] == "d" or (nd.ring_moeglich(x, W, S, outputs) if haupt[0] == "r" else nd.gestuft_moeglich(x, W, S))
    art, mbd, vd, nwd, qwd, *rest = haupt if geht else ersatz
    ids, ex, np = kw["sorted_ids"], kw["expert_ids"], kw["num_tokens_padded"]; mb = ids.numel() // ex.numel()
    ziel_mb = (mb if mb in (8, 16) else 16) if P <= grenze else mbd
    if mb != ziel_mb:
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

        mb = ziel_mb
        ids, ex, np = moe_align_block_size(topk_ids=topk_ids, block_size=mb, num_experts=experten.global_num_experts, expert_map=None, ignore_invalid_experts=True)
    stufe = 1 << max(P - 1, 0).bit_length()
    if P <= grenze:
        ns.nullsprung(x, W, S, ids, ex, np, outputs, V=voraus, MB=mb)
        _melde("mit Maske, Block", mb, "Positionen bis", stufe)
    elif art == "s":
        nd.gestuft(x, W, S, ids, ex, np, outputs, MB=mb, V=vd, NW=nwd, QW=qwd)
        _melde("gestuft, Block", mb, "Positionen bis", stufe)
    elif art == "r":
        ringe, ausg, cps = rest
        nd.ring(x, W, S, ids, ex, np, outputs, MB=mb, V=vd, NW=nwd, QW=qwd, R=ringe, AUSG=ausg, smem=nd.smem_fuer(cps, nd.bedarf_r(mb, vd, nwd, ringe, ausg)))
        _melde("Ring, Block", mb, "Positionen bis", stufe)
    else:
        nd.dicht(x, W, S, ids, ex, np, outputs, MB=mb, V=vd, NW=nwd, QW=qwd)
        _melde("dicht, Block", mb, "Positionen bis", stufe)
    return True
