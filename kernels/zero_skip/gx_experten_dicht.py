"""Zwei verlustfreie Expertenkerne fuers Schreiben, beide mit Skalen in 2 Bit. Ohne ihre Schalter wird dieses Modul nie geladen.
E1 (GX_E1="ab,bis[,V,NW]")  erste Tabelle samt Aktivierung in einem Kern: Codes aus der unveraenderten Humming-Ablage, Skalen aus einer zusaetzlichen Tabelle
                            (8 statt 24 Byte je Zeile). Bitgleich mit Humming invariant und der Aktivierung des Modells (Kernprobe).
E2 (GX_E2="bis")            zweite Tabelle wie B3 geteilt (gx_nullsprung_b3.CODE_B3S, 8 Teile, Voraus 8), Skalen in 2 Bit mit Ausweichcode 3 = alte Tabelle. Bitgleich mit
                            B3 geteilt (Kernprobe). Ueber der heutigen Grenze von B3 (24 Zeilen) ersetzt E2 den Nullen-Kernel: dort gleich bis auf Rundung.
GX_DICHT_PRUEFEN=<Ordner>   nur Rauchtest: Jeder Aufruf rechnet zusaetzlich die Bezugswege, Zaehler auf der GPU zaehlen ungleiche Bits, auch in aufgenommenen Graphen.
Zusaetzlicher Speicher (gerechnet, 29 Tabellen zu 512 Experten): E1 32.768 Byte je Experte = 487 MB, E2 25.344 Byte je Experte = 376 MB, Teilsummen 7,9 MB.
Alle Puffer entstehen beim ersten Aufruf je Schicht, ausserhalb jeder Graphaufnahme. Passt etwas nicht, rechnet der heutige Weg, und der Grund steht im Protokoll."""
import ctypes, json, os, threading, time

import torch

import nullsprung as ns
import gx_nullsprung_b3 as nb3

# Groessen des Modells, nur hier: Eingang, Neuronen, Rang der Auswahl kommt je Aufruf aus topk_ids.
H_, I_ = 768, 4096            # erste Tabelle H_ -> I_, zweite I_ -> H_
MB, TEILE, VW = 8, 8, 8       # Zeilen je Block in E1; Teile und Voraus in E2 (wie GX_NULLSPRUNG_B3=24,8,8, sonst nicht bitgleich)
REGISTER_JE_SM = 65536

E1 = r"""
#include <cuda_bf16.h>
#define H1 @H1@
#define I @I@
#define NS (H1/16)          // Scheiben zu 16 Spalten
#define NB (I/64)           // Kacheln zu 64 Neuronen
#define MB @MB@
#define XL (H1 + 8)         // Zeilenabstand im gemeinsamen Speicher, 16 Byte Versatz gegen Bankkonflikte
#define V1 @V1@
#define NW @NW@
typedef unsigned int u32; typedef unsigned short u16; typedef unsigned char u8; typedef unsigned long long u64;
__device__ __forceinline__ void mma(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 bfbits(float f) { u32 o; asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(*(u16*)&o) : "f"(f)); return o & 0xFFFFu; }
__device__ __forceinline__ u32 mal2(u32 a, u32 b) { u32 r; asm volatile("mul.rn.bf16x2 %0,%1,%2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ u32 unten(u32 y) { return ((y & 0x000F000Fu) * 0x1040u) & 0x81C081C0u; }
__device__ __forceinline__ u32 oben(u32 y) { return ((y & 0x00F000F0u) * 0x0104u) & 0x81C081C0u; }
__device__ __forceinline__ u32 faktor2(u32 sb) { return ((sb + 126u) << 7) * 0x00010001u; }
// Gitter (NB / NW, Bloecke), je Warp eine Kachel. kt: u64 [Experte][Kachel][g][rr] fuer Zeile n = 64 b + 8 rr + g: Bit 2 kg = Skala der Gruppe kg minus kleinste, Bit 48 bis 55 = kleinste
extern "C" __global__ void __launch_bounds__(32 * NW) erste(const u16* __restrict__ x, int ldx, int topk, const u32* __restrict__ w1, const u32* __restrict__ kt,
                                                            const int* __restrict__ ids, const int* __restrict__ ex, const int* __restrict__ np, u16* __restrict__ h, int zeilen, float c, float ic) {
  const int b = blockIdx.y;
  if (b * MB >= np[0]) return;
  const int e = ex[b];
  if (e < 0) return;
  extern __shared__ __align__(16) unsigned char roh[];
  u16* xs = (u16*)roh; int* zs = (int*)(xs + MB * XL);
  const int th = threadIdx.x, L = th & 31, g = L >> 2, q = L & 3, pb = blockIdx.x * NW + (th >> 5);
  if (th < MB) { const int id = ids[b * MB + th]; zs[th] = (id >= 0 && id < zeilen) ? id : -1; }
  __syncthreads();
  for (int i = th; i < MB * (H1 / 8); i += 32 * NW) {
    const int z = i / (H1 / 8), t = i % (H1 / 8), id = zs[z];
    uint4 v = make_uint4(0, 0, 0, 0);
    if (id >= 0) v = *(const uint4*)(x + (size_t)(id / topk) * ldx + t * 8);
    *(uint4*)(xs + z * XL + t * 8) = v;
  }
  u64 kopf[8];
  {
    const uint4* D = (const uint4*)kt + ((size_t)e * NB + pb) * 32 + g * 4;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint4 v = D[i];
      kopf[2 * i] = (u64)v.x | ((u64)v.y << 32); kopf[2 * i + 1] = (u64)v.z | ((u64)v.w << 32);
    }
  }
  float acc[4][4];
  #pragma unroll
  for (int j = 0; j < 4; j++)
    #pragma unroll
    for (int i = 0; i < 4; i++) acc[j][i] = 0.f;
  uint4 ww[2][V1];
  auto lade = [&](int p, int s0) {
    #pragma unroll
    for (int j = 0; j < V1; j++) ww[p][j] = *(const uint4*)(w1 + (size_t)e * (NS * NB * 128) + ((size_t)((s0 + j) * NB + pb) * 32 + L) * 4);
  };
  lade(0, 0);
  __syncthreads();
  #pragma unroll 1
  for (int s0 = 0; s0 < NS; s0 += 2 * V1) {
    #pragma unroll
    for (int p = 0; p < 2; p++) {
      const int nx = s0 + (p + 1) * V1;
      if (nx < NS) lade(1 - p, nx);
      #pragma unroll
      for (int j = 0; j < V1; j++) {
        const int s = s0 + p * V1 + j, kg = s >> 1;
        const u32 b0 = *(const u32*)(xs + g * XL + 16 * s + 2 * q), b1 = *(const u32*)(xs + g * XL + 16 * s + 2 * q + 8);
        const u32 wj[4] = {ww[p][j].x, ww[p][j].y, ww[p][j].z, ww[p][j].w};
        #pragma unroll
        for (int jj = 0; jj < 4; jj++) {
          const u32 v = wj[jj];
          const u32 k0 = ((u32)(kopf[2 * jj] >> (2 * kg)) & 3u) + ((u32)(kopf[2 * jj] >> 48) & 0xFFu), k1 = ((u32)(kopf[2 * jj + 1] >> (2 * kg)) & 3u) + ((u32)(kopf[2 * jj + 1] >> 48) & 0xFFu);
          const u32 F0 = faktor2(k0), F1 = faktor2(k1);
          mma(acc[jj], mal2(unten(v), F0), mal2(unten(v >> 8), F1), mal2(oben(v), F0), mal2(oben(v >> 8), F1), b0, b1);
        }
      }
    }
  }
  #pragma unroll
  for (int jj = 0; jj < 4; jj++)
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      const int id = zs[2 * q + (i & 1)];
      if (id < 0) continue;
      const float v = __uint_as_float(bfbits(acc[jj][i]) << 16), kl = __uint_as_float(bfbits(c * tanhf(v * ic)) << 16), r = kl <= 0.f ? 0.f : kl;
      h[(size_t)id * I + pb * 64 + 16 * jj + 8 * (i >> 1) + g] = (u16)bfbits(r * r);
    }
}
"""

SKAL2 = r"""
// Skalen der zweiten Tabelle: 2 Bit je Ausgang als Abstand zur Basis, 3 = Ausnahme (der echte Wert steht in der alten Tabelle)
__device__ __forceinline__ void skal2(unsigned p, uint2 ba, unsigned (&sc)[2]) {
  unsigned a = p & 0xFFu, b = (p >> 8) & 0xFFu;
  a = (a | (a << 12)) & 0x000F000Fu; a = (a | (a << 6)) & 0x03030303u;
  b = (b | (b << 12)) & 0x000F000Fu; b = (b | (b << 6)) & 0x03030303u;
  sc[0] = ba.x + a; sc[1] = ba.y + b;
}
__device__ __forceinline__ bool ausn(unsigned p) { return (p & (p >> 1) & 0x5555u) != 0u; }
"""


def ersetze(t, paare):
    """Jede Stelle muss genau einmal vorkommen; hat sich die Vorlage geaendert, bricht der Bau hier ab, statt falsch zu rechnen."""
    for alt, neu in paare:
        assert t.count(alt) == 1, f"Vorlage geaendert ({t.count(alt)}-mal): {alt[:70]}"
        t = t.replace(alt, neu)
    return t


def text_e1(V1, NW):
    t = E1
    for k, v in (("@H1@", H_), ("@I@", I_), ("@MB@", MB), ("@V1@", V1), ("@NW@", NW)):
        t = t.replace(k, str(v))
    return t


def text_e2():
    """Abgeleitet aus dem Quelltext von B3 geteilt, damit nur der Weg der Skalen anders ist."""
    t = ersetze(nb3.CODE_B3S, [
        ('extern "C" __global__ void spalten_teile(', 'extern "C" __global__ void __launch_bounds__(128) spalten_teile('), ('extern "C" __global__ void summe_teile(', 'extern "C" __global__ void __launch_bounds__(256) summe_teile('),
        ("float* __restrict__ teil, int zeilen) {\n  const int z = blockIdx.y", "float* __restrict__ teil, int zeilen, const u16* __restrict__ s2p, const uint2* __restrict__ s2b) {\n  const int z = blockIdx.y"),
        ("  float acc[8];\n", "  const u16* Sp = s2p + (size_t)e * KS * NT * 8 + th; const uint2 ba = s2b[(size_t)e * NT * 8 + th];\n  float acc[8];\n"),
        ("uint2 ss[2][VW];", "u32 ss[2][VW];"), ("ss[s][i] = Sz[(size_t)(k >> 5) * NT * 8];", "ss[s][i] = Sp[(size_t)(k >> 5) * NT * 8];"),
        ("const u32 sc[2] = {ss[s][i].x, ss[s][i].y};",
         "u32 sc[2]; skal2(ss[s][i], ba, sc); if (ausn(ss[s][i])) { const uint2 v_ = Sz[(size_t)((ee[s][i] & 0xFFFFu) >> 5) * NT * 8]; sc[0] = v_.x; sc[1] = v_.y; }")])
    t = t % dict(K=I_, N=H_, VW=VW, TEILE=TEILE); kopf = "typedef unsigned int u32; typedef unsigned short u16; typedef unsigned char u8;\n"
    return ersetze(t, [(kopf, kopf + SKAL2)])


# ---------------------------------------------------------------- Kerne laden und starten
def _laden(k, text, funktionen):
    """funktionen: Name -> (Faeden, dynamischer gemeinsamer Speicher). Bricht ab, wenn ein Kern auslagert, Stapel braucht oder nicht anliefe."""
    from humming.jit.compiler import NVRTCCompiler

    A = ns.cbd.CUfunction_attribute; ja = lambda r: (r[0] if isinstance(r, tuple) else r) == 0
    r, m = ns.cbd.cuModuleLoad(NVRTCCompiler.compile(text, sm_version=k.sm_version_str, kernel_expr=None, disable_fast_math=True).encode()); assert r == 0, repr(r)
    k.f, k.werte = {}, {}
    for n, (faeden, smem) in funktionen.items():
        r, f = ns.cbd.cuModuleGetFunction(m, n.encode()); assert r == 0, (n, repr(r))
        reg, lokal, grenze = (ns.cbd.cuFuncGetAttribute(a, f)[1] for a in (A.CU_FUNC_ATTRIBUTE_NUM_REGS, A.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, A.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK))
        k.werte[n] = dict(register=reg, lokal=lokal, faeden=faeden, hoechstens=grenze)
        if lokal or faeden > grenze or reg * faeden > REGISTER_JE_SM:
            raise RuntimeError(f"{n}: {reg} Register mal {faeden} Faeden, {lokal} Byte lokaler Speicher, hoechstens {grenze} Faeden")
        if smem:
            assert ja(ns.cbd.cuFuncSetAttribute(f, A.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem))   # wie Humming; damit darf der Kern neben dem anderen Strom laufen
        k.f[n] = f


class _KernDichtEins(ns.KernelRuntime):
    disable_fast_math = True

    def __init__(self, V1, NW):
        if self.inited:
            return
        self.p = (V1, NW); self.smem = MB * (H_ + 8) * 2 + 4 * MB
        self.__post_init__()

    def init_kernel(self):
        _laden(self, text_e1(*self.p), {"erste": (32 * self.p[1], self.smem)})


class _KernDichtZwei(ns.KernelRuntime):
    disable_fast_math = True

    def __init__(self, K, N):
        if self.inited:
            return
        self.p = (K, N)
        self.__post_init__()

    def init_kernel(self):
        _laden(self, text_e2(), {"spalten_teile": (128, 0), "summe_teile": (256, 0)})


def _start(f, gitter, faeden, smem, args):
    werte = tuple(a.data_ptr() if isinstance(a, torch.Tensor) else a for a in args)
    typen = tuple(ctypes.c_void_p if isinstance(a, torch.Tensor) else ctypes.c_float if isinstance(a, float) else ctypes.c_int for a in args)
    r = ns.cbd.cuLaunchKernel(f, *gitter, faeden, 1, 1, smem, torch.cuda.current_stream().cuda_stream, (werte, typen), 0)
    assert (r[0] if isinstance(r, tuple) else r) == 0, repr(r)


def rechne_eins(x, topk, w1, K1, ids, ex, np, h, klammer, V1=4, NW=4):
    """h[Zeile] = Aktivierung(erste Tabelle(x[Zeile // topk])), Zeile = Token * topk + Rang; Zeilen ohne gueltigen Experten bleiben unberuehrt. Bloecke zu 8."""
    k = _KernDichtEins(V1, NW)
    _start(k.f["erste"], (I_ // 64 // NW, ex.numel(), 1), 32 * NW, k.smem, (x, x.shape[1], topk, w1, K1, ids, ex, np, h, h.shape[0], float(klammer), 1.0 / float(klammer)))


def rechne_zwei(x, W, S, P, B, ez, aus, teil):
    """Wie nb3.spalten_teile(VW=8, TEILE=8), Skalen aus P und B."""
    k = _KernDichtZwei(I_, H_); z = x.shape[0]
    _start(k.f["spalten_teile"], (TEILE, z, 1), 128, 0, (x, W, S, ez, teil, z, P, B)); _start(k.f["summe_teile"], (z, 1, 1), 256, 0, (teil, ez, aus, z))


# ---------------------------------------------------------------- Skalen packen, jedes Stueck wird zurueckgerechnet und verglichen
def packe_eins(S1, je=64):
    """S1 u8 [E, 24, 64 Kacheln, 8 g, 8 rr] (Humming-Ablage) -> int64 [E, 64, 8, 8]. None, wenn eine Zeile mehr als 3 Stufen spannt."""
    E = S1.shape[0]; aus = torch.empty(E, I_ // 64, 8, 8, dtype=torch.int64, device=S1.device); schub = 2 * torch.arange(S1.shape[1], device=S1.device).view(1, -1, 1, 1, 1)
    for e in range(0, E, je):
        s = S1[e:e + je].to(torch.int64); b = s.amin(1); d = s - b[:, None]
        if int(d.max()) > 3:
            return None
        k = (d << schub).sum(1) | (b << 48); aus[e:e + je] = k
        if not torch.equal(((k[:, None] >> schub) & 3) + ((k >> 48) & 255)[:, None], s):
            raise RuntimeError(f"Skalen der ersten Tabelle nicht verlustfrei gepackt (Experten ab {e})")
    return aus


def packe_zwei(S, je=64):
    """S u8 [E, 128 Gruppen, 96 Faeden, 8 Ausgaenge] -> (int16 [E, 128, 96], u8 [E, 96, 8], Anteil der Ausnahmen). Basis je Ausgang: die, mit der die meisten Gruppen auskommen."""
    E, G, F, _ = S.shape; P = torch.empty(E, G, F, dtype=torch.int16, device=S.device); B = torch.empty(E, F, 8, dtype=torch.uint8, device=S.device); zahl_aus = 0; schub = 2 * torch.arange(8, device=S.device)
    for e in range(0, E, je):
        s = S[e:e + je].to(torch.int16); lo = s.amin(1); best = lo.clone(); zahl = torch.full_like(lo, -1)
        for c in range(int((s.amax(1) - lo).max()) + 1):
            b = lo + c; n = ((s >= b[:, None]) & (s <= b[:, None] + 2)).sum(1).to(torch.int16); m = n > zahl; best = torch.where(m, b, best); zahl = torch.where(m, n, zahl)
        d = s - best[:, None]; aus = (d < 0) | (d > 2); d = torch.where(aus, torch.full_like(d, 3), d); v = (d.to(torch.int32) << schub).sum(-1)
        P[e:e + je] = torch.where(v >= 32768, v - 65536, v).to(torch.int16); B[e:e + je] = best.to(torch.uint8); zahl_aus += int(aus.sum())
        c = ((P[e:e + je].to(torch.int32) & 0xFFFF)[..., None] >> schub) & 3; auf = torch.where(c == 3, s.to(torch.int32), B[e:e + je].to(torch.int32)[:, None] + c)
        if not (torch.equal(auf, s.to(torch.int32)) and torch.equal(c == 3, aus)):
            raise RuntimeError(f"Skalen der zweiten Tabelle nicht verlustfrei gepackt (Experten ab {e})")
    return P, B, zahl_aus / S.numel()


# ---------------------------------------------------------------- Einbau
_Z = {"eins": {}, "zwei": {}, "teil": None, "wahl": None, "gemeldet": set(), "zaehler": {}, "zeit": 0.0, "gewaermt": False}


def _melde(*a):
    if a not in _Z["gemeldet"] and len(_Z["gemeldet"]) < 200:
        _Z["gemeldet"].add(a); print("GX_DICHT:", *a, flush=True)


def wahl():
    """(E1 als (ab, bis, V, NW) oder None, E2 bis oder 0, Ordner fuer den Rauchtest oder "")"""
    if _Z["wahl"] is None:
        t = os.environ.get("GX_E1", "").strip(); e1 = None
        if t:
            z = tuple(int(v) for v in t.split(",")); e1 = z + (4, 4)[len(z) - 2:] if len(z) < 4 else z
            assert len(e1) == 4 and 1 <= e1[0] <= e1[1] <= 48 and e1[2] in (2, 4, 8) and e1[3] in (1, 2, 4, 8, 16), 'GX_E1: erwartet wird "ab,bis[,V,NW]", bis hoechstens 48'
        e2 = int(os.environ.get("GX_E2", "").strip() or 0); assert 0 <= e2 <= 48, "GX_E2: hoechstens 48 Zeilen"
        _Z["wahl"] = (e1, e2, os.environ.get("GX_DICHT_PRUEFEN", "").strip())
    return _Z["wahl"]


def _stufe(M):
    return 1 << max(M - 1, 0).bit_length()


def tabelle_zwei(gewicht, skala, topk):
    """Einmal je zweiter Tabelle, direkt nach dem Umsortieren, ausserhalb jeder Graphaufnahme (gx_nullsprung_speicher.zweite_tabelle)."""
    bis = wahl()[1]
    if not bis:
        return
    t = time.time()
    try:
        _KernDichtZwei(I_, H_); P, B, an = packe_zwei(skala.view(torch.uint8).view(gewicht.shape[0], I_ // 32, H_ // 8, 8))
        if _Z["teil"] is None:   # einmal fuer alle Schichten, sie rechnen nacheinander auf demselben Strom (wie bei B3 geteilt)
            _Z["teil"] = torch.empty(TEILE * bis * topk * H_, dtype=torch.float32, device=gewicht.device)
    except Exception as ex:
        print(f"GX_DICHT: E2 bleibt fuer diese Tabelle aus ({type(ex).__name__}: {str(ex)[:200]})", flush=True); return
    _zaehler_anlegen(gewicht.device); torch.cuda.synchronize(); _Z["zwei"][gewicht.data_ptr()] = (P, B); _Z["zeit"] += time.time() - t
    print(f"GX_DICHT: E2 Tabelle gepackt und geprueft, Ausnahmen {100 * an:.4f} %, bisher {len(_Z['zwei'])} Tabellen, {sum(a.nbytes + b.nbytes for a, b in _Z['zwei'].values()) / 1e6:.0f} MB, Packzeit zusammen {_Z['zeit']:.1f} s", flush=True)


def zweite(gewicht, skala, x, aus, topk_ids):
    """True = gerechnet. False = nichts angefasst, der heutige Weg rechnet."""
    bis = wahl()[1]; M = topk_ids.shape[0]; t = _Z["zwei"].get(gewicht.data_ptr())
    if t is None or M > bis:
        return False
    ez = topk_ids.reshape(-1).to(torch.int32); teil = _Z["teil"]
    if ez.numel() != x.shape[0] or not nb3.b3_moeglich(x, ez) or not aus.is_contiguous() or teil.numel() < TEILE * x.shape[0] * H_:
        _melde("E2 passt nicht zum Aufruf, heutiger Weg"); return False
    E = gewicht.shape[0]; W = gewicht.view(E, I_, H_ // 64, 8); S = skala.view(torch.uint8).view(E, I_ // 32, H_ // 64, 8, 8)
    rechne_zwei(x, W, S, *t, ez, aus, teil); _melde("E2 rechnet (Skalen in 2 Bit, bitgleich mit B3 geteilt), Positionen bis", _stufe(M))
    if wahl()[2]:
        b = torch.empty_like(aus); nb3.spalten_teile(x, W, S, ez, b, torch.empty(TEILE * x.shape[0] * H_, dtype=torch.float32, device=x.device), VW=VW, TEILE=TEILE); _zaehle("E2 gegen B3 geteilt", M, aus, b, ez)
    return True


def erste_tabelle(experten, w1, x, h, topk_ids, activation, expert_map, meta, scatter_idx, a1q_scale, kw):
    """h[Zeile] = Aktivierung(erste Tabelle(x[Token])). True = gerechnet. False = nichts angefasst, die Schicht rechnet wie bisher."""
    e1, _, pruefen = wahl()
    if e1 is None:
        return False
    ab, bis, V1, NW = e1; schl = w1.data_ptr(); t = _Z["eins"].get(schl)
    if t is None:
        import gx_nullsprung_speicher as gs

        # Die Pruefung liest Werte von der GPU, darf also nicht in eine Graphaufnahme fallen. Das Urteil gilt dann fuer immer.
        K1, zeit = None, time.time(); grund = "erster Aufruf erst waehrend der Graphaufnahme" if torch.cuda.is_current_stream_capturing() else gs._hindernis_erste(experten, w1, activation)
        if grund is None:
            try:
                _KernDichtEins(V1, NW); K1 = packe_eins(experten.quant_config.w1_scale.view(torch.uint8).view(w1.shape[0], H_ // 32, I_ // 64, 8, 8)); torch.cuda.synchronize()
                grund = "Skalen einer Zeile spannen mehr als 3 Stufen" if K1 is None else None
            except Exception as ex:
                K1, grund = None, f"{type(ex).__name__}: {str(ex)[:200]}"
        t = _Z["eins"][schl] = (w1, K1); _Z["zeit"] += time.time() - zeit   # die Tabelle bleibt gehalten, damit ihre Adresse nicht neu vergeben wird
        n = [k for _, k in _Z["eins"].values() if k is not None]
        print(f"GX_DICHT: E1 Tabelle gepackt und geprueft, bisher {len(n)} Tabellen, {sum(k.nbytes for k in n) / 1e6:.0f} MB, Packzeit zusammen {_Z['zeit']:.1f} s" if grund is None else f"GX_DICHT: E1 bleibt fuer diese Tabelle aus ({grund})", flush=True)
        if grund is None:
            _zaehler_anlegen(w1.device)
        if grund is None and pruefen and not _Z["gewaermt"]:   # Hummings Bezugskerne einmal ausserhalb der Aufnahme laden
            _Z["gewaermt"] = True
            for M in (1, 2, 4, 6, 8, 12, 16, 24, 32):
                i = torch.arange(10, dtype=topk_ids.dtype, device=x.device).repeat(M, 1); [_bezug(experten, w1, torch.zeros(M, H_, dtype=x.dtype, device=x.device), i, 16.0, inv) for inv in (True, False)]
    M, topk = topk_ids.shape
    if t[1] is None or not ab <= M <= bis:
        return False
    if (expert_map is not None or scatter_idx is not None or a1q_scale is not None or getattr(meta, "rank_expert_offset", None) is not None or getattr(meta, "psum_recv_per_rank", None) is not None
            or x.dtype != torch.bfloat16 or x.ndim != 2 or tuple(x.shape) != (M, H_) or not x.is_contiguous() or x.data_ptr() % 16 or w1.data_ptr() % 16
            or h.dtype != torch.bfloat16 or tuple(h.shape) != (M * topk, I_) or not h.is_contiguous()):
        _melde("E1 passt nicht zum Aufruf, heutiger Weg"); return False
    ids, ex, np = kw["sorted_ids"], kw["expert_ids"], kw["num_tokens_padded"]
    if ids.numel() != ex.numel() * MB:
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

        ids, ex, np = moe_align_block_size(topk_ids=topk_ids, block_size=MB, num_experts=experten.global_num_experts, expert_map=None, ignore_invalid_experts=True)
        _melde("E1 braucht eigene Bloecke zu 8 (ein Kernstart mehr), Positionen bis", _stufe(M))
    klammer = float(experten.activation_config.activation_clamped_relu2_limit)
    rechne_eins(x, topk, w1, t[1], ids, ex, np, h, klammer, V1, NW); _melde("E1 rechnet (erste Tabelle mit Aktivierung, Skalen in 2 Bit), Voraus", V1, "Warps", NW, "Positionen bis", _stufe(M))
    if pruefen:
        ez = topk_ids.reshape(-1); _zaehle("E1 gegen Humming invariant", M, h, _bezug(experten, w1, x, topk_ids, klammer, True), ez); _zaehle("E1 gegen Humming im Alltag", M, h, _bezug(experten, w1, x, topk_ids, klammer, False), ez)
    return True


# ---------------------------------------------------------------- nur Rauchtest
def _bezug(experten, w1, x, topk_ids, klammer, invariant):
    """Der heutige Weg der ersten Tabelle samt Aktivierung, wahlweise mit Hummings Modus ohne Abhaengigkeit von der Blockzahl."""
    from vllm import envs
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm.models.mistral.mistral_large5.nvidia.mlp import _clamped_relu2_bf16_exact_into
    from vllm.utils.humming import get_heuristics_config

    tc = _Z.setdefault("tc", {})
    if invariant not in tc:
        tc[invariant] = get_heuristics_config(layer_config=experten.humming_configs["w13"], use_f16_accum=envs.VLLM_HUMMING_USE_F16_ACCUM, use_batch_invariant=invariant, gemm_type=experten.humming_gemm_type())
    Z = topk_ids.numel(); bs = next(c["block_shape"][0] for a, b, c in tc[invariant] if a < Z <= b)
    ids, ex, np = moe_align_block_size(topk_ids=topk_ids, block_size=bs, num_experts=experten.global_num_experts, expert_map=None, ignore_invalid_experts=True)
    g = torch.zeros(Z, I_, dtype=torch.bfloat16, device=x.device); o = torch.empty_like(g)
    experten.humming_forward("w13", inputs=x, weight=w1, input_scale=None, outputs=g, sorted_ids=ids, expert_ids=ex, num_tokens_padded=np, top_k=topk_ids.shape[1], valid_shape_m=Z,
                             compute_config=json.dumps(dict(experten.compute_config, use_batch_invariant=invariant)), tuning_config=json.dumps(tc[invariant]))
    _clamped_relu2_bf16_exact_into(g, o, klammer)
    return o


def _zaehler_anlegen(geraet):
    """Vor jeder Graphaufnahme: Laege das Feld im Speicher eines Graphen, setzte ihn jedes Abspielen auf null zurueck."""
    if wahl()[2] and "feld" not in _Z:
        assert not torch.cuda.is_current_stream_capturing(); _Z["feld"] = torch.zeros(64, 4, dtype=torch.float64, device=geraet)
        threading.Thread(target=_ausgeben, args=(geraet,), daemon=True).start()


def _zaehle(name, M, neu, alt, ez):
    """Zaehlt je Weg und Stufe auf der GPU: ungleiche Werte, Werte, Quadratsumme des Abstands und des Bezugs. Laeuft in aufgenommenen Graphen bei jedem Schritt mit."""
    schl = (name, _stufe(M)); z = _Z["zaehler"].get(schl)
    if z is None:
        z = _Z["zaehler"][schl] = _Z["feld"][len(_Z["zaehler"])]
    gilt = (ez >= 0)[:, None]; a, b = (torch.where(gilt, v.float(), 0.0) for v in (neu, alt)); ungleich = (neu.view(torch.int16) != alt.view(torch.int16)) & gilt
    z.add_(torch.stack((ungleich.sum().double(), gilt.sum().double() * neu.shape[1], (a - b).double().square().sum(), b.double().square().sum())))


def _ausgeben(geraet):
    """Schreibt die Zaehler, sobald lauf.sh die Datei `abfrage` anlegt: vorher nicht, weil Zugriffe neben einer Graphaufnahme verboten sind."""
    ordner = wahl()[2]; torch.cuda.set_device(geraet)
    while True:
        time.sleep(2)
        if os.path.exists(ordner + "/abfrage") and not os.path.exists(ordner + "/zaehler.json"):
            w = _Z["feld"].cpu().tolist(); json.dump([dict(weg=n, bis=s, ungleich=int(v[0]), werte=int(v[1]), abstand=(v[2] / v[3]) ** .5 if v[3] else 0.0) for (n, s), v in zip(_Z["zaehler"], w)], open(ordner + "/neu.json", "w"))
            os.replace(ordner + "/neu.json", ordner + "/zaehler.json")
