"""Nullen-Kernel, Stufe B3: Kern nur ueber die Nicht-Null-Spalten, ohne Matrixbefehl. NICHT bitgleich mit Humming, nur gleich bis auf Rundung.

Idee: `rechne` rechnet fuer alle 4.096 Spalten, obwohl je Zeile rund 86 % der
Eingaben null sind. Hier laeuft je Zeile (Token mal Experte) ein CTA: Er sammelt die Nicht-Null-Spalten der Zeile (Nummer und Wert) und
summiert nur ueber sie, in fp32 mit einem fma je Summand, aufsteigend nach Spaltennummer. Die umsortierte Ablage haelt jede Spalte am
Stueck (384 Byte), eine zweite Tabelle braucht es nicht. Die Gewichte sind exakt dieselben, jedes Produkt ist in fp32 exakt; anders als
bei Humming ist nur die Reihenfolge und Zahl der Rundungen (Humming: je 16 Spalten ein Matrixbefehl). Das Ergebnis haengt nicht vom Lauf ab.

Aufteilung: 128 Faeden je CTA. Erst sammelt Faden g die Spalten der Skalengruppe g (32 Spalten), dann rechnen 96 Faeden je 8 Ausgaenge
(Faden = Kachel T und Wort r der Ablage; ein 32-Bit-Wort der Ablage = 8 Gewichte dieser Ausgaenge). Je Eintrag zwei Ladebefehle (Gewichtswort,
Skalenwort), VW Eintraege im Voraus. Am Ende der Liste stehen Null-Eintraege (Spalte 0, Wert 0): ein Produkt mit null aendert die Summe nicht.
Vorzeichen der Null: Ein Ergebnis null ist hier immer +0; Humming kann -0 liefern, wenn nur Null-Produkte mit negativem Vorzeichen zusammenkommen.
Platzhalter: K, N, VW."""
import ctypes

import torch

import nullsprung as ns

CODE_B3 = r"""
#include <cuda_bf16.h>
#define K %(K)d
#define N %(N)d
#define KS (K/32)
#define NT (N/64)
#define VW %(VW)d
#define NTHR 128
typedef unsigned int u32; typedef unsigned short u16; typedef unsigned char u8;

// Gewicht als float: Nibble e2m1 (Bits 2..0 Betrag, 3 Vorzeichen) mal f = 2^(Skala-1), exakt (wie `wert` in nullsprung.py, nur ohne Kuerzen auf bf16)
__device__ __forceinline__ float gewicht(u32 nib, float f) {
  float r;
  asm("mul.rn.f32 %%0,%%1,%%2;" : "=f"(r) : "f"(__uint_as_float(((nib & 8u) << 28) | ((nib & 7u) << 22))), "f"(f));
  return r;
}

extern "C" __global__ void spalten(const u16* __restrict__ x, const u32* __restrict__ w, const u8* __restrict__ sk, const int* __restrict__ ez,
                                   u16* __restrict__ aus, int zeilen) {
  const int z = blockIdx.x;
  if (z >= zeilen) return;
  const int e = ez[z];
  if (e < 0) return;
  __shared__ u32 lok[K];              // je Skalengruppe bis zu 32 Eintraege: Spalte | Wert << 16
  __shared__ u32 flach[K + 2 * VW];   // dieselben Eintraege am Stueck, aufsteigend nach Spalte, danach Null-Eintraege
  __shared__ u32 anz[KS + 1];         // Eintraege je Skalengruppe, am Ende die Summe
  const int th = threadIdx.x;
  for (int g = th; g < KS; g += NTHR) {
    const uint4* p = (const uint4*)(x + (size_t)z * K + g * 32);
    u32 c = 0;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint4 v = p[j];
      const u32 wd[4] = {v.x, v.y, v.z, v.w};
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        const u32 val = (wd[i >> 1] >> (16 * (i & 1))) & 0xFFFFu;
        if (val & 0x7FFFu) { lok[g * 32 + c] = (u32)(g * 32 + j * 8 + i) | (val << 16); c++; }
      }
    }
    anz[g] = c;
  }
  __syncthreads();
  for (int g = th; g < KS; g += NTHR) {
    u32 ab = 0;
    for (int i = 0; i < g; i++) ab += anz[i];
    const u32 c = anz[g];
    for (u32 j = 0; j < c; j++) flach[ab + j] = lok[g * 32 + j];
    if (g == KS - 1) {
      anz[KS] = ab + c;
      #pragma unroll
      for (int j = 0; j < 2 * VW; j++) flach[ab + c + j] = 0;
    }
  }
  __syncthreads();
  if (th >= NT * 8) return;
  const int T = th >> 3, r = th & 7, nnz = (int)anz[KS];
  const u32* Wz = w + (size_t)e * K * NT * 8 + T * 8 + r;
  const uint2* Sz = (const uint2*)(sk + (size_t)e * KS * NT * 64) + T * 8 + r;
  float acc[8];
  #pragma unroll
  for (int i = 0; i < 8; i++) acc[i] = 0.f;
  u32 ee[2][VW], ww[2][VW]; uint2 ss[2][VW];
  auto lade = [&](int s, int j0) {
    #pragma unroll
    for (int i = 0; i < VW; i++) {
      const u32 ent = flach[j0 + i]; const u32 k = ent & 0xFFFFu;
      ee[s][i] = ent; ww[s][i] = Wz[(size_t)k * NT * 8]; ss[s][i] = Sz[(size_t)(k >> 5) * NT * 8];
    }
  };
  if (nnz > 0) lade(0, 0);
  #pragma unroll 1
  for (int j0 = 0; j0 < nnz; j0 += 2 * VW) {
    #pragma unroll
    for (int s = 0; s < 2; s++) {
      if (j0 + s * VW >= nnz) break;
      if (j0 + (s + 1) * VW < nnz) lade(1 - s, j0 + (s + 1) * VW);
      #pragma unroll
      for (int i = 0; i < VW; i++) {
        const float xf = __uint_as_float((ee[s][i] >> 16) << 16);
        const u32 wort = ww[s][i]; const u32 sc[2] = {ss[s][i].x, ss[s][i].y};
        #pragma unroll
        for (int q = 0; q < 4; q++)
          #pragma unroll
          for (int h = 0; h < 2; h++) {
            const u32 sb = (sc[q >> 1] >> (16 * (q & 1) + 8 * h)) & 0xFFu;
            acc[2 * q + h] = fmaf(gewicht(wort >> (8 * q + 4 * h), __uint_as_float((sb + 126u) << 23)), xf, acc[2 * q + h]);
          }
      }
    }
  }
  #pragma unroll
  for (int q = 0; q < 4; q++)
    #pragma unroll
    for (int h = 0; h < 2; h++) {
      u32 o;
      // + 0.f: eine Summe, die auf -0 gerundet wurde (winzige Produkte), wird +0. Humming liefert dort je nach Vorzeichen der Null-Eingaben +0 oder -0.
      asm("cvt.rn.bf16.f32 %%0,%%1;" : "=h"(*(u16*)&o) : "f"(acc[2 * q + h] + 0.f));
      aus[(size_t)z * N + T * 64 + q * 16 + 8 * h + r] = *(u16*)&o;
    }
}
"""


# Geteilte Fassung (27.12., nach dem ersten GPU-Fenster): B3 braucht bei 1 und 3 Zeilen 103 bis 111 us fuer die zweite Tabelle, der Nullen-Kernel 49 bis 82,
# weil ein CTA je Zeile alle rund 600 bis 700 Nicht-Null-Spalten nacheinander holt (eine Ladekette). Hier teilen sich TEILE CTAs die Spalten einer Zeile
# (Teil t: Spalten [t, t + 1) * K / TEILE), jeder sammelt und summiert nur seine, und der kleine Kern `summe_teile` zaehlt die fp32-Teilsummen in fester
# Reihenfolge zusammen. Klasse wie B3: gleich bis auf Rundung, wiederholbar.
CODE_B3S = r"""
#include <cuda_bf16.h>
#define K %(K)d
#define N %(N)d
#define KS (K/32)
#define NT (N/64)
#define VW %(VW)d
#define TEILE %(TEILE)d
#define KT (K/TEILE)
#define KST (KS/TEILE)
#define NTHR 128
typedef unsigned int u32; typedef unsigned short u16; typedef unsigned char u8;

__device__ __forceinline__ float gewicht(u32 nib, float f) {
  float r;
  asm("mul.rn.f32 %%0,%%1,%%2;" : "=f"(r) : "f"(__uint_as_float(((nib & 8u) << 28) | ((nib & 7u) << 22))), "f"(f));
  return r;
}

// Gitter (TEILE, Zeilen). teil: fp32 [TEILE][zeilen][N]
extern "C" __global__ void spalten_teile(const u16* __restrict__ x, const u32* __restrict__ w, const u8* __restrict__ sk, const int* __restrict__ ez,
                                         float* __restrict__ teil, int zeilen) {
  const int z = blockIdx.y, tl = blockIdx.x;
  if (z >= zeilen) return;
  const int e = ez[z];
  if (e < 0) return;
  __shared__ u32 lok[KT];              // je Skalengruppe dieses Teils bis zu 32 Eintraege: Spalte | Wert << 16
  __shared__ u32 flach[KT + 2 * VW];   // dieselben Eintraege am Stueck, aufsteigend nach Spalte, danach Null-Eintraege
  __shared__ u32 anz[KST + 1];         // Eintraege je Skalengruppe, am Ende die Summe
  const int th = threadIdx.x, gab = tl * KST;
  for (int g = th; g < KST; g += NTHR) {
    const uint4* p = (const uint4*)(x + (size_t)z * K + (gab + g) * 32);
    u32 c = 0;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint4 v = p[j];
      const u32 wd[4] = {v.x, v.y, v.z, v.w};
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        const u32 val = (wd[i >> 1] >> (16 * (i & 1))) & 0xFFFFu;
        if (val & 0x7FFFu) { lok[g * 32 + c] = (u32)((gab + g) * 32 + j * 8 + i) | (val << 16); c++; }
      }
    }
    anz[g] = c;
  }
  __syncthreads();
  for (int g = th; g < KST; g += NTHR) {
    u32 ab = 0;
    for (int i = 0; i < g; i++) ab += anz[i];
    const u32 c = anz[g];
    for (u32 j = 0; j < c; j++) flach[ab + j] = lok[g * 32 + j];
    if (g == KST - 1) {
      anz[KST] = ab + c;
      #pragma unroll
      for (int j = 0; j < 2 * VW; j++) flach[ab + c + j] = 0;
    }
  }
  __syncthreads();
  if (th >= NT * 8) return;
  const int T = th >> 3, r = th & 7, nnz = (int)anz[KST];
  const u32* Wz = w + (size_t)e * K * NT * 8 + T * 8 + r;
  const uint2* Sz = (const uint2*)(sk + (size_t)e * KS * NT * 64) + T * 8 + r;
  float acc[8];
  #pragma unroll
  for (int i = 0; i < 8; i++) acc[i] = 0.f;
  u32 ee[2][VW], ww[2][VW]; uint2 ss[2][VW];
  auto lade = [&](int s, int j0) {
    #pragma unroll
    for (int i = 0; i < VW; i++) {
      const u32 ent = flach[j0 + i]; const u32 k = ent & 0xFFFFu;
      ee[s][i] = ent; ww[s][i] = Wz[(size_t)k * NT * 8]; ss[s][i] = Sz[(size_t)(k >> 5) * NT * 8];
    }
  };
  if (nnz > 0) lade(0, 0);
  #pragma unroll 1
  for (int j0 = 0; j0 < nnz; j0 += 2 * VW) {
    #pragma unroll
    for (int s = 0; s < 2; s++) {
      if (j0 + s * VW >= nnz) break;
      if (j0 + (s + 1) * VW < nnz) lade(1 - s, j0 + (s + 1) * VW);
      #pragma unroll
      for (int i = 0; i < VW; i++) {
        const float xf = __uint_as_float((ee[s][i] >> 16) << 16);
        const u32 wort = ww[s][i]; const u32 sc[2] = {ss[s][i].x, ss[s][i].y};
        #pragma unroll
        for (int q = 0; q < 4; q++)
          #pragma unroll
          for (int h = 0; h < 2; h++) {
            const u32 sb = (sc[q >> 1] >> (16 * (q & 1) + 8 * h)) & 0xFFu;
            acc[2 * q + h] = fmaf(gewicht(wort >> (8 * q + 4 * h), __uint_as_float((sb + 126u) << 23)), xf, acc[2 * q + h]);
          }
      }
    }
  }
  #pragma unroll
  for (int q = 0; q < 4; q++)
    #pragma unroll
    for (int h = 0; h < 2; h++) teil[((size_t)tl * zeilen + z) * N + T * 64 + q * 16 + 8 * h + r] = acc[2 * q + h];
}

// Teilsummen in fester Reihenfolge zusammenzaehlen, einmal auf bf16 runden (null immer als +0). Gitter (Zeilen), 256 Faeden.
extern "C" __global__ void summe_teile(const float* __restrict__ teil, const int* __restrict__ ez, u16* __restrict__ aus, int zeilen) {
  const int z = blockIdx.x;
  if (z >= zeilen || ez[z] < 0) return;
  for (int n = threadIdx.x; n < N; n += blockDim.x) {
    float s = teil[(size_t)z * N + n];
    #pragma unroll
    for (int tl = 1; tl < TEILE; tl++) s += teil[((size_t)tl * zeilen + z) * N + n];
    u32 o;
    asm("cvt.rn.bf16.f32 %%0,%%1;" : "=h"(*(u16*)&o) : "f"(s + 0.f));
    aus[(size_t)z * N + n] = *(u16*)&o;
  }
}
"""


def quelltext_b3(K, N, VW):
    assert K % 32 == 0 and K <= 4096 and N % 64 == 0 and N // 64 * 8 <= 128 and VW in (1, 2, 4, 8, 16)
    return CODE_B3 % dict(K=K, N=N, VW=VW)


class _KernB3(ns.KernelRuntime):
    disable_fast_math = True

    def __init__(self, K, N, VW):
        if self.inited:
            return
        self.p = (K, N, VW)
        self.__post_init__()

    def init_kernel(self):
        from humming.jit.compiler import NVRTCCompiler

        datei = NVRTCCompiler.compile(quelltext_b3(*self.p), sm_version=self.sm_version_str, kernel_expr=None, disable_fast_math=True)
        r, m = ns.cbd.cuModuleLoad(datei.encode()); assert r == 0, repr(r)
        r, self.f = ns.cbd.cuModuleGetFunction(m, b"spalten"); assert r == 0, repr(r)
        self.register = ns.cbd.cuFuncGetAttribute(ns.cbd.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, self.f)[1]
        self.auslagerung = ns.cbd.cuFuncGetAttribute(ns.cbd.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, self.f)[1]


def b3_moeglich(x, ez):
    """Die Eingaben werden in 16-Byte-Stuecken gelesen; die Experten je Zeile muessen als int32 am Stueck liegen."""
    return x.data_ptr() % 16 == 0 and x.is_contiguous() and ez.dtype == torch.int32 and ez.is_contiguous()


def spalten(x, W, S, ez, aus, VW=4):
    """x [Zeilen, K] bf16, ez [Zeilen] int32 (Experte je Zeile, negativ = Zeile auslassen), aus [Zeilen, N] bf16. Braucht keine Bloecke."""
    K, N = W.shape[1], W.shape[2] * 64; zeilen = x.shape[0]
    assert b3_moeglich(x, ez) and ez.numel() == zeilen, "Eingaben fuer B3 nicht passend"
    ns._start(_KernB3(K, N, VW).f, (zeilen, 1, 1), (128, 1, 1), (x, W, S, ez, aus, zeilen))
    return aus


def quelltext_b3s(K, N, VW, TEILE):
    assert K % 32 == 0 and K <= 4096 and N % 64 == 0 and N // 64 * 8 <= 128 and VW in (1, 2, 4, 8, 16) and TEILE >= 2 and (K // 32) % TEILE == 0
    return CODE_B3S % dict(K=K, N=N, VW=VW, TEILE=TEILE)


class _KernB3Teile(ns.KernelRuntime):
    disable_fast_math = True

    def __init__(self, K, N, VW, TEILE):
        if self.inited:
            return
        self.p = (K, N, VW, TEILE)
        self.__post_init__()

    def init_kernel(self):
        from humming.jit.compiler import NVRTCCompiler

        datei = NVRTCCompiler.compile(quelltext_b3s(*self.p), sm_version=self.sm_version_str, kernel_expr=None, disable_fast_math=True)
        r, m = ns.cbd.cuModuleLoad(datei.encode()); assert r == 0, repr(r)
        r, self.f = ns.cbd.cuModuleGetFunction(m, b"spalten_teile"); assert r == 0, repr(r)
        r, self.summe = ns.cbd.cuModuleGetFunction(m, b"summe_teile"); assert r == 0, repr(r)
        self.register = ns.cbd.cuFuncGetAttribute(ns.cbd.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, self.f)[1]
        self.auslagerung = ns.cbd.cuFuncGetAttribute(ns.cbd.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, self.f)[1]


def spalten_teile(x, W, S, ez, aus, teil, VW=8, TEILE=8):
    """Wie `spalten`, aber TEILE CTAs je Zeile. teil: fp32-Arbeitspuffer mit mindestens TEILE * Zeilen * N Werten."""
    K, N = W.shape[1], W.shape[2] * 64; zeilen = x.shape[0]; k = _KernB3Teile(K, N, VW, TEILE)
    assert b3_moeglich(x, ez) and ez.numel() == zeilen and teil.dtype == torch.float32 and teil.is_contiguous() and teil.numel() >= TEILE * zeilen * N, "Eingaben fuer B3 (geteilt) nicht passend"
    ns._start(k.f, (TEILE, zeilen, 1), (128, 1, 1), (x, W, S, ez, teil, zeilen))
    ns._start(k.summe, (zeilen, 1, 1), (256, 1, 1), (teil, ez, aus, zeilen))
    return aus
