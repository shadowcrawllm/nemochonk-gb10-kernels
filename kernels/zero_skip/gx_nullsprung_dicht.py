"""Zweite Expertentabelle fuer viele Zeilen je Experte (Einlesen), auf derselben Spaltenablage W/S wie nullsprung.py.
Rechnung je Ausgabewert unveraendert (gleiche MMA-Folge aufsteigend ueber k, gleiche Operanden), deshalb bitgleich mit nullsprung.py und
mit Humming use_batch_invariant. Unterschiede zu nullsprung.py, alle nur in der Aufteilung:
  - MASKE=0: keine Maske, alle Spalten werden gelesen. Bei vollen Bloecken ist fast jede Spalte in irgendeiner Zeile ungleich null;
    der Maskenlauf liest dann nur die Eingaben ein zweites Mal aus dem Speicher.
  - NW Kacheln je Block nebeneinander in einem CTA: Eingaben und Gewichtszeilen kommen aus dem gemeinsamen L1 (NW=4: ganze 128-Byte-Zeilen).
  - QW 16er-Zeilenbloecke je Warp (4 = ganze Kachel, 2 = halbe): mit QW=2 passen 64 Zeilen je Block in die Register.
mma() und wert() stammen aus nullsprung.py."""
import torch

import nullsprung as ns

CODE = r"""
#include <cuda_bf16.h>
#define K %(K)d
#define N %(N)d
#define KG (K/16)
#define KS (K/32)
#define NT (N/64)
#define MB %(MB)d
#define V %(V)d
#define NW %(NW)d
#define QW %(QW)d
#define MASKE %(MASKE)d
#define WJT (4/QW)        // Warps je Kachel
typedef unsigned int u32; typedef unsigned short u16; typedef unsigned char u8;

__device__ __forceinline__ void mma(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%%0,%%1,%%2,%%3},{%%4,%%5,%%6,%%7},{%%8,%%9},{%%0,%%1,%%2,%%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 wert(u32 nib, float f) {
  float r;
  asm("mul.rn.f32 %%0,%%1,%%2;" : "=f"(r) : "f"(__uint_as_float(((nib & 8u) << 28) | ((nib & 7u) << 22))), "f"(f));
  return __float_as_uint(r) >> 16;
}

extern "C" __global__ void dicht(const u32* __restrict__ x, const u32* __restrict__ w, const u8* __restrict__ sk, const int* __restrict__ ids,
                                 const int* __restrict__ ex, const int* __restrict__ np, const u16* __restrict__ mk, u16* __restrict__ aus, int zeilen) {
  const int b = blockIdx.y;
  if (b * MB >= np[0]) return;
  const int e = ex[b];
  if (e < 0) return;
  const int wp = threadIdx.x >> 5, L = threadIdx.x & 31, r = L >> 2, t = L & 3;
  const int T = blockIdx.x * NW + wp / WJT, q0 = (wp %% WJT) * QW;
  int zid[MB / 8]; bool halb[MB / 8];
  #pragma unroll
  for (int h = 0; h < MB / 8; h++) {
    zid[h] = ids[b * MB + h * 8 + r];
    const bool g = zid[h] >= 0 && zid[h] < zeilen;
    if (!g) zid[h] = -1;
    halb[h] = __any_sync(0xFFFFFFFFu, g);
  }
  const u32* W = w + (size_t)e * K * NT * 8 + T * 8 + r;
  const uint2* S = (const uint2*)(sk + (size_t)e * KS * NT * 64) + T * 8 + r;
#if MASKE
  const u16* M = mk + b * KG;
#endif
  float acc[MB / 8][QW][4];
  #pragma unroll
  for (int h = 0; h < MB / 8; h++)
    #pragma unroll
    for (int q = 0; q < QW; q++)
      #pragma unroll
      for (int i = 0; i < 4; i++) acc[h][q][i] = 0.f;

  u32 ww[2][V][4], bb[2][V][MB / 8][2]; uint2 ss[2][V / 2];
  auto lade = [&](int s, int g0) {
    #pragma unroll
    for (int j = 0; j < V; j++) {
      const int g = g0 + j;
#if MASKE
      const u32 m = M[g];
#endif
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        const int k = 2 * t + (i & 1) + (i >> 1) * 8;
#if MASKE
        ww[s][j][i] = 0;
        if ((m >> k) & 1) ww[s][j][i] = W[(size_t)(g * 16 + k) * NT * 8];
#else
        ww[s][j][i] = W[(size_t)(g * 16 + k) * NT * 8];
#endif
      }
      #pragma unroll
      for (int h = 0; h < MB / 8; h++) {
        bb[s][j][h][0] = bb[s][j][h][1] = 0;
        if (zid[h] >= 0) {
          const u32* p = x + (size_t)zid[h] * (K / 2) + g * 8 + t;
          bb[s][j][h][0] = p[0]; bb[s][j][h][1] = p[4];
        }
      }
      if (!(j & 1)) ss[s][j / 2] = S[(g / 2) * NT * 8];
    }
  };
  lade(0, 0);
  #pragma unroll 1
  for (int g0 = 0; g0 < KG; g0 += 2 * V) {
    #pragma unroll
    for (int s = 0; s < 2; s++) {
      const int naechst = g0 + (s + 1) * V;
      if (naechst < KG) lade(1 - s, naechst);
      #pragma unroll
      for (int j = 0; j < V; j++) {
        const u32 sc[2] = {ss[s][j / 2].x, ss[s][j / 2].y};
        #pragma unroll
        for (int qq = 0; qq < QW; qq++) {
          const int q = q0 + qq;
          u32 a[4];
          #pragma unroll
          for (int h = 0; h < 2; h++) {
            const u32 sb = (sc[q >> 1] >> (16 * (q & 1) + 8 * h)) & 0xFFu;
            const float f = __uint_as_float((sb + 126u) << 23);
            #pragma unroll
            for (int p = 0; p < 2; p++)
              a[2 * p + h] = wert(ww[s][j][2 * p] >> (8 * q + 4 * h), f) | (wert(ww[s][j][2 * p + 1] >> (8 * q + 4 * h), f) << 16);
          }
          #pragma unroll
          for (int h = 0; h < MB / 8; h++)
            if (h == 0 || halb[h]) mma(acc[h][qq], a[0], a[1], a[2], a[3], bb[s][j][h][0], bb[s][j][h][1]);
        }
      }
    }
  }
  #pragma unroll
  for (int h = 0; h < MB / 8; h++) {
    if (!halb[h]) continue;
    #pragma unroll
    for (int c = 0; c < 2; c++) {
      const int id = ids[b * MB + h * 8 + 2 * t + c];
      if (id < 0 || id >= zeilen) continue;
      #pragma unroll
      for (int qq = 0; qq < QW; qq++)
        #pragma unroll
        for (int i = 0; i < 2; i++) {
          u32 o;
          asm("cvt.rn.bf16.f32 %%0,%%1;" : "=h"(*(u16*)&o) : "f"(acc[h][qq][2 * i + c]));
          aus[(size_t)id * N + T * 64 + (q0 + qq) * 16 + r + 8 * i] = *(u16*)&o;
        }
    }
  }
}
"""


# Gestufte Fassung: Eingaben, Gewichte und Skalen kommen je Stufe (V 16er-Gruppen) mit cp.async in den gemeinsamen Speicher des CTA,
# doppelt gepuffert; gerechnet wird aus dem gemeinsamen Speicher. Die Faeden warten so nicht einzeln auf den Hauptspeicher, und ohne
# Vorauslade-Register passen 64 Zeilen je Block. Rechnung je Ausgabewert wie oben.
CODE_S = r"""
#include <cuda_bf16.h>
#define K %(K)d
#define N %(N)d
#define KG (K/16)
#define KS (K/32)
#define NT (N/64)
#define MB %(MB)d
#define V %(V)d
#define NW %(NW)d
#define QW %(QW)d
#define WJT (4/QW)
#define NTHR (32*NW*WJT)
#define NST (KG/V)
#define XW (V*8)          // Woerter Eingabe je Zeile und Stufe
#define WW (NW*8)         // Woerter Gewicht je Spalte k
typedef unsigned int u32; typedef unsigned short u16; typedef unsigned char u8;
struct Stufe { u32 x[MB][XW]; u32 w[V * 16][WW]; uint2 s[V / 2][WW]; };

__device__ __forceinline__ void mma(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%%0,%%1,%%2,%%3},{%%4,%%5,%%6,%%7},{%%8,%%9},{%%0,%%1,%%2,%%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 wert(u32 nib, float f) {
  float r;
  asm("mul.rn.f32 %%0,%%1,%%2;" : "=f"(r) : "f"(__uint_as_float(((nib & 8u) << 28) | ((nib & 7u) << 22))), "f"(f));
  return __float_as_uint(r) >> 16;
}
__device__ __forceinline__ void kopie16(void* ziel, const void* quelle) {
  const u32 z = (u32)__cvta_generic_to_shared(ziel);
  asm volatile("cp.async.cg.shared.global [%%0], [%%1], 16;" :: "r"(z), "l"(quelle) : "memory");
}

extern "C" __global__ void gestuft(const u32* __restrict__ x, const u32* __restrict__ w, const u8* __restrict__ sk, const int* __restrict__ ids,
                                   const int* __restrict__ ex, const int* __restrict__ np, u16* __restrict__ aus, int zeilen) {
  const int b = blockIdx.y;
  if (b * MB >= np[0]) return;
  const int e = ex[b];
  if (e < 0) return;
  __shared__ __align__(16) Stufe sm[2];
  __shared__ int zs[MB];
  const int th = threadIdx.x, wp = th >> 5, L = th & 31, r = L >> 2, t = L & 3;
  const int T0 = blockIdx.x * NW, Tl = wp / WJT, q0 = (wp %% WJT) * QW;
  // Zeilen des Blocks; die Eingaben ungueltiger Zeilen bleiben in beiden Puffern null
  for (int i = th; i < MB; i += NTHR) { const int id = ids[b * MB + i]; zs[i] = (id >= 0 && id < zeilen) ? id : -1; }
  for (int i = th; i < 2 * MB * XW; i += NTHR) sm[i / (MB * XW)].x[(i %% (MB * XW)) / XW][i %% XW] = 0;
  __syncthreads();
  bool halb[MB / 8];
  #pragma unroll
  for (int h = 0; h < MB / 8; h++) halb[h] = __any_sync(0xFFFFFFFFu, zs[h * 8 + r] >= 0);
  const u32* Wb = w + (size_t)e * K * NT * 8 + T0 * 8;
  const uint2* Sb = (const uint2*)(sk + (size_t)e * KS * NT * 64) + T0 * 8;
  auto hole = [&](int puffer, int st) {
    Stufe& d = sm[puffer];
    for (int c = th; c < MB * 2 * V; c += NTHR) {
      const int tok = c / (2 * V), ch = c %% (2 * V), id = zs[tok];
      if (id >= 0) kopie16(&d.x[tok][ch * 4], x + (size_t)id * (K / 2) + st * XW + ch * 4);
    }
    for (int c = th; c < V * 16 * NW * 2; c += NTHR) {
      const int kk = c / (NW * 2), ch = c %% (NW * 2);
      kopie16(&d.w[kk][ch * 4], Wb + (size_t)(st * V * 16 + kk) * NT * 8 + ch * 4);
    }
    for (int c = th; c < (V / 2) * NW * 4; c += NTHR) {
      const int k2 = c / (NW * 4), ch = c %% (NW * 4);
      kopie16(&d.s[k2][ch * 2], Sb + (size_t)(st * (V / 2) + k2) * NT * 8 + ch * 2);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  float acc[MB / 8][QW][4];
  #pragma unroll
  for (int h = 0; h < MB / 8; h++)
    #pragma unroll
    for (int q = 0; q < QW; q++)
      #pragma unroll
      for (int i = 0; i < 4; i++) acc[h][q][i] = 0.f;
  hole(0, 0);
  #pragma unroll 1
  for (int st = 0; st < NST; st++) {
    if (st + 1 < NST) { hole((st + 1) & 1, st + 1); asm volatile("cp.async.wait_group 1;" ::: "memory"); }
    else asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const Stufe& d = sm[st & 1];
    #pragma unroll
    for (int j = 0; j < V; j++) {
      u32 w4[4], bb[MB / 8][2];
      #pragma unroll
      for (int i = 0; i < 4; i++) w4[i] = d.w[j * 16 + 2 * t + (i & 1) + (i >> 1) * 8][Tl * 8 + r];
      const uint2 s2 = d.s[j / 2][Tl * 8 + r];
      const u32 sc[2] = {s2.x, s2.y};
      #pragma unroll
      for (int h = 0; h < MB / 8; h++) { bb[h][0] = d.x[h * 8 + r][j * 8 + t]; bb[h][1] = d.x[h * 8 + r][j * 8 + t + 4]; }
      #pragma unroll
      for (int qq = 0; qq < QW; qq++) {
        const int q = q0 + qq;
        u32 a[4];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
          const u32 sb = (sc[q >> 1] >> (16 * (q & 1) + 8 * h)) & 0xFFu;
          const float f = __uint_as_float((sb + 126u) << 23);
          #pragma unroll
          for (int p = 0; p < 2; p++)
            a[2 * p + h] = wert(w4[2 * p] >> (8 * q + 4 * h), f) | (wert(w4[2 * p + 1] >> (8 * q + 4 * h), f) << 16);
        }
        #pragma unroll
        for (int h = 0; h < MB / 8; h++)
          if (h == 0 || halb[h]) mma(acc[h][qq], a[0], a[1], a[2], a[3], bb[h][0], bb[h][1]);
      }
    }
    __syncthreads();   // erst wenn alle aus diesem Puffer gelesen haben, darf er neu gefuellt werden
  }
  #pragma unroll
  for (int h = 0; h < MB / 8; h++) {
    if (!halb[h]) continue;
    #pragma unroll
    for (int c = 0; c < 2; c++) {
      const int id = zs[h * 8 + 2 * t + c];
      if (id < 0) continue;
      #pragma unroll
      for (int qq = 0; qq < QW; qq++)
        #pragma unroll
        for (int i = 0; i < 2; i++) {
          u32 o;
          asm("cvt.rn.bf16.f32 %%0,%%1;" : "=h"(*(u16*)&o) : "f"(acc[h][qq][2 * i + c]));
          aus[(size_t)id * N + T0 * 64 + Tl * 64 + (q0 + qq) * 16 + r + 8 * i] = *(u16*)&o;
        }
    }
  }
}
"""


def quelltext_s(K, N, MB, V, NW, QW):
    assert MB % 8 == 0 and V % 2 == 0 and (K // 16) % V == 0 and QW in (2, 4) and (N // 64) % NW == 0 and 32 * NW * (4 // QW) <= 1024
    assert 2 * (MB * V * 32 + V * 16 * NW * 32 + V * NW * 32) + 4 * MB <= 48 * 1024, "gemeinsamer Speicher ueber 48 KB"
    return CODE_S % dict(K=K, N=N, MB=MB, V=V, NW=NW, QW=QW)


# Ring-Fassung: wie gestuft, aber mit R Puffern im dynamischen gemeinsamen Speicher (R-1 Stufen sind unterwegs, waehrend eine gerechnet
# wird) und mit gesammelter Ausgabe (je Zeile und Kachel 128 Byte am Stueck statt verstreuter 2-Byte-Schreibzugriffe). Ueber die Groesse
# des gemeinsamen Speichers laesst sich begrenzen, wie viele CTA je SM zugleich laufen: Humming laesst bei grossen Aufrufen nur einen
# zu, damit Eingaben und Gewichte der laufenden Bloecke zusammen in den L2 passen (24 MB), und laedt dafuer fuenf Stufen tief vor.
CODE_R = r"""
#include <cuda_bf16.h>
#define K %(K)d
#define N %(N)d
#define KG (K/16)
#define KS (K/32)
#define NT (N/64)
#define MB %(MB)d
#define V %(V)d
#define NW %(NW)d
#define QW %(QW)d
#define R %(R)d
#define RM1 %(RM1)d
#define AUSG %(AUSG)d
#define WJT (4/QW)
#define NTHR (32*NW*WJT)
#define NST (KG/V)
#define XW (V*8)
#define WW (NW*8)
#define ZSB ((MB*4+15)/16*16)
#define TEXT_(a) #a
#define TEXT(a) TEXT_(a)
typedef unsigned int u32; typedef unsigned short u16; typedef unsigned char u8;
struct Stufe { u32 x[MB][XW]; u32 w[V * 16][WW]; uint2 s[V / 2][WW]; };

__device__ __forceinline__ void mma(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%%0,%%1,%%2,%%3},{%%4,%%5,%%6,%%7},{%%8,%%9},{%%0,%%1,%%2,%%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 wert(u32 nib, float f) {
  float r;
  asm("mul.rn.f32 %%0,%%1,%%2;" : "=f"(r) : "f"(__uint_as_float(((nib & 8u) << 28) | ((nib & 7u) << 22))), "f"(f));
  return __float_as_uint(r) >> 16;
}
__device__ __forceinline__ void kopie16(void* ziel, const void* quelle) {
  const u32 z = (u32)__cvta_generic_to_shared(ziel);
  asm volatile("cp.async.cg.shared.global [%%0], [%%1], 16;" :: "r"(z), "l"(quelle) : "memory");
}

extern "C" __global__ void ring(const u32* __restrict__ x, const u32* __restrict__ w, const u8* __restrict__ sk, const int* __restrict__ ids,
                                const int* __restrict__ ex, const int* __restrict__ np, u16* __restrict__ aus, int zeilen) {
  const int b = blockIdx.y;
  if (b * MB >= np[0]) return;
  const int e = ex[b];
  if (e < 0) return;
  extern __shared__ __align__(16) unsigned char sm_roh[];
  int* zs = (int*)sm_roh; Stufe* sm = (Stufe*)(sm_roh + ZSB);
  const int th = threadIdx.x, wp = th >> 5, L = th & 31, r = L >> 2, t = L & 3;
  const int T0 = blockIdx.x * NW, Tl = wp / WJT, q0 = (wp %% WJT) * QW;
  for (int i = th; i < MB; i += NTHR) { const int id = ids[b * MB + i]; zs[i] = (id >= 0 && id < zeilen) ? id : -1; }
  __syncthreads();
  bool halb[MB / 8];
  #pragma unroll
  for (int h = 0; h < MB / 8; h++) halb[h] = __any_sync(0xFFFFFFFFu, zs[h * 8 + r] >= 0);
  const u32* Wb = w + (size_t)e * K * NT * 8 + T0 * 8;
  const uint2* Sb = (const uint2*)(sk + (size_t)e * KS * NT * 64) + T0 * 8;
  // Eingaben ungueltiger Zeilen werden nicht geladen: ihre Spalten im MMA haengen nur von ihnen selbst ab und werden nie geschrieben.
  auto hole = [&](int puffer, int st) {
    Stufe& d = sm[puffer];
    for (int c = th; c < MB * 2 * V; c += NTHR) {
      const int tok = c / (2 * V), ch = c %% (2 * V), id = zs[tok];
      if (id >= 0) kopie16(&d.x[tok][ch * 4], x + (size_t)id * (K / 2) + st * XW + ch * 4);
    }
    for (int c = th; c < V * 16 * NW * 2; c += NTHR) {
      const int kk = c / (NW * 2), ch = c %% (NW * 2);
      kopie16(&d.w[kk][ch * 4], Wb + (size_t)(st * V * 16 + kk) * NT * 8 + ch * 4);
    }
    for (int c = th; c < (V / 2) * NW * 4; c += NTHR) {
      const int k2 = c / (NW * 4), ch = c %% (NW * 4);
      kopie16(&d.s[k2][ch * 2], Sb + (size_t)(st * (V / 2) + k2) * NT * 8 + ch * 2);
    }
  };
  float acc[MB / 8][QW][4];
  #pragma unroll
  for (int h = 0; h < MB / 8; h++)
    #pragma unroll
    for (int q = 0; q < QW; q++)
      #pragma unroll
      for (int i = 0; i < 4; i++) acc[h][q][i] = 0.f;
  // R-1 Stufen vorab anfordern; danach je Durchgang genau eine weitere Gruppe (am Ende leer), sodass immer R-1 Gruppen juenger sind
  // als die Stufe, die gerade gebraucht wird.
  #pragma unroll 1
  for (int s = 0; s < R - 1; s++) { if (s < NST) hole(s, s); asm volatile("cp.async.commit_group;" ::: "memory"); }
  #pragma unroll 1
  for (int st = 0; st < NST; st++) {
    if (st + R - 1 < NST) hole((st + R - 1) %% R, st + R - 1);
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group " TEXT(RM1) ";" ::: "memory");
    __syncthreads();
    const Stufe& d = sm[st %% R];
    #pragma unroll
    for (int j = 0; j < V; j++) {
      u32 w4[4], bb[MB / 8][2];
      #pragma unroll
      for (int i = 0; i < 4; i++) w4[i] = d.w[j * 16 + 2 * t + (i & 1) + (i >> 1) * 8][Tl * 8 + r];
      const uint2 s2 = d.s[j / 2][Tl * 8 + r];
      const u32 sc[2] = {s2.x, s2.y};
      #pragma unroll
      for (int h = 0; h < MB / 8; h++) { bb[h][0] = d.x[h * 8 + r][j * 8 + t]; bb[h][1] = d.x[h * 8 + r][j * 8 + t + 4]; }
      #pragma unroll
      for (int qq = 0; qq < QW; qq++) {
        const int q = q0 + qq;
        u32 a[4];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
          const u32 sb = (sc[q >> 1] >> (16 * (q & 1) + 8 * h)) & 0xFFu;
          const float f = __uint_as_float((sb + 126u) << 23);
          #pragma unroll
          for (int p = 0; p < 2; p++)
            a[2 * p + h] = wert(w4[2 * p] >> (8 * q + 4 * h), f) | (wert(w4[2 * p + 1] >> (8 * q + 4 * h), f) << 16);
        }
        #pragma unroll
        for (int h = 0; h < MB / 8; h++)
          if (h == 0 || halb[h]) mma(acc[h][qq], a[0], a[1], a[2], a[3], bb[h][0], bb[h][1]);
      }
    }
    __syncthreads();   // erst wenn alle aus diesem Puffer gelesen haben, darf er neu gefuellt werden
  }
#if AUSG
  u16* ausp = (u16*)(sm_roh + ZSB + R * sizeof(Stufe));   // [Zeile im Block][NW*64]
#endif
  #pragma unroll
  for (int h = 0; h < MB / 8; h++) {
    if (!halb[h]) continue;
    #pragma unroll
    for (int c = 0; c < 2; c++) {
      const int tok = h * 8 + 2 * t + c;
#if !AUSG
      const int id = zs[tok];
      if (id < 0) continue;
#endif
      #pragma unroll
      for (int qq = 0; qq < QW; qq++)
        #pragma unroll
        for (int i = 0; i < 2; i++) {
          u32 o;
          asm("cvt.rn.bf16.f32 %%0,%%1;" : "=h"(*(u16*)&o) : "f"(acc[h][qq][2 * i + c]));
#if AUSG
          ausp[tok * (NW * 64) + Tl * 64 + (q0 + qq) * 16 + r + 8 * i] = *(u16*)&o;
#else
          aus[(size_t)id * N + T0 * 64 + Tl * 64 + (q0 + qq) * 16 + r + 8 * i] = *(u16*)&o;
#endif
        }
    }
  }
#if AUSG
  __syncthreads();
  for (int c = th; c < MB * NW * 8; c += NTHR) {   // 16 Byte je Faden; ein Warp schreibt zusammenhaengend
    const int tok = c / (NW * 8), ch = c %% (NW * 8), id = zs[tok];
    if (id >= 0) *(uint4*)(aus + (size_t)id * N + T0 * 64 + ch * 8) = *(const uint4*)(ausp + tok * (NW * 64) + ch * 8);
  }
#endif
}
"""


def bedarf_r(MB, V, NW, R, AUSG):
    """Bytes im gemeinsamen Speicher, die die Ring-Fassung braucht."""
    return (MB * 4 + 15) // 16 * 16 + R * (MB * V * 32 + V * 16 * NW * 32 + V * NW * 32) + (MB * NW * 128 if AUSG else 0)


def quelltext_r(K, N, MB, V, NW, QW, R, AUSG):
    assert MB % 8 == 0 and V % 2 == 0 and (K // 16) % V == 0 and QW in (2, 4) and (N // 64) % NW == 0 and 32 * NW * (4 // QW) <= 1024 and R >= 2
    return CODE_R % dict(K=K, N=N, MB=MB, V=V, NW=NW, QW=QW, R=R, RM1=R - 1, AUSG=int(AUSG))


def quelltext(K, N, MB, V, NW, QW, MASKE):
    assert MB % 8 == 0 and V % 2 == 0 and (K // 16) % (2 * V) == 0 and QW in (2, 4) and (N // 64) % NW == 0
    return CODE % dict(K=K, N=N, MB=MB, V=V, NW=NW, QW=QW, MASKE=int(MASKE))


class _Dicht(ns.KernelRuntime):
    disable_fast_math = True

    def __init__(self, K, N, MB, V, NW, QW, MASKE):
        if self.inited:
            return
        self.p = (K, N, MB, V, NW, QW, MASKE)
        self.__post_init__()

    def init_kernel(self):
        from humming.jit.compiler import NVRTCCompiler

        datei = NVRTCCompiler.compile(quelltext(*self.p), sm_version=self.sm_version_str, kernel_expr=None, disable_fast_math=True)
        r, m = ns.cbd.cuModuleLoad(datei.encode()); assert r == 0, repr(r)
        r, self.f = ns.cbd.cuModuleGetFunction(m, b"dicht"); assert r == 0, repr(r)
        self.register = ns.cbd.cuFuncGetAttribute(ns.cbd.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, self.f)[1]
        self.auslagerung = ns.cbd.cuFuncGetAttribute(ns.cbd.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, self.f)[1]


def dicht(x, W, S, ids, ex, np, aus, MB=32, V=4, NW=4, QW=4, MASKE=False):
    """ids/ex/np: Bloecke zu MB Zeilen aus moe_align_block_size. Schreibt jede gueltige Zeile von `aus` genau einmal."""
    K, N = W.shape[1], W.shape[2] * 64; k = _Dicht(K, N, MB, V, NW, QW, bool(MASKE)); bl = ids.numel() // MB
    maske = x  # Platzhalter, wird ohne MASKE nicht gelesen
    if MASKE:
        maske = torch.empty(bl * (K // 16), dtype=torch.int16, device=x.device)
        ns._start(ns._Kern(K, N, MB, 8).f["maske"], (bl, 1, 1), (K // 16, 1, 1), (x, ids, np, maske, x.shape[0]))
    ns._start(k.f, (N // 64 // NW, bl, 1), (32 * NW * (4 // QW), 1, 1), (x, W, S, ids, ex, np, maske, aus, x.shape[0]))
    return aus


class _Gestuft(ns.KernelRuntime):
    disable_fast_math = True

    def __init__(self, K, N, MB, V, NW, QW):
        if self.inited:
            return
        self.p = (K, N, MB, V, NW, QW)
        self.__post_init__()

    def init_kernel(self):
        from humming.jit.compiler import NVRTCCompiler

        datei = NVRTCCompiler.compile(quelltext_s(*self.p), sm_version=self.sm_version_str, kernel_expr=None, disable_fast_math=True)
        r, m = ns.cbd.cuModuleLoad(datei.encode()); assert r == 0, repr(r)
        r, self.f = ns.cbd.cuModuleGetFunction(m, b"gestuft"); assert r == 0, repr(r)
        self.register = ns.cbd.cuFuncGetAttribute(ns.cbd.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, self.f)[1]
        self.auslagerung = ns.cbd.cuFuncGetAttribute(ns.cbd.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, self.f)[1]


def gestuft_moeglich(x, W, S):
    """cp.async kopiert 16 Byte am Stueck; alle drei Quellen muessen auf 16 Byte ausgerichtet sein."""
    return x.data_ptr() % 16 == 0 and W.data_ptr() % 16 == 0 and S.data_ptr() % 16 == 0


def gestuft(x, W, S, ids, ex, np, aus, MB=64, V=4, NW=4, QW=4):
    K, N = W.shape[1], W.shape[2] * 64; k = _Gestuft(K, N, MB, V, NW, QW); bl = ids.numel() // MB
    assert gestuft_moeglich(x, W, S), "Quellen nicht auf 16 Byte ausgerichtet"
    ns._start(k.f, (N // 64 // NW, bl, 1), (32 * NW * (4 // QW), 1, 1), (x, W, S, ids, ex, np, aus, x.shape[0]))
    return aus


class _Ring(ns.KernelRuntime):
    disable_fast_math = True

    def __init__(self, K, N, MB, V, NW, QW, R, AUSG):
        if self.inited:
            return
        self.p = (K, N, MB, V, NW, QW, R, AUSG)
        self.__post_init__()

    def init_kernel(self):
        from humming.jit.compiler import NVRTCCompiler

        datei = NVRTCCompiler.compile(quelltext_r(*self.p), sm_version=self.sm_version_str, kernel_expr=None, disable_fast_math=True)
        r, m = ns.cbd.cuModuleLoad(datei.encode()); assert r == 0, repr(r)
        r, self.f = ns.cbd.cuModuleGetFunction(m, b"ring"); assert r == 0, repr(r)
        self.register = ns.cbd.cuFuncGetAttribute(ns.cbd.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, self.f)[1]
        self.auslagerung = ns.cbd.cuFuncGetAttribute(ns.cbd.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, self.f)[1]
        self.smem = 0


_KAP = []


def smem_je_sm():
    """(gemeinsamer Speicher je SM, Hoechstwert je CTA) in Byte."""
    if not _KAP:
        try:
            c = ns.cbd; dev = c.cuCtxGetDevice()[1]; A = c.CUdevice_attribute
            kap = c.cuDeviceGetAttribute(A.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, dev)[1]
            je_cta = c.cuDeviceGetAttribute(A.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev)[1]
            assert kap >= je_cta >= 48 * 1024
        except Exception:
            kap, je_cta = 228 * 1024, 227 * 1024
        _KAP.extend((int(kap), int(je_cta)))
    return _KAP


def smem_fuer(cps, bedarf):
    """Groesse des gemeinsamen Speichers, bei der hoechstens `cps` CTA je SM zugleich laufen (0 = keine Begrenzung)."""
    kap, je_cta = smem_je_sm()
    return bedarf if cps <= 0 else min(max(bedarf, kap // (cps + 1) + 1024), je_cta)


def ring_moeglich(x, W, S, aus):
    """cp.async und die gesammelte Ausgabe arbeiten in 16-Byte-Stuecken; alle vier Zeiger muessen so ausgerichtet sein."""
    return x.data_ptr() % 16 == 0 and W.data_ptr() % 16 == 0 and S.data_ptr() % 16 == 0 and aus.data_ptr() % 16 == 0


def ring(x, W, S, ids, ex, np, aus, MB=64, V=4, NW=4, QW=4, R=5, AUSG=True, smem=0):
    """smem: Groesse des gemeinsamen Speichers je CTA in Byte; groesser als noetig begrenzt, wie viele CTA je SM zugleich laufen."""
    import ctypes

    K, N = W.shape[1], W.shape[2] * 64; k = _Ring(K, N, MB, V, NW, QW, R, bool(AUSG)); bl = ids.numel() // MB
    assert ring_moeglich(x, W, S, aus), "Zeiger nicht auf 16 Byte ausgerichtet"
    smem = max(int(smem), bedarf_r(MB, V, NW, R, AUSG))
    if smem != k.smem:
        r = ns.cbd.cuFuncSetAttribute(k.f, ns.cbd.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
        assert (r[0] if isinstance(r, tuple) else r) == 0, repr(r)
        k.smem = smem
    args = (x, W, S, ids, ex, np, aus, x.shape[0])
    werte = tuple(a.data_ptr() if isinstance(a, torch.Tensor) else a for a in args)
    typen = tuple(ctypes.c_void_p if isinstance(a, torch.Tensor) else ctypes.c_int for a in args)
    r = ns.cbd.cuLaunchKernel(k.f, N // 64 // NW, bl, 1, 32 * NW * (4 // QW), 1, 1, smem, torch.cuda.current_stream().cuda_stream, (werte, typen), 0)
    assert (r[0] if isinstance(r, tuple) else r) == 0, repr(r)
    return aus
