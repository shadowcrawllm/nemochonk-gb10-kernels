"""nullsprung: zweite Expertentabelle (squared_relu -> latent), liest nur Gewichtszeilen, deren Eingang in mindestens einer Zeile des
Expertenblocks ungleich null ist. Eigene Umsetzung (Machbarkeit auf GB10 belegt durch Layr-Labs PR 161, kein Code
uebernommen). Rechnung wie Humming: Gewichte e2m1 x 2^(Skala-127) exakt nach bf16, fp32-Summe in 16er-Gruppen aufsteigend ueber k.

Ablage je Experte: [K][N/64][8] u32. Wort r einer Zeile k, Kachel T: fuer q=0..3 Nibble n=64T+16q+r (Bit 8q) und n=64T+16q+r+8 (Bit 8q+4).
Skalen je Experte: [K/32][N/64][8][8] u8, Byte 2q+h fuer n=64T+16q+r+8h."""
import ctypes
import torch
import cuda.bindings.driver as cbd
from humming.jit.runtime import KernelRuntime

CODE = r"""
#include <cuda_bf16.h>
#define K %(K)d
#define N %(N)d
#define KG (K/16)
#define KS (K/32)
#define NT (N/64)
#define MB %(MB)d
#define V %(V)d   // so viele 16er-Gruppen werden vorausgeladen
typedef unsigned int u32; typedef unsigned short u16; typedef unsigned char u8;

// Maske je Block und 16er-Gruppe: Bit b gesetzt, wenn irgendeine gueltige Zeile bei k=16g+b ungleich null ist
extern "C" __global__ void maske(const u32* __restrict__ x, const int* __restrict__ ids, const int* __restrict__ np, u16* __restrict__ aus, int zeilen) {
  const int b = blockIdx.x;
  if (b * MB >= np[0]) return;
  const int g = threadIdx.x;   // 256 Threads = KG Gruppen (K=4096)
  u32 m = 0;
  #pragma unroll 4
  for (int i = 0; i < MB; i++) {
    const int id = ids[b * MB + i];
    if (id < 0 || id >= zeilen) continue;
    const uint4* p = (const uint4*)(x + (size_t)id * (K / 2) + g * 8);
    const uint4 a = p[0], c = p[1];
    const u32 w[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
    #pragma unroll
    for (int j = 0; j < 8; j++) m |= ((w[j] & 0x7FFFu) ? 1u << (2 * j) : 0u) | ((w[j] & 0x7FFF0000u) ? 2u << (2 * j) : 0u);
  }
  aus[b * KG + g] = (u16)m;
}

__device__ __forceinline__ void mma(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%%0,%%1,%%2,%%3},{%%4,%%5,%%6,%%7},{%%8,%%9},{%%0,%%1,%%2,%%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// Nibble e2m1 (Bits 2..0 Betrag, 3 Vorzeichen) mal 2^(s-127), exakt; Betrag liegt als Gleitkommafeld auf Bit 22..24 (= Wert * 2^-126)
__device__ __forceinline__ u32 wert(u32 nib, float f) {
  float r;
  asm("mul.rn.f32 %%0,%%1,%%2;" : "=f"(r) : "f"(__uint_as_float(((nib & 8u) << 28) | ((nib & 7u) << 22))), "f"(f));
  return __float_as_uint(r) >> 16;
}

extern "C" __global__ void rechne(const u32* __restrict__ x, const u32* __restrict__ w, const u8* __restrict__ sk, const int* __restrict__ ids,
                                  const int* __restrict__ ex, const int* __restrict__ np, const u16* __restrict__ mk, u16* __restrict__ aus, int zeilen) {
  const int b = blockIdx.y, T = blockIdx.x;
  if (b * MB >= np[0]) return;
  const int e = ex[b];
  if (e < 0) return;
  const int L = threadIdx.x, r = L >> 2, t = L & 3;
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
  const u16* M = mk + b * KG;
  float acc[MB / 8][4][4];
  #pragma unroll
  for (int h = 0; h < MB / 8; h++)
    #pragma unroll
    for (int q = 0; q < 4; q++)
      #pragma unroll
      for (int i = 0; i < 4; i++) acc[h][q][i] = 0.f;

  u32 ww[2][V][4], bb[2][V][MB / 8][2]; uint2 ss[2][V / 2];
  auto lade = [&](int s, int g0) {
    #pragma unroll
    for (int j = 0; j < V; j++) {
      const int g = g0 + j; const u32 m = M[g];
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        const int k = 2 * t + (i & 1) + (i >> 1) * 8;
        ww[s][j][i] = 0;
        if ((m >> k) & 1) ww[s][j][i] = W[(size_t)(g * 16 + k) * NT * 8];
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
        for (int q = 0; q < 4; q++) {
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
            if (h == 0 || halb[h]) mma(acc[h][q], a[0], a[1], a[2], a[3], bb[s][j][h][0], bb[s][j][h][1]);
        }
      }
    }
  }
  // Ausgabe: Spalte c des MMA = Zeile (Token) c des Blocks
  #pragma unroll
  for (int h = 0; h < MB / 8; h++) {
    if (!halb[h]) continue;
    #pragma unroll
    for (int c = 0; c < 2; c++) {
      const int id = ids[b * MB + h * 8 + 2 * t + c];
      if (id < 0 || id >= zeilen) continue;
      #pragma unroll
      for (int q = 0; q < 4; q++)
        #pragma unroll
        for (int i = 0; i < 2; i++) {
          u32 o;
          asm("cvt.rn.bf16.f32 %%0,%%1;" : "=h"(*(u16*)&o) : "f"(acc[h][q][2 * i + c]));
          aus[(size_t)id * N + T * 64 + q * 16 + r + 8 * i] = *(u16*)&o;
        }
    }
  }
}
"""


class _Kern(KernelRuntime):
    disable_fast_math = True

    def __init__(self, K, N, MB, V):
        if self.inited:
            return
        self.K, self.N, self.MB, self.V = K, N, MB, V
        self.__post_init__()

    def init_kernel(self):
        from humming.jit.compiler import NVRTCCompiler

        self.kernel_filename = NVRTCCompiler.compile(CODE % dict(K=self.K, N=self.N, MB=self.MB, V=self.V), sm_version=self.sm_version_str, kernel_expr=None, disable_fast_math=True)
        r, m = cbd.cuModuleLoad(self.kernel_filename.encode()); assert r == 0, repr(r)
        self.f = {}
        for n in ("maske", "rechne"):
            r, f = cbd.cuModuleGetFunction(m, n.encode()); assert r == 0, (n, repr(r)); self.f[n] = f
            for a in ("NUM_REGS", "LOCAL_SIZE_BYTES"):
                self.f[n + a] = cbd.cuFuncGetAttribute(getattr(cbd.CUfunction_attribute, "CU_FUNC_ATTRIBUTE_" + a), f)[1]


def _start(f, grid, block, args):
    werte = tuple(a.data_ptr() if isinstance(a, torch.Tensor) else a for a in args)
    typen = tuple(ctypes.c_void_p if isinstance(a, torch.Tensor) else ctypes.c_int for a in args)
    r = cbd.cuLaunchKernel(f, *grid, *block, 0, torch.cuda.current_stream().cuda_stream, (werte, typen), 0)
    assert (r[0] if isinstance(r, tuple) else r) == 0, repr(r)


def ablegen(gewicht, skala):
    """[E,N,K/2] u8 (niedriges Nibble = gerades k) und [E,N,K/32] u8 -> neue Ablage. Je Experte, damit der Speicher klein bleibt."""
    E, N, K = gewicht.shape[0], gewicht.shape[1], gewicht.shape[2] * 2
    W = torch.empty(E, K, N // 64, 8, dtype=torch.int32, device=gewicht.device); S = torch.empty(E, K // 32, N // 64, 8, 8, dtype=torch.uint8, device=gewicht.device)
    sch = torch.tensor([8 * q + 4 * h for q in range(4) for h in range(2)], device=gewicht.device)
    for e in range(E):
        g = gewicht[e]; c = torch.stack((g & 15, g >> 4), -1).view(N, K).long()            # [n,k]
        c = c.view(N // 64, 4, 2, 8, K).permute(4, 0, 3, 1, 2).reshape(K, N // 64, 8, 8)     # [k,T,r,(q,h)]
        v = (c << sch).sum(-1); W[e] = torch.where(v >= 2**31, v - 2**32, v).int()
        S[e] = skala[e].view(N // 64, 4, 2, 8, K // 32).permute(4, 0, 3, 1, 2).reshape(K // 32, N // 64, 8, 8)
    return W, S


def nullsprung(x, W, S, ids, ex, np, aus, maske=None, V=8, MB=16):
    K, N = W.shape[1], W.shape[2] * 64; k = _Kern(K, N, MB, V); bl = ids.numel() // MB
    if maske is None:
        maske = torch.empty(bl * (K // 16), dtype=torch.int16, device=x.device)
    _start(k.f["maske"], (bl, 1, 1), (K // 16, 1, 1), (x, ids, np, maske, x.shape[0]))
    _start(k.f["rechne"], (N // 64, bl, 1), (32, 1, 1), (x, W, S, ids, ex, np, maske, aus, x.shape[0]))
    return aus
