// Bewertung aller Schluessel fuer Mistrals Lesekopf (4 Koepfe zu 128, FP8 e4m3) beim Einlesen. Der Rechenteil ist immer derselbe,
// AUSGABE bestimmt, was abgelegt wird: 0 = Tabelle und Hoechstwerte (Fassung A), 1 = Tabelle einer gleichmaessigen Stichprobe der
// Schluessel, 2 = nur Werte ab der Schwelle der Zeile, mit ihrer Stelle (1 und 2 zusammen: Fassung B, siehe treffer.cu).
// Ergebnis wie sm120_fp8_mqa_logits (DeepGEMM) mit auf 16 oder 32 aufgefuellten Koepfen:
//   Wert(z, p) = Skala[p] * Summe ueber h von max(0, Abfrage[z,h] . Schluessel[p]) * Gewicht[z,h]
// Unterschiede: keine Nullkoepfe (zwei Abfragen teilen sich eine Matrixeinheit), 64 statt 4 oder 8 Abfragen je Kachel, Schluessel bleiben
// in Registern, Laden mit cp.async statt TMA.
#ifndef AUSGABE
#define AUSGABE 0
#endif
#define Q 64          // Abfragen je Kachel
#define KB 128        // Schluessel je Stufe, 16 je Warp
#define FAEDEN 256
#define STUFEN 3
#define JE 4          // Matrixeinheiten (je zwei Abfragen), die ein Warp verschraenkt rechnet
#ifndef SUMME
#define SUMME 0       // Rundung im Kopfpaar: 0 = fma(r0,w0, r1*w1), 1 = fma(r1,w1, r0*w0), 2 = beide Produkte einzeln gerundet
#endif
typedef unsigned int u32;
typedef unsigned char u8;
#define UNENDLICH __int_as_float(0x7f800000)

struct Stufe { u8 k[KB][128]; float s[KB]; };                            // 16.896 B
struct Lage {
  u8 q[Q * 4][128];
  float gew[Q][4];
  int von[Q], bis[Q];
  float schw[Q];  // nur AUSGABE 2: Schwelle je Zeile
  int anz[Q];     // nur AUSGABE 2: Treffer je Zeile
};  // 34.816 B
extern __shared__ __align__(128) u8 roh[];                               // Lage, dann STUFEN x Stufe

// m16n8k32: 16 Schluessel x 8 Koepfe (zwei Abfragen) x 32 Werte. Faden l haelt Zeile l/4 und l/4+8, Spalten 2*(l%4) und +1
__device__ __forceinline__ void mma(float (&d)[4], const u32 (&a)[4], const u32 (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void lade4(u32 (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3},[%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "l"(__cvta_generic_to_shared(p)) : "memory");
}
__device__ __forceinline__ void lade2(u32 (&r)[2], const void* p) {
  asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1},[%2];" : "=r"(r[0]), "=r"(r[1]) : "l"(__cvta_generic_to_shared(p)) : "memory");
}
__device__ __forceinline__ void kopie16(void* ziel, const void* quelle) {
  asm volatile("cp.async.cg.shared.global [%0],[%1],16;" :: "r"((u32)__cvta_generic_to_shared(ziel)), "l"(quelle) : "memory");
}
__device__ __forceinline__ void kopie4(void* ziel, const void* quelle) {
  asm volatile("cp.async.ca.shared.global [%0],[%1],4;" :: "r"((u32)__cvta_generic_to_shared(ziel)), "l"(quelle) : "memory");
}
// Ein Kopfpaar. Die fuehrende 0 macht aus -0 eine +0, wie beim Aufsummieren mit Nullkoepfen
__device__ __forceinline__ float paar(float d0, float d1, float2 w) {
  const float r0 = fmaxf(d0, 0.f), r1 = fmaxf(d1, 0.f);
#if SUMME == 0
  return __fadd_rn(0.f, __fmaf_rn(r0, w.x, __fmul_rn(r1, w.y)));
#elif SUMME == 1
  return __fadd_rn(0.f, __fmaf_rn(r1, w.y, __fmul_rn(r0, w.x)));
#else
  return __fadd_rn(0.f, __fadd_rn(__fmul_rn(r0, w.x), __fmul_rn(r1, w.y)));
#endif
}

// q [zeilen,koepfe,128] e4m3 und gew [zeilen,koepfe]: nur die ersten 4 Koepfe zaehlen, der Rest ist Auffuellung (koepfe durch 4 teilbar).
// k [schluessel,128] e4m3, ks [schluessel], von/bis [zeilen]: sichtbare Schluessel [von, bis).
// Gitter: Kacheln zu Q Zeilen x Abschnitte der Schluessel (nur AUSGABE 0, sonst ein Abschnitt).
// AUSGABE 0: tab [zeilen, breite], Spalte 0 ist Schluessel `von`, Spalten ab bis-von bleiben unberuehrt. hoch [zeilen, hbreite] je 16
//            Schluessel ab `von` der Hoechstwert. Beide duerfen 0 sein (dann nicht schreiben).
// AUSGABE 1: tab [zeilen, breite] mit breite = Groesse der Stichprobe (Vielfaches von KB), nicht sichtbare Schluessel -unendlich.
// AUSGABE 2: tab [zeilen, breite] Werte und stelle [zeilen, breite] Schluessel ab `von`, je Zeile anzahl Treffer, -1 bei Ueberlauf.
extern "C" __global__ void bewertung(const u8* __restrict__ q, const float* __restrict__ gew, const u8* __restrict__ k, const float* __restrict__ ks,
                                     const int* __restrict__ von, const int* __restrict__ bis, float* __restrict__ tab, float* __restrict__ hoch,
                                     const float* __restrict__ schw, int* __restrict__ stelle, int* __restrict__ anzahl,
                                     int zeilen, int schluessel, int koepfe, int breite, int hbreite) {
  Lage& lage = *(Lage*)roh;
  Stufe* stufe = (Stufe*)(roh + sizeof(Lage));
  const int th = threadIdx.x, wp = th >> 5, L = th & 31, g = L >> 2, t = L & 3;
  const int z0 = blockIdx.x * Q, nq = min(Q, zeilen - z0);
  if (nq <= 0) return;

  // Abfragen, Gewichte und Bereiche. 16-Byte-Stuecke je Zeile vertauscht, damit ldmatrix keine Speicherbank doppelt trifft
  for (int c = th; c < nq * 32; c += FAEDEN) {
    const int r = c >> 3;
    *(uint4*)&lage.q[r][((c ^ r) & 7) * 16] = *(const uint4*)(q + ((size_t)(z0 + (r >> 2)) * koepfe + (r & 3)) * 128 + (c & 7) * 16);
  }
  if (th < Q) {
    const bool da = th < nq;
    lage.von[th] = da ? min(max(von[z0 + th], 0), schluessel) : 0;
    lage.bis[th] = da ? min(bis[z0 + th], schluessel) : 0;
    if (da) *(float4*)lage.gew[th] = *(const float4*)(gew + (size_t)(z0 + th) * koepfe);
#if AUSGABE == 2
    lage.schw[th] = da ? schw[z0 + th] : 0.f;
    lage.anz[th] = 0;
#endif
  }
  __syncthreads();
  int ab = schluessel, ende = 0;
  for (int i = 0; i < nq; i++)
    if (lage.von[i] < lage.bis[i]) { ab = min(ab, lage.von[i]); ende = max(ende, lage.bis[i]); }
#if AUSGABE == 2
  if (ab >= ende && th < nq) anzahl[z0 + th] = 0;
#endif
  if (ab >= ende) return;
#if AUSGABE == 1
  const int ns = breite / KB;
  auto ort = [&](int j) { return ab + (int)((long long)j * (ende - ab) / breite); };  // Schluessel auf Platz j
#else
  const int alle = (ende - ab + KB - 1) / KB, je = (alle + gridDim.y - 1) / gridDim.y, s0 = blockIdx.y * je, ns = min(je, alle - s0);
  if (ns <= 0) return;
  const int basis = ab + s0 * KB;
  auto ort = [&](int j) { return basis + j; };
#endif

  auto hole = [&](int s) {
    Stufe& z = stufe[s % STUFEN];
    for (int c = th; c < KB * 8; c += FAEDEN) {
      const int i = c >> 3, p = ort(s * KB + i);
      if (p < ende) kopie16(&z.k[i][((c ^ i) & 7) * 16], k + (size_t)p * 128 + (c & 7) * 16);
    }
    if (th < KB && ort(s * KB + th) < ende) kopie4(&z.s[th], ks + ort(s * KB + th));
  };
  const u8* qadr[4];
  #pragma unroll
  for (int j = 0; j < 4; j++) qadr[j] = &lage.q[L & 7][((((L >> 3) & 1) + 2 * j) ^ (L & 7)) * 16];
  const int kz = wp * 16 + (L & 7) + ((L >> 3) & 1) * 8, einheiten = (nq + 1) / 2;

  #pragma unroll 1
  for (int s = 0; s < STUFEN - 1; s++) { if (s < ns) hole(s); asm volatile("cp.async.commit_group;" ::: "memory"); }
  #pragma unroll 1
  for (int s = 0; s < ns; s++) {
    if (s + STUFEN - 1 < ns) hole(s + STUFEN - 1);
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 2;" ::: "memory");  // STUFEN - 1
    __syncthreads();
    const Stufe& d = stufe[s % STUFEN];
    u32 a[4][4];
    #pragma unroll
    for (int j = 0; j < 4; j++) lade4(a[j], &d.k[kz][(((L >> 4) + 2 * j) ^ (L & 7)) * 16]);
    const float skala0 = d.s[wp * 16 + g], skala1 = d.s[wp * 16 + g + 8];
    const int j0 = s * KB + wp * 16, pa = ort(j0 + g), pb = ort(j0 + g + 8);  // die beiden Schluessel dieses Fadens

    #pragma unroll 1
    for (int e = 0; e < einheiten; e += JE) {
      float sum[JE][4];
      #pragma unroll
      for (int u = 0; u < JE; u++)
        #pragma unroll
        for (int i = 0; i < 4; i++) sum[u][i] = 0.f;
      #pragma unroll
      for (int j = 0; j < 4; j++)
        #pragma unroll
        for (int u = 0; u < JE; u++) {
          u32 b[2];
          lade2(b, qadr[j] + (e + u) * 1024);
          mma(sum[u], a[j], b);
        }
      #pragma unroll
      for (int u = 0; u < JE; u++) {
        const int i = 2 * (e + u) + (t >> 1);  // Abfrage in der Kachel: Faeden t = 0,1 die erste, t = 2,3 die zweite der Einheit
        const float2 w = *(const float2*)&lage.gew[i][(t & 1) * 2];
        float v0 = __fmul_rn(paar(sum[u][0], sum[u][1], w), skala0), v1 = __fmul_rn(paar(sum[u][2], sum[u][3], w), skala1);
        v0 = __fadd_rn(v0, __shfl_xor_sync(0xFFFFFFFFu, v0, 1));
        v1 = __fadd_rn(v1, __shfl_xor_sync(0xFFFFFFFFu, v1, 1));
        const int lo = lage.von[i], hi = lage.bis[i];  // fehlende Zeilen: 0, 0
        const bool g0 = pa >= lo && pa < hi, g1 = pb >= lo && pb < hi;
#if AUSGABE == 0
        float* zeile = tab + (size_t)(z0 + i) * breite - lo;
        if (tab && !(t & 1)) {
          if (g0) zeile[pa] = v0;
          if (g1) zeile[pb] = v1;
        }
        if (hoch) {
          float m = fmaxf(g0 ? v0 : -UNENDLICH, g1 ? v1 : -UNENDLICH);
          #pragma unroll
          for (int x = 4; x < 32; x *= 2) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, x));
          const int p0 = ort(j0), f = max(p0, lo), l = min(p0 + 16, hi) - 1;  // erster und letzter gueltiger Schluessel
          if (L == (t & 2) && f <= l) {
            float* h = hoch + (size_t)(z0 + i) * hbreite;
            if (((p0 - lo) & 15) == 0) {
              h[(p0 - lo) >> 4] = m;
            } else {  // zwei Anfragen in einer Kachel, Gruppen liegen schief: nichts ausschliessen, die Auswahl liest dann alles
              h[(f - lo) >> 4] = UNENDLICH;
              h[(l - lo) >> 4] = UNENDLICH;
            }
          }
        }
#elif AUSGABE == 1
        if (!(t & 1) && i < nq) {
          float* zeile = tab + (size_t)(z0 + i) * breite + j0 + g;
          zeile[0] = g0 ? v0 : -UNENDLICH;
          zeile[8] = g1 ? v1 : -UNENDLICH;
        }
#else
        const float s = lage.schw[i];
        const bool h0 = !(t & 1) && g0 && v0 >= s, h1 = !(t & 1) && g1 && v1 >= s;
        const u32 m0 = __ballot_sync(0xFFFFFFFFu, h0), m1 = __ballot_sync(0xFFFFFFFFu, h1);
        if (m0 | m1) {  // fuer den ganzen Warp gleich
          const u32 meine = 0x11111111u << (t & 2), vor = (1u << L) - 1u;  // Faeden derselben Abfrage, Faeden vor diesem
          const int n0 = __popc(m0 & meine), n = n0 + __popc(m1 & meine);
          int platz = 0;
          if (L == (t & 2) && n) platz = atomicAdd(&lage.anz[i], n);
          platz = __shfl_sync(0xFFFFFFFFu, platz, t & 2);
          const size_t z = (size_t)(z0 + i) * breite;
          const int a0 = platz + __popc(m0 & meine & vor), a1 = platz + n0 + __popc(m1 & meine & vor);
          if (h0 && a0 < breite) { tab[z + a0] = v0; stelle[z + a0] = pa - lo; }
          if (h1 && a1 < breite) { tab[z + a1] = v1; stelle[z + a1] = pb - lo; }
        }
#endif
      }
    }
    __syncthreads();  // erst wenn alle fertig gelesen haben, wird die Stufe neu gefuellt
  }
#if AUSGABE == 2
  if (th < nq) anzahl[z0 + th] = lage.anz[th] > breite ? -1 : lage.anz[th];
#endif
}
