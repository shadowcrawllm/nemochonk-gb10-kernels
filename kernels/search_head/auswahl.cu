// Auswahl der besten K Schluessel je Zeile der Bewertungstabelle (Mistral-Lesekopf, Einlesen).
// Ergebnis wie vllm::topKPerRowPrefill (csrc/attention/dsa/topk/top_k_per_row.cu): dieselben Werte, Reihenfolge beliebig,
// bei Gleichstand am letzten Platz eine beliebige der gleich guten Stellen. Der heutige Kern liest jede Zeile mindestens
// zweimal ganz. Hier merkt sich der erste Durchgang je Gruppe von GR Schluesseln das beste Fach, alle weiteren lesen nur
// Gruppen, die etwas beitragen koennen. Liefert der Bewertungskern die Hoechstwerte mit (`hoch`), entfaellt auch der erste.
//
// Fach = obere 11 Bit der halben Genauigkeit, 0 = groesster Wert (wie extractBinIdx<0>). Die Umwandlung ist monoton,
// deshalb steht jeder Wert aus einem Fach <= T in einer Gruppe, deren bestes Fach <= T ist.
#define K 2048        // so viele werden ausgewaehlt
#define FAEDEN 512
#define FAECHER 2048
#define KAP 2048      // so viele Werte des Grenzfachs passen in den gemeinsamen Speicher
// GR (Schluessel je Gruppe, 16 oder 32) setzt der Aufrufer
#define JE (GR / 16)  // Hoechstwerte (je 16 Schluessel) je Gruppe
typedef unsigned int u32;
typedef unsigned short u16;

__shared__ union {
  u32 haeufig[FAECHER];
  struct { int stelle[KAP]; float wert[KAP]; } kand;
} s;
__shared__ int aus[K];
__shared__ u32 warpsumme[FAEDEN / 32];
__shared__ int sFach, sDavor, sDrin, nAus, nKand;
extern __shared__ u16 gfach[];  // bestes Fach je Gruppe

__device__ __forceinline__ u32 fach(float x) {
  u16 h;
  asm("cvt.rn.f16.f32 %0,%1;" : "=h"(h) : "f"(x));
  const u32 b = h;
  return ((b & 0x8000u) ? b : (~b & 0x7fffu)) >> 5;
}

// Ordnung ueber alle 32 Bit, kleiner = groesserer Wert
__device__ __forceinline__ u32 rang(float x) {
  const u32 b = __float_as_uint(x);
  return (b & 0x80000000u) ? b : (~b & 0x7fffffffu);
}

__device__ __forceinline__ void nullen() {
  #pragma unroll
  for (int q = 0; q < FAECHER / FAEDEN; q++) s.haeufig[threadIdx.x * (FAECHER / FAEDEN) + q] = 0;
}

// Sucht das Fach, in dem der r-te Wert liegt: sFach, davor liegen sDavor Werte (< r), im Fach selbst sDrin.
// Vorher und nachher sind alle Faeden synchron.
__device__ __forceinline__ void schwelle(u32 r) {
  const int t = threadIdx.x, w = t >> 5, l = t & 31, JF = FAECHER / FAEDEN;
  u32 h[JF], summe = 0;
  __syncthreads();
  #pragma unroll
  for (int q = 0; q < JF; q++) { h[q] = s.haeufig[t * JF + q]; summe += h[q]; }
  u32 bis = summe;
  #pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    const u32 u = __shfl_up_sync(0xFFFFFFFFu, bis, d);
    if (l >= d) bis += u;
  }
  if (l == 31) warpsumme[w] = bis;
  __syncthreads();
  u32 c = bis - summe;
  for (int j = 0; j < w; j++) c += warpsumme[j];
  #pragma unroll
  for (int q = 0; q < JF; q++) {
    if (c < r && c + h[q] >= r) { sFach = t * JF + q; sDavor = (int)c; sDrin = (int)h[q]; }
    c += h[q];
  }
  __syncthreads();
}

// tab [Zeilen, breite] fp32; hoch [Zeilen, hbreite] fp32 je 16 Schluessel ab Zeilenanfang oder 0; enden [Zeilen];
// ziel [Zeilen, zbreite], beschrieben werden die ersten K Spalten, -1 fuer fehlende Schluessel.
extern "C" __global__ void auswahl(const float* __restrict__ tab, const float* __restrict__ hoch, const int* __restrict__ enden,
                                   int* __restrict__ ziel, int breite, int hbreite, int zbreite) {
  const int zeile = blockIdx.x, t = threadIdx.x, ende = enden[zeile];
  int* z = ziel + (size_t)zeile * zbreite;
  if (ende <= K) {
    for (int i = t; i < K; i += FAEDEN) z[i] = i < ende ? i : -1;
    return;
  }
  // Auf 16 Byte abgerundeter Zeilenanfang: die ersten `ab` Werte gehoeren noch nicht zur Zeile
  const float* roh = tab + (size_t)zeile * breite;
  const int ab = (int)(((size_t)roh & 15) >> 2), bis = ende + ab, nG = (bis + GR - 1) / GR;
  const float4* a = (const float4*)(roh - ab);

  // Ruft f(Gruppe, Wert, Stelle) fuer jeden gueltigen Schluessel der Gruppe auf
  auto gruppe = [&](int g, auto f) {
    float4 w[GR / 4];
    #pragma unroll
    for (int v = 0; v < GR / 4; v++) {
      const int j = g * (GR / 4) + v;
      w[v] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (4 * j < bis) w[v] = a[j];
    }
    #pragma unroll
    for (int v = 0; v < GR / 4; v++) {
      const float x[4] = {w[v].x, w[v].y, w[v].z, w[v].w};
      #pragma unroll
      for (int q = 0; q < 4; q++) {
        const int i = g * GR + 4 * v + q;
        if (i >= ab && i < bis) f(x[q], i - ab);
      }
    }
  };
  // Dasselbe fuer alle Gruppen, deren bestes Fach hoechstens `tor` ist
  auto lauf = [&](u32 tor, auto f) {
    for (int g = t; g < nG; g += FAEDEN)
      if (gfach[g] <= tor) gruppe(g, f);
  };
  auto zaehlen = [&](float x, int) { atomicAdd(&s.haeufig[fach(x)], 1u); };

  if (t == 0) nAus = nKand = 0;
  nullen();
  __syncthreads();
  if (hoch) {  // setzt ab == 0 voraus (prueft der Aufrufer)
    const float4* h = (const float4*)(hoch + (size_t)zeile * hbreite);
    const int nH = (ende + 15) / 16;
    for (int j = t; 4 * j < nH; j += FAEDEN) {
      const float4 w = h[j];
      const u32 b[4] = {fach(w.x), fach(w.y), fach(w.z), fach(w.w)};
      #pragma unroll
      for (int q = 0; q < 4; q += JE) {
        if (4 * j + q >= nH) break;
        u32 m = b[q];
        if (JE == 2 && 4 * j + q + 1 < nH) m = min(m, b[q | 1]);
        gfach[(4 * j + q) / JE] = (u16)m;
        atomicAdd(&s.haeufig[m], 1u);
      }
    }
    // Die K besten Gruppen enthalten mindestens K Werte: Was schlechter ist als ihr letztes Fach, scheidet aus
    u32 tor = FAECHER - 1;
    if (nG > K) { schwelle(K); tor = sFach; }
    __syncthreads();
    nullen();
    __syncthreads();
    lauf(tor, zaehlen);
  } else {
    for (int g = t; g < nG; g += FAEDEN) {
      u32 bestes = FAECHER;
      gruppe(g, [&](float x, int) {
        const u32 b = fach(x);
        atomicAdd(&s.haeufig[b], 1u);
        bestes = min(bestes, b);
      });
      gfach[g] = (u16)bestes;
    }
  }

  schwelle(K);
  const u32 T = sFach;
  const int davor = sDavor, drin = sDrin;
  int noch = K - davor;  // so viele kommen aus dem Grenzfach
  if (drin <= KAP) {
    lauf(T, [&](float x, int i) {
      const u32 b = fach(x);
      if (b < T) {
        aus[atomicAdd(&nAus, 1)] = i;
      } else if (b == T) {
        const int p = atomicAdd(&nKand, 1);
        s.kand.stelle[p] = i;
        s.kand.wert[p] = x;
      }
    });
    __syncthreads();
    for (int p = t; p < drin; p += FAEDEN) {
      const u32 r = rang(s.kand.wert[p]);
      int besser = 0;
      for (int q = 0; q < drin; q++) {
        const u32 o = rang(s.kand.wert[q]);
        besser += o < r || (o == r && q < p);
      }
      if (besser < noch) aus[davor + besser] = s.kand.stelle[p];
    }
  } else {
    // Zu viele Werte im Grenzfach (viele Gleichstaende oder winzige Werte): Schwelle auf alle 32 Bit genau bestimmen
    u32 muster = 0, maske = 0;
    for (int schritt = 0; schritt < 3; schritt++) {
      const int schub = schritt == 0 ? 21 : schritt == 1 ? 10 : 0;
      const u32 breit = schritt == 2 ? 0x3FFu : 0x7FFu;
      nullen();
      __syncthreads();
      lauf(T, [&](float x, int) {
        const u32 r = rang(x);
        if (fach(x) == T && (r & maske) == muster) atomicAdd(&s.haeufig[(r >> schub) & breit], 1u);
      });
      schwelle(noch);
      noch -= sDavor;
      muster |= (u32)sFach << schub;
      maske |= breit << schub;
      __syncthreads();
    }
    // muster ist jetzt der Rang des letzten Platzes, `noch` Werte mit genau diesem Rang passen hinein
    lauf(T, [&](float x, int i) {
      const u32 b = fach(x), r = rang(x);
      if (b > T || (b == T && r > muster)) return;
      if (b == T && r == muster && (*(volatile int*)&nKand >= noch || atomicAdd(&nKand, 1) >= noch)) return;
      aus[atomicAdd(&nAus, 1)] = i;
    });
  }
  __syncthreads();
  for (int i = t; i < K; i += FAEDEN) z[i] = aus[i];
}
