// Fassung B, Hilfskerne: Schwelle je Zeile aus der Stichprobe und Umrechnen der Auswahl auf Schluessel. Wird hinter auswahl.cu uebersetzt
// (Fach, nullen, schwelle kommen von dort). Ablauf: bewertung.cu mit AUSGABE 1 -> grenze -> bewertung.cu mit AUSGABE 2 -> auswahl -> zuordnen.

// probe [Zeilen, proben] fp32 (proben durch 4 teilbar), schw [Zeilen]: untere Kante des Fachs, in dem der r-te Wert der Stichprobe liegt.
// Die Schwelle bestimmt nur das Tempo: zuordnen prueft, ob genug Treffer da sind.
extern "C" __global__ void grenze(const float* __restrict__ probe, float* __restrict__ schw, int proben, int r) {
  const float4* a = (const float4*)(probe + (size_t)blockIdx.x * proben);
  nullen();
  __syncthreads();
  for (int j = threadIdx.x; j < proben / 4; j += FAEDEN) {
    const float4 w = a[j];
    atomicAdd(&s.haeufig[fach(w.x)], 1u);
    atomicAdd(&s.haeufig[fach(w.y)], 1u);
    atomicAdd(&s.haeufig[fach(w.z)], 1u);
    atomicAdd(&s.haeufig[fach(w.w)], 1u);
  }
  schwelle(min(r, proben));
  if (threadIdx.x) return;
  float kante = __int_as_float(0xff800000);  // -unendlich, falls die Stichprobe zu wenige sichtbare Schluessel hat
  const u32 b = sFach;
  if (b < 2016) {  // ab 2016 liegt -unendlich
    const u32 o = (b << 5) | 31u;
    const u16 h = (u16)(b < 1024 ? (~o & 0x7fffu) : o);
    asm("cvt.f32.f16 %0,%1;" : "=f"(kante) : "h"(h));
  }
  schw[blockIdx.x] = kante;
}

// pos [Zeilen, K]: Auswahl als Plaetze in stelle [Zeilen, kap]. ziel [Zeilen, zbreite]: Schluessel ab `von`, -1 fuer fehlende.
// Alle Werte ab der Schwelle wurden abgelegt. Sind es mindestens K (oder alle sichtbaren Schluessel), liegen die besten K darunter.
// Sonst, und bei Ueberlauf (anzahl -1), kommt die Zeile auf die Liste: verfehlt[0] = Anzahl, danach die Zeilennummern.
extern "C" __global__ void zuordnen(const int* __restrict__ pos, const int* __restrict__ stelle, const int* __restrict__ anzahl,
                                    const int* __restrict__ von, const int* __restrict__ bis, int* __restrict__ ziel, int* __restrict__ verfehlt,
                                    int kap, int zbreite) {
  const int z = blockIdx.x, t = threadIdx.x, n = anzahl[z];
  if (n < min(K, max(0, bis[z] - von[z]))) {
    if (t == 0) verfehlt[1 + atomicAdd(verfehlt, 1)] = z;
    return;
  }
  for (int j = t; j < K; j += FAEDEN) {
    const int p = pos[(size_t)z * K + j];
    ziel[(size_t)z * zbreite + j] = p < 0 ? -1 : stelle[(size_t)z * kap + p];
  }
}
