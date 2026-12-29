// Ausgabe-Sieb, entworfen an echten Endvektoren. Im Einsatz seit 29.12.2026 mit GX_K=32, GX_M=1536.
//
// WAS DIE DRITTE UND VIERTE FASSUNG AN ECHTEN VEKTOREN GEBREMST HAT: Ihre untere Schranke fuer den Sieger war selbst nur geschaetzt (Schaetzung minus 5
//   Streuungen), die Anwaerter zaehlten mit plus 5 Streuungen. Diese doppelte Marge liess je Zeile rund 40.000 Tokens uebrig.
// ABLAUF HIER, nichts kann ueberlaufen:
//   haupt, rest    Anteil des Endvektors in K festen Hauptrichtungen und der Rest ohne sie (nur wenn GX_K > 0)
//   vorbereiten    Rest drehen, auf 8 Bit runden, Zustand der Zeile; der Entwurf wird genau gelesen
//   grob           alle Tokens: K Richtungen in 4 Bit, vom gedrehten Rest M Vorzeichen. Je Token und Zeile die obere Schranke
//                  o = Schaetzung + k Streuungen + Rauschen; das Groesste je 64 Tokens kommt in "gkey", die Werte selbst in "o" (nur wo es sich lohnt)
//   spitze         die 64 besten Gruppen: ihr bestes Token GENAU lesen -> genaue untere Schranke des Siegers
//   kandidaten     was darueber liegt: erst alle 3.072 Vorzeichen (nur wenn GX_M < 3072), dann genau mit den Originalgewichten
// SCHLECHTESTER FALL: Bleibt alles uebrig, liest "kandidaten" je Token hoechstens einen Satz (448 Byte); genau gelesen wird nur, was auch danach noch
//   ueber dem besten genauen Wert liegt. Einen Rueckfall auf alle Originalzeilen (1,6 GB) gibt es nicht mehr.
// PRUEFREGEL, RAUSCHEN, ANNAHME, LISTE unveraendert: Sieger = groesstes z_j + T * Gumbel(Startwert, Stelle, j); ein Entwurf gilt, wenn er der Sieger ist.
// NAEHERUNG, getrennt ausgewiesen: Ein Sieger geht nur verloren, wenn seine Schaetzung um mehr als k Streuungen zu tief liegt. Bei zufaelliger Drehung ist
//   das je Stufe und Zeile 2,9e-7 (k = 5) oder 1e-9 (k = 6), unabhaengig vom Text (RaBitQ, Gao und Long, SIGMOD 2024; eigener Code).
// RUNDUNG DER ANFRAGE: "grob" rechnet die K Anteile der Anfrage in 8 Bit. Das ist kein Zufall je Token, die 5 Streuungen decken es also nicht
//   sicher ab. Darum zieht "grob" den Versatz der gerundeten Anfrage ab (ckq) und schlaegt eine feste Schranke auf: Schrittweite des Tokens * 7,5 * Summe der
//   Rundungsfehler (kr), dazu eine halbe Einheit je Seite fuer das Runden auf die Vorzeichensumme.
// MIN_P: Je Zeile mit min_p laeuft eine zweite Spalte ohne Rauschen mit (gleiche Bytes) und liefert den groessten Wert.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifndef GX_K
#define GX_K 64
#endif
#ifndef GX_ENG
#define GX_ENG 1      // Wurzel in satz_lesen: 0 mit Sprung in die langsame Fassung, 1 ohne
#endif
#ifndef GX_M
#define GX_M 1536
#endif

namespace {
constexpr int D = 3072, WORTE = 96, VOK = 262144, NMAX = 128, NSIEB = 32, RAUM = 65536, TREFF = 16384, KAND = 64;
constexpr int K = GX_K, M = GX_M;    // Hauptrichtungen (Vielfaches von 32), Vorzeichen der Vorstufe (Vielfaches von 128)
constexpr int KS = K / 32, MS = M / 32, KF = K > 0 ? K : 1;
constexpr int GT = 64, GMAX = VOK / GT;              // Tokens je Gruppe
constexpr int HAPPEN = 1024;                         // Lesestueck eines Warps: 32 Byte je Faden
constexpr int GB = 512 + (KS + MS / 4) * HAPPEN;     // Gruppe: Beiwerte [64][8], dann K-Teil, dann Vorzeichen
constexpr int SATZ = ((96 + K / 8 + 3) * 4 + 63) / 64 * 64;   // Nachlesesatz je Token: 3.072 Vorzeichen, K-Teil, drei Beiwerte
constexpr int GJW = 2;               // Gruppen je Warp und Block in "grob"
constexpr int SPITZE = 64, TEIL = 8; // genau gelesene Gruppenbeste je Zeile, verteilt auf so viele Bloecke
constexpr int HT = 16;               // Bloecke je Zeile fuer "haupt" und "rest"
constexpr int GENAU_BLOECKE = 144;   // 3 je Recheneinheit
constexpr int LESE_MAX = 2048;       // zusaetzlich gelesene Zeilen je breiter Liste (12,6 MB, rund 50 us)
constexpr int TEILE = 64;            // Bloecke je Zeile beim Weg ueber die Bewertungen
static_assert(K % 32 == 0 && M % 128 == 0 && M <= D && K <= 256, "Groessen");

struct Zeile {
  float norm, delta, summe, summe_a, mitte, temp, zuschlag, weit;   // norm, nk: schon mal k * 1,02
  float dk, ck, nk;                                                 // K-Teil: Schrittweite, Versatz, Rundungsfehler der Tabelle
  float ckq, kr;                                                    // nur "grob": Versatz zur gerundeten Anfrage, feste Schranke fuer deren Rundung
  int minp, aktiv, vorab; int64_t seed, pos;
};
struct Eintrag { int id; float wert; };
struct Puffer {
  Zeile z[NMAX];
  uint64_t best[NMAX], best3[NMAX];   // Rennen; Rennen des zweiten Durchgangs. Bei min_p steht in best[n + r] der groesste Wert der Zeile r
  // 0 Zeilen, 1 Kandidaten (Satz gelesen), 2 genau gelesen, 3 Gruppen ohne abgelegte Werte, 4 ohne Sieger, 5 breite Listen, 6 davon Schranke ueber dem
  // letzten Platz, 7 fuer Listen nachgelesen, 8 gepruefte Anfragen, 9 angenommene Entwuerfe, 10 Sieger war ein gesperrter Entwurf, 11 min_p mit zweitem
  // Durchgang, 12 breite Liste entfallen (zu viele Tokens), 13 breite Liste enger gemacht
  uint64_t stat[16];
  uint32_t schranke[NMAX], verloren[NMAX];
  float siegwert[NMAX], mpgrenze[NMAX], ab[NMAX];
  int zahl[NMAX], zahl_w[NMAX], holen[NMAX], holen2[NMAX], holen3[NMAX], holen4[NMAX], zahl2[NMAX], breit[NMAX], zweit[NMAX], siegtok[NMAX], liste_n[NMAX], holen5[NMAX];
  float hk[NSIEB][KF], hka[NSIEB][KF], hr[NSIEB][D];
  int qm[NSIEB][(K + M) / 4];         // K-Teil und die ersten M gedrehten Werte, natuerliche Reihenfolge
  int qb[NSIEB][D / 4];               // alle gedrehten Werte fuer den Nachlesesatz: Platz w*8+n traegt w*32+n, +8, +16, +24
  uint64_t gkey[NSIEB][GMAX];         // oben: Ordnung der groessten oberen Schranke; unten: ~Platz (18 Bit), Bit 31: Werte in "o" abgelegt
  float o[NSIEB][VOK];
  Eintrag weitl[NSIEB][RAUM], treffer[NMAX][TREFF];
  uint32_t rang[NMAX][TREFF];
};

struct Arg {                   // Feld fuer Feld wie class Arg in gx_ausgabe.py
  const uint8_t* tafel;        // [gruppen][GB]
  const uint8_t* satz;         // [gruppen*64][SATZ]
  const float* haupt;          // [K][3072] orthonormal
  const float* skala;          // [K][2]: 1 / Stauchung, 8 + Versatz der Rundung
  const int32_t* ids;          // [gruppen*64] Token-Nummer, null: Platz = Token
  const uint16_t* zeilen;      // [V][3072] BF16, nach Token-Nummer
  const float* mittel;         // [3072]
  const uint32_t* vorzeichen;  // [2][96]
  const uint16_t* h;           // [n][h_schritt] BF16
  const float* temperatur;     // [Anfragen] oder null (0)
  const float* minp;           // [Anfragen] oder null
  const int64_t* seeds;        // [Anfragen] oder null
  const void* index;           // [n] Anfrage je Zeile, null: Zeile
  const void* pos;             // [n]
  const void* entwurf;         // [n] EINGABE-Token je Zeile (wie gather_draft_sampled), < 0 Platzhalter, null: keine Entwuerfe.
                               // Zeile r prueft den Entwurf entwurf[r+1], wenn Zeile r+1 zur selben Anfrage gehoert.
  const uint32_t* maske;       // [Maskenzeilen][maske_schritt] erlaubte Tokens oder null
  const int32_t* maske_zeile;  // [n] Zeile in maske, -1: alles erlaubt
  const uint8_t* gesperrt;     // [n] 1 = Zeile lief ohne Experten, oder null
  const void* cu;              // [anfragen+1] erste Zeile je Anfrage, null: Ausgabe je Zeile
  int64_t* aus;                // [anfragen][spalten] oder [n]; hinter den gueltigen Tokens 0
  int32_t* aus_zahl;           // [anfragen] oder null
  int64_t* sieger;             // [n] oder null
  int32_t* kand_tok;           // [n][64], -1: Platz leer; absteigend nach z/T + g. null: keine Listen
  float* kand_wert;            // [n][64] z/T (T = 0: z)
  int32_t* kand_zahl;          // [n]
  float* kand_schranke;        // [n]
  const void* bewertungen;     // nur gx_rennen_voll: [n][bewertungen_schritt] BF16 oder FP32
  Puffer* p;
  int64_t h_schritt, maske_schritt, bewertungen_schritt;
  int gruppen, n, nz, anfragen, spalten;   // nz: Zeilen samt den Spalten fuer min_p
  int index64, pos64, entwurf64, cu64, fp32;
  float k_sicher;              // k * Sicherheitszuschlag
  float spar;                  // Sparregel beim Ablegen: so viel von k Streuungen unter der besten Schaetzung wird nichts mehr abgelegt
  float rand;                  // Tiefe der breiten Liste in Einheiten von z/T
};

__device__ __forceinline__ int64_t lies(const void* p, int i, int ist64) {
  return ist64 ? ((const int64_t*)p)[i] : (int64_t)((const int32_t*)p)[i];
}
// Gleitkommazahl <-> vorzeichenlose Zahl mit gleicher Ordnung
__device__ __forceinline__ uint32_t ordnung(float f) {
  const uint32_t b = __float_as_uint(f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ float zurueck(uint32_t o) {
  return __uint_as_float((o & 0x80000000u) ? (o & 0x7fffffffu) : ~o);
}
__device__ __forceinline__ float bf(uint32_t x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ uint64_t schluessel(float wert, int id) { return ((uint64_t)ordnung(wert) << 32) | (uint32_t)~id; }
__device__ __forceinline__ int token_aus(uint64_t s) { return (int)~(uint32_t)s; }

// ---- Rauschen: Rechenfolge wie murmur3_uniform32 und _log1p_neg_stable in vllm/v1/worker/gpu/sample/gumbel.py (Apache-2.0), nachgebaut
__device__ __forceinline__ uint32_t rotl(uint32_t v, int s) { return (v << s) | (v >> (32 - s)); }
__device__ __forceinline__ uint32_t mix(uint32_t h, uint32_t key) {
  key *= 0xCC9E2D51u; key = rotl(key, 15); key *= 0x1B873593u;
  h ^= key; h = rotl(h, 13);
  return h * 5u + 0xE6546B64u;
}
__device__ __forceinline__ uint32_t rausch_anfang(int64_t seed, int64_t pos) {
  uint32_t h = 0;
  h = mix(h, (uint32_t)(seed & 0xFFFFFFFFll));
  h = mix(h, (uint32_t)((seed >> 32) & 0xFFFFFFFFll));
  return mix(h, (uint32_t)(pos & 0xFFFFFFFFll));
}
__device__ __forceinline__ float gumbel(uint32_t anfang, uint32_t token) {
  uint32_t h = mix(anfang, token) ^ 16u;
  h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
  const float u = (float)(int)(h >> 16) * 1.52587890625e-05f + ((float)(int)(h & 0xFFFFu) + 0.5f) * 2.3283064365386963e-10f;
  float l;
  if (u < 0.25f) {                   // log(1 - u) als Reihe, Horner mit verschmolzenem Malnehmen und Addieren wie bei Triton
    float s = 0.125f;
    s = fmaf(u, s, (float)(1.0 / 7.0)); s = fmaf(u, s, (float)(1.0 / 6.0)); s = fmaf(u, s, (float)(1.0 / 5.0)); s = fmaf(u, s, 0.25f);
    s = fmaf(u, s, (float)(1.0 / 3.0)); s = fmaf(u, s, 0.5f); s = fmaf(u, s, 1.0f);
    l = -u * s;
  } else l = logf(fmaxf(1.0f - u, 5.960464477539063e-08f));
  return -logf(-l);
}

// ---- genaues Skalarprodukt einer BF16-Zeile mit h, ein Warp, feste Summenfolge
__device__ __forceinline__ float genau_wert(const uint16_t* zeile, const float* h, int lane) {
  const uint32_t* w = (const uint32_t*)zeile + lane;
  uint32_t x[48];
  for (int i = 0; i < 48; i++) x[i] = w[i * 32];
  float s = 0.f;
  for (int i = 0; i < 48; i++) {
    const int d = (i * 32 + lane) * 2;
    s = fmaf(__uint_as_float(x[i] << 16), h[d], s);
    s = fmaf(__uint_as_float(x[i] & 0xFFFF0000u), h[d + 1], s);
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
  return s;
}
__device__ __forceinline__ bool erlaubt(const Arg& a, int r, int id) {
  if (!a.maske) return true;
  const int m = a.maske_zeile[r];
  if (m < 0) return true;
  return (id >> 5) < a.maske_schritt && ((a.maske[m * a.maske_schritt + (id >> 5)] >> (id & 31)) & 1u);
}
// Genauen Wert merken. Ist das Feld voll, traegt die Zeile nur den Sieger ("auswahl").
__device__ __forceinline__ void merke(Puffer& p, int r, int id, float wert) {
  const int k = atomicAdd(&p.zahl2[r], 1);
  if (k < TREFF) p.treffer[r][k] = Eintrag{id, wert};
}
__device__ __forceinline__ int platz_aus(uint64_t s) { return (int)(~(uint32_t)s & 0x3FFFFu); }
__device__ __forceinline__ bool abgelegt(uint64_t s) { return ((uint32_t)s >> 31) != 0u; }
__device__ __forceinline__ int tok(const Arg& a, int platz) { return a.ids ? a.ids[platz] : platz; }
__device__ __forceinline__ void leere_zeile(Puffer& p, int r) {
  p.zahl[r] = p.zahl_w[r] = p.holen[r] = p.holen2[r] = p.holen3[r] = p.holen4[r] = p.zahl2[r] = p.breit[r] = p.zweit[r] = p.siegtok[r] = p.liste_n[r] = p.holen5[r] = 0;
  p.best[r] = p.best3[r] = 0; p.verloren[r] = 0; p.schranke[r] = 0; p.siegwert[r] = p.mpgrenze[r] = -INFINITY; p.ab[r] = INFINITY;
}

// ================================================================ 1. haupt, rest: Endvektor in K feste Richtungen und den Rest zerlegen
__global__ void __launch_bounds__(256) haupt(Arg a) {
  __shared__ float teil[KF][8];
  const int r = blockIdx.x / HT, b = blockIdx.x % HT, t = threadIdx.x, warp = t >> 5;
  if (a.gesperrt && a.gesperrt[r]) return;
  const uint16_t* h = a.h + (size_t)r * a.h_schritt;
  for (int i = b; i < K; i += HT) {
    float s = 0.f;
    for (int d = t; d < D; d += 256) s = fmaf(bf(h[d]), a.haupt[(size_t)i * D + d], s);
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    if ((t & 31) == 0) teil[i][warp] = s;
  }
  __syncthreads();
  if (t < K && t % HT == b) { float s = 0.f; for (int w = 0; w < 8; w++) s += teil[t][w]; a.p->hk[r][t] = s; }
}
__global__ void __launch_bounds__(192) rest(Arg a) {
  __shared__ float hk[KF];
  const int r = blockIdx.x / HT, b = blockIdx.x % HT, t = threadIdx.x, d = b * (D / HT) + t;
  if (a.gesperrt && a.gesperrt[r]) return;
  for (int i = t; i < K; i += 192) hk[i] = a.p->hk[r][i];
  __syncthreads();
  float s = bf(a.h[(size_t)r * a.h_schritt + d]);
  for (int i = 0; i < K; i++) s = fmaf(-hk[i], a.haupt[(size_t)i * D + d], s);
  a.p->hr[r][d] = s;
}

// ================================================================ 2. vorbereiten: drehen, runden, Zustand setzen. Zeilen ab n: dieselbe Zeile ohne Rauschen (min_p)
__global__ void __launch_bounds__(256) vorbereiten(Arg a) {
  __shared__ float x[D], hh[D], teil[256];
  __shared__ float s_norm, s_max, s_mitte;
  __shared__ int teil_i[256], teil_a[256], s_summe, s_summe_a;
  __shared__ float s_hka[KF], s_km, s_ck, s_kn, s_ckq, s_kr;
  const int r = blockIdx.x, t = threadIdx.x, rr = r < a.n ? r : r - a.n;
  const bool ohne_rauschen = r >= a.n;
  Puffer& p = *a.p;
  const int an = a.index ? (int)lies(a.index, rr, a.index64) : rr;
  const float T = a.temperatur ? a.temperatur[an] : 0.f, mp = (a.minp && T > 0.f) ? a.minp[an] : 0.f;
  if ((a.gesperrt && a.gesperrt[rr]) || (ohne_rauschen && !(mp > 0.f))) {
    for (int i = t; i < (K + M) / 4; i += 256) p.qm[r][i] = 0;
    if (t == 0) { leere_zeile(p, r); p.z[r] = Zeile{}; p.z[r].vorab = -1; }
    return;
  }
  const uint16_t* h = a.h + (size_t)rr * a.h_schritt;
  float m = 0.f;
  for (int i = t; i < D; i += 256) {
    const float v = bf(h[i]), w = K ? p.hr[rr][i] : v;
    hh[i] = v; m = fmaf(v, a.mittel[i], m);
    x[i] = ((a.vorzeichen[i >> 5] >> (i & 31)) & 1u) ? -w : w;
  }
  teil[t] = m;
  __syncthreads();
  if (t == 0) { float s = 0.f; for (int i = 0; i < 256; i++) s += teil[i]; s_mitte = s; }
  for (int runde = 0; runde < 2; runde++) {
    for (int stufe = 0; stufe < 10; stufe++) {   // schnelle Hadamard-Drehung je 1.024 Werte
      __syncthreads();
      const int halb = 1 << stufe;
      for (int i = t; i < D / 2; i += 256) {
        const int j = i & 511, lo = (i >> 9) * 1024 + (((j & ~(halb - 1)) << 1) | (j & (halb - 1))), hi = lo + halb;
        const float u = x[lo], v = x[hi];
        x[lo] = u + v; x[hi] = u - v;
      }
    }
    __syncthreads();
    if (runde == 0) {                            // die drei Teile mischen, zweite Vorzeichen
      for (int i = t; i < 1024; i += 256) {
        const float u = x[i] * .03125f, v = x[i + 1024] * .03125f, w = x[i + 2048] * .03125f;
        const float y[3] = {(u + v + w) * 0.57735026919f, (u - w) * 0.70710678119f, (u - 2.f * v + w) * 0.40824829046f};
        for (int k = 0; k < 3; k++) {
          const int d = i + 1024 * k;
          x[d] = ((a.vorzeichen[WORTE + (d >> 5)] >> (d & 31)) & 1u) ? -y[k] : y[k];
        }
      }
    }
  }
  float q2 = 0.f, gr = 0.f;
  for (int i = t; i < D; i += 256) { x[i] *= .03125f; q2 = fmaf(x[i], x[i], q2); gr = fmaxf(gr, fabsf(x[i])); }
  teil[t] = q2;
  __syncthreads();
  if (t == 0) { float s = 0.f; for (int i = 0; i < 256; i++) s += teil[i]; s_norm = sqrtf(s); }
  __syncthreads();
  teil[t] = gr;
  __syncthreads();
  if (t == 0) { float s = 0.f; for (int i = 0; i < 256; i++) s = fmaxf(s, teil[i]); s_max = s > 0.f ? s : 1.f; }
  __syncthreads();
  const float delta = s_max / 127.f, inv = 127.f / s_max;
  int su = 0, sa = 0;
  for (int i = t; i < D; i += 256) { const int k = (int)rintf(x[i] * inv); x[i] = (float)k; su += k; if (i < M) sa += k; }
  teil_i[t] = su; teil_a[t] = sa;
  if (t < K) { s_hka[t] = p.hk[rr][t] * a.skala[2 * t]; if (!ohne_rauschen) p.hka[rr][t] = s_hka[t]; }
  __syncthreads();
  if (t == 0) { int s = 0, q = 0; for (int i = 0; i < 256; i++) { s += teil_i[i]; q += teil_a[i]; } s_summe = s; s_summe_a = q; }
  if (t == 32) {
    float g = 0.f, c = 0.f, q = 0.f;
    for (int i = 0; i < K; i++) { g = fmaxf(g, fabsf(s_hka[i])); c = fmaf(s_hka[i], a.skala[2 * i + 1], c); q = fmaf(s_hka[i], s_hka[i], q); }
    s_km = g > 0.f ? g : 1.f; s_ck = c; s_kn = sqrtf(q / 12.f);
    const float dk = s_km / 127.f;
    float cq = 0.f, kr = 0.f;
    for (int i = 0; i < K; i++) { const float w = dk * rintf(s_hka[i] * (127.f / s_km)); cq = fmaf(w, a.skala[2 * i + 1], cq); kr += fabsf(w - s_hka[i]); }
    s_ckq = cq; s_kr = 7.5f * 1.001f * kr;                 // |Code - Versatz| <= 7,5: gestaucht auf 7, dazu eine halbe Stufe Rundung
  }
  __syncthreads();
  for (int i = t; i < (K + M) / 4; i += 256) {
    uint32_t w = 0;
    for (int b = 0; b < 4; b++) {
      const int d = 4 * i + b;
      const int k = d < K ? (int)rintf(s_hka[d < K ? d : 0] * (127.f / s_km)) : (int)x[d - K];
      w |= ((uint32_t)k & 255u) << (8 * b);
    }
    p.qm[r][i] = (int)w;
  }
  if (!ohne_rauschen) for (int i = t; i < D / 4; i += 256) {
    const int d = (i >> 3) * 32 + (i & 7);
    uint32_t w = 0;
    for (int b = 0; b < 4; b++) w |= ((uint32_t)(int)x[d + 8 * b] & 255u) << (8 * b);
    p.qb[rr][i] = (int)w;
  }
  // Zustand der Zeile, dazu der Entwurf als erster genauer Wert
  const int64_t seed = a.seeds ? a.seeds[an] : 0, pos = a.pos ? lies(a.pos, rr, a.pos64) : 0;
  const float zuschlag = mp > 0.f ? T * logf(mp) : 0.f, weit = (a.kand_tok && T > 0.f) ? -a.rand * T : 0.f;
  const bool hat = a.entwurf && a.index && rr + 1 < a.n && lies(a.index, rr + 1, a.index64) == lies(a.index, rr, a.index64);
  const int64_t e = hat ? lies(a.entwurf, rr + 1, a.entwurf64) : -1;
  const bool vorab = e >= 0 && e < VOK && erlaubt(a, rr, (int)e);
  const float Tz = ohne_rauschen ? 0.f : T;
  if (t == 0) {
    leere_zeile(p, r);
    Zeile z;
    z.norm = a.k_sicher * s_norm; z.delta = delta; z.summe = (float)s_summe; z.summe_a = (float)s_summe_a; z.mitte = s_mitte; z.temp = Tz; z.zuschlag = zuschlag; z.weit = weit;
    z.dk = K ? s_km / 127.f : 0.f; z.ck = K ? s_ck : 0.f; z.nk = K ? a.k_sicher * s_kn : 0.f; z.ckq = K ? s_ckq : 0.f; z.kr = K ? s_kr : 0.f;
    z.minp = !ohne_rauschen && mp > 0.f; z.aktiv = 1; z.vorab = vorab ? (int)e : -1; z.seed = seed; z.pos = pos;
    p.z[r] = z;
  }
  __syncthreads();
  if (t < 32 && vorab) {
    const float z = genau_wert(a.zeilen + (size_t)e * D, hh, t) - s_mitte;
    if (t == 0 && z == z) {
      const float w = Tz == 0.f ? z : z + Tz * gumbel(rausch_anfang(seed, pos), (uint32_t)e);
      p.best[r] = schluessel(w, (int)e); p.schranke[r] = ordnung(w);
    }
  }
}

// ================================================================ 3. grob: alle Tokens, bis 32 Spalten in einem Durchgang. Ein Warp rechnet 64 Tokens, die Produkte macht das Matrixwerk
// Lage in der Tafel (karte_k, karte_m in gx_ausgabe.py): a0 Zeile x Spalten 0-15, a1 Zeile x Spalten 16-31, a2 Zeile x+8 Spalten 0-15, a3 Zeile x+8 Spalten 16-31.
// Der Befehl verlangt (PTX ISA, "Matrix Fragments for mma.m16n8k32", .s8): Register 0 und 2 Zeile x, 1 und 3 Zeile x+8; Register 2 und 3 Spalten 16-31. Darum a0, a2, a1, a3.
// Vorher stand hier a0, a1, a2, a3. Damit mischte jedes Token die Haelfte seiner Werte mit denen des Tokens 8 Plaetze weiter.
__device__ __forceinline__ void mma(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {   // 16 Tokens x 8 Spalten x 32 Werte
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a2), "r"(a1), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void lade32(uint32_t (&x)[8], const uint8_t* q) {   // 32 Byte je Faden; evict_first: Der Strom soll "o" und "gkey" nicht aus dem L2 draengen
  uint64_t y[4];
  asm volatile("ld.global.L2::evict_first.v4.b64 {%0,%1,%2,%3}, [%4];" : "=l"(y[0]), "=l"(y[1]), "=l"(y[2]), "=l"(y[3]) : "l"(q));
#pragma unroll
  for (int i = 0; i < 4; i++) { x[2 * i] = (uint32_t)y[i]; x[2 * i + 1] = (uint32_t)(y[i] >> 32); }
}
struct Spalte { float delta, summe, norm, nk, dk, ckq, kr, temp; uint32_t ra; int aktiv, r, rr; };   // 48 Byte: mit 52 lagerte grob<4> bei K 0 aus (…192c)

template <int NG>
__global__ void __launch_bounds__(256) grob(Arg a) {
  extern __shared__ __align__(16) unsigned char S[];     // [KS+MS][NG][32][2] Woerter, dahinter Spalte[NG*8]
  constexpr int BST = (KS + MS) * NG * 64, STK = KS + MS / 4;
  Puffer& p = *a.p;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, x = lane >> 2, y = lane & 3;
  uint32_t* const SB = (uint32_t*)S;
  Spalte* const sp = (Spalte*)(SB + BST);
  for (int i = t; i < BST; i += 256) {
    const int kk = i / (NG * 64), ng = i / 64 % NG, ln = (i & 63) >> 1, reg = i & 1, c = ng * 8 + (ln >> 2);
    SB[i] = c < a.nz ? (uint32_t)p.qm[c][kk * 8 + 4 * reg + (ln & 3)] : 0u;
  }
  if (t < NG * 8) {
    Spalte s{};
    if (t < a.nz && p.z[t].aktiv) {
      const Zeile& z = p.z[t];
      s.delta = z.delta; s.summe = z.summe_a; s.norm = z.norm; s.nk = z.nk; s.dk = z.dk; s.ckq = z.ckq; s.kr = z.kr; s.temp = z.temp; s.ra = rausch_anfang(z.seed, z.pos);
      s.aktiv = 1; s.r = t; s.rr = t < a.n ? t : t - a.n;
    }
    sp[t] = s;
  }
  __syncthreads();
  const int g0 = blockIdx.x * 8 * GJW + warp;
  auto lade = [&](int q, uint32_t (&w)[8]) {
    const int g = g0 + 8 * (q / STK);
    if (q < STK * GJW && g < a.gruppen) lade32(w, a.tafel + (size_t)g * GB + 512 + (q % STK) * HAPPEN + lane * 32);
  };
  uint32_t A[8] = {0}, B[8] = {0};
  lade(0, A);
  for (int gi = 0; gi < GJW; gi++) {
    const int g = g0 + 8 * gi;
    if (g >= a.gruppen) break;
    const uint2* bw = (const uint2*)(a.tafel + (size_t)g * GB);
    uint2 F[8];                                          // Beiwerte der 8 Tokens, die dieser Faden traegt
#pragma unroll
    for (int j = 0; j < 8; j++) F[j] = bw[16 * (j >> 1) + x + 8 * (j & 1)];
    int acc[4][NG][4];
#pragma unroll
    for (int b = 0; b < 4; b++)
#pragma unroll
      for (int ng = 0; ng < NG; ng++)
#pragma unroll
        for (int i = 0; i < 4; i++) acc[b][ng][i] = 0;
    for (int c = 0; c < STK; c++) {
      lade(gi * STK + c + 1, B);                         // naechstes Stueck ist unterwegs, waehrend dieses gerechnet wird
      if (c < KS) {                                      // 32 Hauptrichtungen in 4 Bit
#pragma unroll
        for (int ng = 0; ng < NG; ng++) {
          const uint2 h = ((const uint2*)SB)[(c * NG + ng) * 32 + lane];
#pragma unroll
          for (int b = 0; b < 4; b++)
            mma(acc[b][ng], A[2 * b] & 0x0F0F0F0Fu, (A[2 * b] >> 4) & 0x0F0F0F0Fu, A[2 * b + 1] & 0x0F0F0F0Fu, (A[2 * b + 1] >> 4) & 0x0F0F0F0Fu, h.x, h.y);
        }
        if (c == KS - 1) {                               // auf die Einheit der Vorzeichensumme umrechnen: Danach genuegt eine Summe
#pragma unroll
          for (int ng = 0; ng < NG; ng++)
#pragma unroll
            for (int q = 0; q < 2; q++) {
              const Spalte s = sp[ng * 8 + 2 * y + q];
#pragma unroll
              for (int j = 0; j < 8; j++) {
                const float f = __uint_as_float(F[j].x), sk = __uint_as_float(F[j].y & 0xFFFF0000u);
                int& z = acc[j >> 1][ng][2 * (j & 1) + q];
                z = (f > 0.f && s.aktiv) ? (int)rintf(sk * (s.dk * (float)z - s.ckq) / (2.f * f * s.delta)) : 0;
              }
            }
        }
      } else {
#pragma unroll
        for (int q = 0; q < 4; q++) {                    // je 32 gedrehte Richtungen als 0 und 1
          const int kk = KS + (c - KS) * 4 + q;
#pragma unroll
          for (int b = 0; b < 4; b++) {
            const uint32_t w = A[2 * q + (b >> 1)] >> (4 * (b & 1));
            const uint32_t a0 = w & 0x01010101u, a1 = (w >> 1) & 0x01010101u, a2 = (w >> 2) & 0x01010101u, a3 = (w >> 3) & 0x01010101u;
#pragma unroll
            for (int ng = 0; ng < NG; ng++) {
              const uint2 h = ((const uint2*)SB)[(kk * NG + ng) * 32 + lane];
              mma(acc[b][ng], a0, a1, a2, a3, h.x, h.y);
            }
          }
        }
      }
#pragma unroll
      for (int i = 0; i < 8; i++) A[i] = B[i];
    }
#pragma unroll
    for (int ng = 0; ng < NG; ng++)
#pragma unroll
      for (int q = 0; q < 2; q++) {
        const Spalte s = sp[ng * 8 + 2 * y + q];
        float o[8], gr = -INFINITY, un = -INFINITY;
        int wo = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float f = __uint_as_float(F[j].x), e = __uint_as_float(F[j].y << 16), sk = __uint_as_float(F[j].y & 0xFFFF0000u);
          const int platz = g * GT + 16 * (j >> 1) + x + 8 * (j & 1);
          o[j] = -INFINITY;
          if (f > 0.f && s.aktiv) {
            const int id = tok(a, platz);
            if (erlaubt(a, s.rr, id)) {
              const float u = e * s.norm, v = sk * s.nk, zu = sqrtf(u * u + v * v) + (K ? fmaf(sk, s.kr, f * s.delta) : 0.f);
              const float m = f * s.delta * (2.f * (float)acc[j >> 1][ng][2 * (j & 1) + q] - s.summe) + (s.temp > 0.f ? s.temp * gumbel(s.ra, (uint32_t)id) : 0.f);
              o[j] = m + zu;
              un = fmaxf(un, m - a.spar * zu);
              if (o[j] > gr) { gr = o[j]; wo = platz; }
            }
          }
        }
        unsigned long long key = ((unsigned long long)ordnung(gr) << 32) | (~(uint32_t)wo & 0x3FFFFu);
#pragma unroll
        for (int k = 4; k < 32; k <<= 1) {
          const unsigned long long k2 = __shfl_xor_sync(0xFFFFFFFFu, key, k);
          key = k2 > key ? k2 : key;
          un = fmaxf(un, __shfl_xor_sync(0xFFFFFFFFu, un, k));
        }
        if (!s.aktiv) continue;
        // Nur eine Sparregel, keine Schranke: Gruppen, die sicher nicht gebraucht werden, schreiben ihre 64 Werte nicht. Irrt sie, liest "kandidaten" alle 64 Saetze.
        const float jetzt = zurueck(*(volatile uint32_t*)&p.schranke[s.r]);
        const bool ab = a.kand_tok || zurueck((uint32_t)(key >> 32)) >= fmaxf(jetzt, un);
        if (ab) {
#pragma unroll
          for (int j = 0; j < 8; j++) p.o[s.r][g * GT + 16 * (j >> 1) + x + 8 * (j & 1)] = o[j];
        }
        if (x == 0) {
          p.gkey[s.r][g] = key | (ab ? 0x80000000ull : 0ull);
          if (un > jetzt) atomicMax(&p.schranke[s.r], ordnung(un));
        }
      }
  }
}

// ================================================================ 4. spitze: das beste Token der 64 besten Gruppen genau lesen
__global__ void __launch_bounds__(256) spitze(Arg a) {
  __shared__ float h[D];
  __shared__ int s_teil[8], s_n;
  __shared__ uint64_t s_key[SPITZE + 1];
  Puffer& p = *a.p;
  const int r = blockIdx.x / TEIL, mein = blockIdx.x % TEIL, t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const Zeile z = p.z[r];
  if (!z.aktiv) return;
  const int rr = r < a.n ? r : r - a.n;
  const uint16_t* hg = a.h + (size_t)rr * a.h_schritt;
  for (int i = t; i < D; i += 256) h[i] = bf(hg[i]);
  uint32_t v[GMAX / 256];
#pragma unroll
  for (int i = 0; i < GMAX / 256; i++) v[i] = t + 256 * i < a.gruppen ? (uint32_t)(p.gkey[r][t + 256 * i] >> 32) : 0u;
  if (t == 0) s_n = 0;
  uint32_t lo = ordnung(-INFINITY), hi = 0xFFFFFFFFu;    // lo: vielleicht zu viele (und nie die leeren), hi: passt
  while (hi - lo > 1u) {
    const uint32_t mi = lo + (hi - lo) / 2u;
    int c = 0;
#pragma unroll
    for (int i = 0; i < GMAX / 256; i++) c += v[i] >= mi;
    for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xFFFFFFFFu, c, o);
    __syncthreads();
    if (lane == 0) s_teil[warp] = c;
    __syncthreads();
    int s = 0;
    for (int i = 0; i < 8; i++) s += s_teil[i];
    if (s > SPITZE) lo = mi; else hi = mi;
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < GMAX / 256; i++)
    if (v[i] >= hi && (t + 256 * i) % TEIL == mein) { const int k = atomicAdd(&s_n, 1); if (k < SPITZE) s_key[k] = p.gkey[r][t + 256 * i]; }
  __syncthreads();
  const int menge = s_n < SPITZE ? s_n : SPITZE;
  const uint32_t ra = rausch_anfang(z.seed, z.pos);
  int gelesen = 0;
  for (int c = warp; c < menge; c += 8) {
    const uint64_t k = s_key[c];
    const int id = tok(a, platz_aus(k));
    if (id == z.vorab) continue;
    const float wz = genau_wert(a.zeilen + (size_t)id * D, h, lane) - z.mitte;
    gelesen++;
    if (lane == 0 && wz == wz) atomicMax((unsigned long long*)&p.best[r], (unsigned long long)schluessel(z.temp > 0.f ? wz + z.temp * gumbel(ra, (uint32_t)id) : wz, id));
  }
  if (lane == 0 && gelesen) atomicAdd((unsigned long long*)&p.stat[2], (unsigned long long)gelesen);
}

// ================================================================ 5. Nachlesesatz: dieselbe Schaetzung mit allen 3.072 Vorzeichen, ein Warp je Token
struct Schaetzung { float wert, zu; bool gilt; };        // ohne Rauschen; zu = k Streuungen
__device__ __forceinline__ Schaetzung satz_lesen(const Arg& a, const Zeile& z, const int* q, const float* hka, int platz, int lane) {
  const uint32_t* s = (const uint32_t*)(a.satz + (size_t)platz * SATZ);
  uint32_t w[3];
#pragma unroll
  for (int i = 0; i < 3; i++) w[i] = s[lane + 32 * i];
  const uint32_t kc = lane < K / 8 ? s[96 + lane] : 0u;
  const float f = __uint_as_float(s[96 + K / 8]), e = __uint_as_float(s[97 + K / 8]), sk = __uint_as_float(s[98 + K / 8]);
  int acc = 0;
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int n = 0; n < 8; n++) acc = __dp4a((int)((w[i] >> n) & 0x01010101u), q[(lane + 32 * i) * 8 + n], acc);
  float tk = 0.f;
  if (K && lane < K / 8)
    for (int n = 0; n < 8; n++) tk = fmaf((float)((kc >> (4 * n)) & 15u), hka[(lane * 8 + n) % KF], tk);
  for (int o = 16; o; o >>= 1) { acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o); if (K) tk += __shfl_xor_sync(0xFFFFFFFFu, tk, o); }
  const float u = e * z.norm, v = sk * z.nk;
  float zu;
#if GX_ENG >= 1                                          // ohne den Sprung in die langsame Wurzel: Um ihn herum lagerte kandidaten<2> 4 Byte aus. Fehler unter 1e-6, die Marge hat 2 % Zuschlag
  asm("sqrt.approx.f32 %0, %1;" : "=f"(zu) : "f"(u * u + v * v));
#else
  zu = sqrtf(u * u + v * v);
#endif
  return Schaetzung{f * z.delta * (2.f * (float)acc - z.summe) + (K ? sk * (tk - z.ck) : 0.f), zu, f > 0.f};
}

// Platz je Zeile fuer die Liste der Uebrigen: Sie liegt im Feld "weitl", das erst nach dem Sieger gebraucht wird. Bis 16 Zeilen passt immer alles.
__host__ __device__ __forceinline__ int listen_platz(int nz) { const int k = (int)((size_t)NSIEB * RAUM * sizeof(Eintrag) / 4 / nz); return k < VOK ? k : VOK; }

// ART 0: Sieger. ART 1: zweiter Durchgang fuer min_p, nur Tokens ueber der festen Grenze. ART 2 (breite Liste) steht darunter als eigene Fassung
template <int ART>
__global__ void __launch_bounds__(128) kandidaten(Arg a) {
  __shared__ float h[D], hka[KF];
  __shared__ int q[D / 4];
  Puffer& p = *a.p;
  const int zeilen = ART == 0 ? a.nz : a.n, r = blockIdx.x % zeilen, t = threadIdx.x, lane = t & 31;
  const Zeile z = p.z[r];
  if (!z.aktiv || (ART == 1 && !p.zweit[r]) || (ART == 0 && M < D && p.liste_n[r] <= listen_platz(a.nz))) return;
  const int rr = r < a.n ? r : r - a.n;
  const uint16_t* hg = a.h + (size_t)rr * a.h_schritt;
  for (int i = t; i < D; i += 128) h[i] = bf(hg[i]);
  if (M < D) { for (int i = t; i < D / 4; i += 128) q[i] = p.qb[rr][i]; for (int i = t; i < K; i += 128) hka[i] = p.hka[rr][i]; }
  const uint32_t ra = rausch_anfang(z.seed, z.pos);
  const float mpg = ART == 1 ? p.mpgrenze[r] : -INFINITY;
  uint64_t* const bestes = ART == 1 ? &p.best3[r] : &p.best[r];
  int* const holen = ART == 0 ? &p.holen[r] : &p.holen2[r];
  int gelesen = 0, geprueft = 0, ohne = 0;
  auto grenze = [&]() -> float {                         // fuer alle Faeden des Warps derselbe Wert
    uint32_t b = 0;
    if (lane == 0) b = (uint32_t)(*(volatile uint64_t*)bestes >> 32);
    b = __shfl_sync(0xFFFFFFFFu, b, 0);
    return b ? zurueck(b) : -INFINITY;
  };
  __syncthreads();
  while (true) {
    int s = 0;
    if (lane == 0) s = atomicAdd(holen, 32);
    s = __shfl_sync(0xFFFFFFFFu, s, 0);
    if (s >= a.gruppen) break;
    const uint64_t key = s + lane < a.gruppen ? p.gkey[r][s + lane] : 0ull;
    const float gr = key ? zurueck((uint32_t)(key >> 32)) : -INFINITY;
    const float g1 = grenze();                           // vor dem Vergleich holen: Alle Faeden muessen mitmachen
    for (uint32_t mg = __ballot_sync(0xFFFFFFFFu, gr > g1); mg; mg &= mg - 1u) {
      const int wer = __ffs(mg) - 1, g = s + wer;
      const bool da = __shfl_sync(0xFFFFFFFFu, (int)abgelegt(key), wer) != 0;
      const float go = __shfl_sync(0xFFFFFFFFu, gr, wer);
      if (!da) ohne++;
#pragma unroll 1
      for (int halb = 0; halb < 2; halb++) {
        const float oben = da ? p.o[r][g * GT + 32 * halb + lane] : go;
        const float g2 = grenze();
        for (uint32_t mt = __ballot_sync(0xFFFFFFFFu, oben > g2); mt; mt &= mt - 1u) {
          const int wo = __ffs(mt) - 1, platz = g * GT + 32 * halb + wo, id = tok(a, platz);
          float ob = __shfl_sync(0xFFFFFFFFu, oben, wo);
          if (ART == 0 && id == z.vorab) continue;       // schon in "vorbereiten" gelesen
          if (!da && !erlaubt(a, rr, id)) continue;
          if (ob <= grenze()) continue;                  // die Grenze ist inzwischen gestiegen; gleich heisst: kann hoechstens gleichziehen
          const float tg = z.temp > 0.f ? z.temp * gumbel(ra, (uint32_t)id) : 0.f;
          if (M < D) {
            const Schaetzung e = satz_lesen(a, z, q, hka, platz, lane);
            geprueft++;
            if (!e.gilt) continue;
            ob = e.wert + e.zu + tg;
            if (ob <= grenze()) continue;
          } else if (!da) {                              // ohne Nachlesesatz: leere Plaetze erkennt nur der Beiwert der Tafel
            if (!(__uint_as_float(((const uint2*)(a.tafel + (size_t)g * GB))[32 * halb + wo].x) > 0.f)) continue;
          }
          if (ob - tg < mpg) continue;
          const float wz = genau_wert(a.zeilen + (size_t)id * D, h, lane) - z.mitte;
          gelesen++;
          if (lane == 0 && wz == wz && wz >= mpg) atomicMax((unsigned long long*)bestes, (unsigned long long)schluessel(wz + tg, id));
        }
      }
    }
  }
  if (lane == 0) {
    if (gelesen) atomicAdd((unsigned long long*)&p.stat[2], (unsigned long long)gelesen);
    if (geprueft) atomicAdd((unsigned long long*)&p.stat[1], (unsigned long long)geprueft);
    if (ohne) atomicAdd((unsigned long long*)&p.stat[3], (unsigned long long)ohne);
  }
}

// Breite Liste: alles sammeln, dessen obere Schranke ueber der festen Grenze "ab" liegt. Flach geschrieben, ohne "continue": Die gemeinsame Fassung lagerte bei M < 3072 in jeder
// Stufe 4 Byte aus (…b176), gleich mit welcher Wurzel.
template <>
__global__ void __launch_bounds__(128) kandidaten<2>(Arg a) {
  __shared__ float hka[KF];
  __shared__ int q[D / 4];
  Puffer& p = *a.p;
  const int r = blockIdx.x % a.n, t = threadIdx.x, lane = t & 31;
  if (!p.z[r].aktiv || !p.breit[r]) return;
  const Zeile z = p.z[r];
  if (M < D) { for (int i = t; i < D / 4; i += 128) q[i] = p.qb[r][i]; for (int i = t; i < K; i += 128) hka[i] = p.hka[r][i]; }
  const uint32_t ra = rausch_anfang(z.seed, z.pos);
  const float ab = p.ab[r];
  int geprueft = 0, ohne = 0;
  __syncthreads();
  while (true) {
    int s = 0;
    if (lane == 0) s = atomicAdd(&p.holen4[r], 32);
    s = __shfl_sync(0xFFFFFFFFu, s, 0);
    if (s >= a.gruppen) break;
    const uint64_t key = s + lane < a.gruppen ? p.gkey[r][s + lane] : 0ull;
    const float gr = key ? zurueck((uint32_t)(key >> 32)) : -INFINITY;
    for (uint32_t mg = __ballot_sync(0xFFFFFFFFu, gr > ab); mg; mg &= mg - 1u) {
      const int wer = __ffs(mg) - 1, g = s + wer;
      const bool da = __shfl_sync(0xFFFFFFFFu, (int)abgelegt(key), wer) != 0;
      const float go = __shfl_sync(0xFFFFFFFFu, gr, wer);
      ohne += !da;
#pragma unroll 1
      for (int halb = 0; halb < 2; halb++) {
        const float oben = da ? p.o[r][g * GT + 32 * halb + lane] : go;
        for (uint32_t mt = __ballot_sync(0xFFFFFFFFu, oben > ab); mt; mt &= mt - 1u) {
          const int wo = __ffs(mt) - 1, platz = g * GT + 32 * halb + wo, id = tok(a, platz);
          float ob = __shfl_sync(0xFFFFFFFFu, oben, wo);
          bool ja = da || erlaubt(a, r, id);
          if (M < D) {                                       // auch fuer Gesperrte lesen: selten (nur ohne abgelegte Werte) und ohne Verzweigung
            const Schaetzung e = satz_lesen(a, z, q, hka, platz, lane);
            geprueft++;
            ob = e.wert + e.zu + (z.temp > 0.f ? z.temp * gumbel(ra, (uint32_t)id) : 0.f);
            ja = ja && e.gilt && ob > ab;
          } else ja = ja && (da || __uint_as_float(((const uint2*)(a.tafel + (size_t)g * GB))[32 * halb + wo].x) > 0.f);
          if (ja && lane == 0) {
            const int k = atomicAdd(&p.zahl_w[r], 1);
            if (k < RAUM) p.weitl[r][k] = Eintrag{id, ob}; else atomicMax(&p.verloren[r], ordnung(ob));
          }
        }
      }
    }
  }
  if (lane == 0) {
    if (geprueft) atomicAdd((unsigned long long*)&p.stat[1], (unsigned long long)geprueft);
    if (ohne) atomicAdd((unsigned long long*)&p.stat[3], (unsigned long long)ohne);
  }
}

// ================================================================ Entwurf 2: Nachlesen in zwei Schritten, gleichmaessig verteilt (ersetzt kandidaten<0> bei M < 3072)
// Bisher holte sich ein Warp 32 Gruppen und las deren Saetze einzeln nacheinander, je Satz drei Wartezeiten; stehen die Uebrigen dicht beieinander, wartet alles auf wenige Warps.
// Jetzt schreibt "sammeln" alle uebrigen Plaetze in eine Liste je Zeile, "sieben" verteilt sie zu 8 oder 32 auf alle Warps, liest 8 Saetze zugleich und wechselt am Ende zur naechsten Zeile.
constexpr int SAB = GMAX / 256;      // Bloecke je Zeile fuer "sammeln": jeder Faden sieht eine Gruppe
constexpr int NT = 8;                // Saetze, die ein Warp zugleich liest
constexpr int KW = K / 8 + 3;        // Worte hinter den Vorzeichen: K-Teil, dann f, e, sk

__global__ void __launch_bounds__(256) sammeln(Arg a, int kap) {
  Puffer& p = *a.p;
  const int r = blockIdx.x / SAB, t = threadIdx.x, lane = t & 31, g = (int)(blockIdx.x % SAB) * 256 + t, ga = g - lane;
  if (!p.z[r].aktiv) return;
  const uint64_t b = p.best[r], key = g < a.gruppen ? p.gkey[r][g] : 0ull;
  const float gz = b ? zurueck((uint32_t)(b >> 32)) : -INFINITY, gr = key ? zurueck((uint32_t)(key >> 32)) : -INFINITY;
  uint32_t mg = __ballot_sync(0xFFFFFFFFu, gr > gz);
  const uint32_t md = __ballot_sync(0xFFFFFFFFu, abgelegt(key));
  uint32_t* const liste = (uint32_t*)p.weitl + (size_t)r * kap;
  if (lane == 0 && (mg & ~md)) atomicAdd((unsigned long long*)&p.stat[3], (unsigned long long)__popc(mg & ~md));
  while (mg) {
    int gs[4]; float o[8];                               // bis zu vier Gruppen zugleich, 8 Werte je Faden
#pragma unroll
    for (int i = 0; i < 4; i++) {
      gs[i] = mg ? __ffs(mg) - 1 : -1;
      if (mg) mg &= mg - 1u;
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int h = 0; h < 2; h++)
        o[2 * i + h] = gs[i] < 0 ? -INFINITY : ((md >> gs[i]) & 1u) ? p.o[r][(ga + gs[i]) * GT + 32 * h + lane] : INFINITY;   // nicht abgelegt: alle 64 nachlesen
    uint32_t mk = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) mk |= (uint32_t)(o[j] > gz) << j;
    const int z = __popc(mk);
    int vor = z;
    for (int d = 1; d < 32; d <<= 1) { const int y = __shfl_up_sync(0xFFFFFFFFu, vor, d); if (lane >= d) vor += y; }
    const int summe = __shfl_sync(0xFFFFFFFFu, vor, 31);
    if (!summe) continue;
    int an = 0;
    if (lane == 0) an = atomicAdd(&p.liste_n[r], summe);
    int wo = __shfl_sync(0xFFFFFFFFu, an, 0) + vor - z;
#pragma unroll
    for (int j = 0; j < 8; j++)
      if ((mk >> j) & 1u) { if (wo < kap) liste[wo] = (uint32_t)((ga + gs[j >> 1]) * GT + 32 * (j & 1) + lane); wo++; }
  }
}

__global__ void __launch_bounds__(128) sieben(Arg a, int kap) {
  __shared__ float h[D], hka[KF];
  __shared__ int q[D / 4], s_n[NSIEB], s_frei[NSIEB];
  Puffer& p = *a.p;
  const int t = threadIdx.x, lane = t & 31;
  int gelesen = 0, geprueft = 0;
  if (t < NSIEB) { const int n = t < a.nz && p.z[t].aktiv ? p.liste_n[t] : 0; s_n[t] = n > kap ? 0 : n; }   // uebergelaufen: "kandidaten" macht die ganze Zeile
  while (true) {
    __syncthreads();
    if (t < NSIEB) s_frei[t] = s_n[t] > 0 && *(volatile int*)&p.holen5[t] < s_n[t];
    __syncthreads();
    int r = -1;
    for (int i = 0; i < a.nz && r < 0; i++) { const int c = (int)((blockIdx.x + i) % a.nz); if (s_frei[c]) r = c; }
    if (r < 0) break;
    const Zeile z = p.z[r];
    const int rr = r < a.n ? r : r - a.n, zahl = s_n[r], happen = zahl > GENAU_BLOECKE * 4 * NT * 2 ? 32 : NT;
    const uint16_t* hg = a.h + (size_t)rr * a.h_schritt;
    const uint32_t* const liste = (const uint32_t*)p.weitl + (size_t)r * kap;
    const uint32_t ra = rausch_anfang(z.seed, z.pos);
    __syncthreads();                                     // alle haben s_frei gelesen
    for (int i = t; i < D; i += 128) h[i] = bf(hg[i]);
    for (int i = t; i < D / 4; i += 128) q[i] = p.qb[rr][i];
    for (int i = t; i < K; i += 128) hka[i] = p.hka[rr][i];
    __syncthreads();
    int qr[24]; float hr[8];
#pragma unroll
    for (int i = 0; i < 24; i++) qr[i] = q[(lane + 32 * (i >> 3)) * 8 + (i & 7)];
#pragma unroll
    for (int n = 0; n < 8; n++) hr[n] = K && lane < K / 8 ? hka[(lane * 8 + n) % KF] : 0.f;
    while (true) {
      int s = 0;
      if (lane == 0) s = atomicAdd(&p.holen5[r], happen);
      s = __shfl_sync(0xFFFFFFFFu, s, 0);
      if (s >= zahl) break;
      const int mein = lane < happen && s + lane < zahl ? (int)liste[s + lane] : -1;   // Faden i traegt Eintrag i
      const int id = mein >= 0 ? tok(a, mein) : -1;
      const float tg = z.temp > 0.f && mein >= 0 ? z.temp * gumbel(ra, (uint32_t)id) : 0.f;
      const bool darf = mein >= 0 && id != z.vorab && erlaubt(a, rr, id);
      for (int ab = 0; ab < happen; ab += NT) {
        const int erster = __shfl_sync(0xFFFFFFFFu, mein, ab);
        if (erster < 0) break;
        uint32_t w[NT][3], kw[NT];
#pragma unroll
        for (int j = 0; j < NT; j++) {                   // alle 8 Saetze anfordern, erst danach rechnen
          const int pl = __shfl_sync(0xFFFFFFFFu, mein, ab + j);
          const uint32_t* sz = (const uint32_t*)(a.satz + (size_t)(pl >= 0 ? pl : erster) * SATZ);
#pragma unroll
          for (int i = 0; i < 3; i++) w[j][i] = sz[lane + 32 * i];
          kw[j] = lane < KW ? sz[96 + lane] : 0u;
        }
        uint32_t bo = 0;
        if (lane == 0) bo = (uint32_t)(*(volatile uint64_t*)&p.best[r] >> 32);
        int acc = 0; float tk = 0.f, f = 0.f, e = 0.f, sk = 0.f;
#pragma unroll
        for (int j = 0; j < NT; j++) {
          int c = 0; float y = 0.f;
#pragma unroll
          for (int i = 0; i < 24; i++) c = __dp4a((int)((w[j][i >> 3] >> (i & 7)) & 0x01010101u), qr[i], c);
          if (K) {
#pragma unroll
            for (int n = 0; n < 8; n++) y = fmaf((float)((kw[j] >> (4 * n)) & 15u), hr[n], y);
          }
          for (int o = 16; o; o >>= 1) { c += __shfl_xor_sync(0xFFFFFFFFu, c, o); if (K) y += __shfl_xor_sync(0xFFFFFFFFu, y, o); }
          const float fj = __uint_as_float(__shfl_sync(0xFFFFFFFFu, kw[j], K / 8)), ej = __uint_as_float(__shfl_sync(0xFFFFFFFFu, kw[j], K / 8 + 1)),
                      sj = __uint_as_float(__shfl_sync(0xFFFFFFFFu, kw[j], K / 8 + 2));
          if (lane == ab + j) { acc = c; tk = y; f = fj; e = ej; sk = sj; }
        }
        float gz = __uint_as_float(0xFF800000u);
        bo = __shfl_sync(0xFFFFFFFFu, bo, 0);
        if (bo) gz = zurueck(bo);
        const float u = e * z.norm, v = sk * z.nk;
        float zu;
        asm("sqrt.approx.f32 %0, %1;" : "=f"(zu) : "f"(u * u + v * v));    // Fehler unter 1e-6, die Marge hat 2 % Zuschlag
        const float ob = f * z.delta * (2.f * (float)acc - z.summe) + (K ? sk * (tk - z.ck) : 0.f) + zu + tg;
        const bool dran = lane >= ab && lane < ab + NT && mein >= 0;
        geprueft += __popc(__ballot_sync(0xFFFFFFFFu, dran));
        for (uint32_t m = __ballot_sync(0xFFFFFFFFu, dran && darf && f > 0.f && ob > gz); m; m &= m - 1u) {
          const int wer = __ffs(m) - 1, idw = __shfl_sync(0xFFFFFFFFu, id, wer);
          const float obw = __shfl_sync(0xFFFFFFFFu, ob, wer), tgw = __shfl_sync(0xFFFFFFFFu, tg, wer);
          if (obw <= gz) continue;                       // ein Nachbar aus demselben Schub liegt schon darueber
          const float wz = genau_wert(a.zeilen + (size_t)idw * D, h, lane) - z.mitte;
          gelesen++;
          if (wz == wz) {
            gz = fmaxf(gz, wz + tgw);
            if (lane == 0) atomicMax((unsigned long long*)&p.best[r], (unsigned long long)schluessel(wz + tgw, idw));
          }
        }
      }
    }
  }
  if (lane == 0) {
    if (gelesen) atomicAdd((unsigned long long*)&p.stat[2], (unsigned long long)gelesen);
    if (geprueft) atomicAdd((unsigned long long*)&p.stat[1], (unsigned long long)geprueft);
  }
}

// min_p: Der groesste Wert steht in best[n + r]. Liegt der Sieger des Rennens unter der Grenze, sucht ein zweiter Durchgang den Besten unter den Zulaessigen
__global__ void __launch_bounds__(256) zwischen(Arg a) {
  Puffer& p = *a.p;
  const int r = threadIdx.x;
  if (r >= a.n || !p.z[r].minp || !p.best[r] || !p.best[a.n + r]) return;
  const Zeile z = p.z[r];
  const float hoch = zurueck((uint32_t)(p.best[a.n + r] >> 32)), grenze = hoch + z.zuschlag;
  const int id = token_aus(p.best[r]), id2 = token_aus(p.best[a.n + r]);
  const uint32_t ra = rausch_anfang(z.seed, z.pos);
  p.mpgrenze[r] = grenze;
  if (id == id2) return;                                 // der groesste Wert selbst hat gewonnen
  if (zurueck((uint32_t)(p.best[r] >> 32)) - z.temp * gumbel(ra, (uint32_t)id) >= grenze) return;
  p.best3[r] = schluessel(hoch + z.temp * gumbel(ra, (uint32_t)id2), id2);
  p.zweit[r] = 1;
}

// ================================================================ Weg ueber fertige Bewertungen (Temperatur, Strafen, Masken, min_p schon angewandt)
__global__ void __launch_bounds__(256) voll_vorbereiten(Arg a) {
  Puffer& p = *a.p;
  const int r = threadIdx.x;
  if (r >= a.n) return;
  const int an = a.index ? (int)lies(a.index, r, a.index64) : r;
  const bool heiss = a.temperatur && a.temperatur[an] > 0.f;
  leere_zeile(p, r);
  Zeile z{};
  z.temp = heiss ? 1.f : 0.f; z.weit = (a.kand_tok && heiss) ? -a.rand : 0.f; z.aktiv = !(a.gesperrt && a.gesperrt[r]); z.vorab = -1;
  z.seed = a.seeds ? a.seeds[an] : 0; z.pos = a.pos ? lies(a.pos, r, a.pos64) : 0;
  p.z[r] = z;
}
// RUNDE 0: Sieger. RUNDE 1 (nur mit Listen, nur breite Zeilen): alles einsammeln, was hoechstens `rand` darunter liegt.
template <int RUNDE>
__global__ void __launch_bounds__(256) voll(Arg a) {
  const int r = blockIdx.x / TEILE, t = threadIdx.x, von = blockIdx.x % TEILE * (VOK / TEILE);
  Puffer& p = *a.p;
  const Zeile z = p.z[r];
  if (!z.aktiv || (RUNDE && !p.breit[r])) return;
  const uint32_t ra = rausch_anfang(z.seed, z.pos);
  const float ab = RUNDE ? p.ab[r] : 0.f;
  const size_t zeile = (size_t)r * a.bewertungen_schritt;
  unsigned long long eig = 0;
  for (int id = von + t; id < von + VOK / TEILE; id += 256) {
    const float l = a.fp32 ? ((const float*)a.bewertungen)[zeile + id] : bf(((const uint16_t*)a.bewertungen)[zeile + id]);
    if (!(l > -INFINITY)) continue;              // gesperrtes Token oder NaN
    const float w = z.temp > 0.f ? l + gumbel(ra, (uint32_t)id) : l;
    if (RUNDE == 0) { const unsigned long long s = schluessel(w, id); eig = s > eig ? s : eig; }
    else if (w >= ab) merke(p, r, id, l);
  }
  if (RUNDE == 0) {
    for (int o = 16; o; o >>= 1) { const unsigned long long s = __shfl_xor_sync(0xFFFFFFFFu, eig, o); eig = s > eig ? s : eig; }
    if ((t & 31) == 0 && eig) atomicMax((unsigned long long*)&p.best[r], eig);
  }
}

// ================================================================ 4. abschluss: DIE Pruefregel. Sieger je Zeile, Annahme je Anfrage
__global__ void __launch_bounds__(256) abschluss(Arg a) {
  __shared__ unsigned long long bs[NMAX];
  __shared__ int s_an[NMAX], s_sperre[NMAX];
  Puffer& p = *a.p;
  const int t = threadIdx.x;
  if (t < NMAX) bs[t] = 0, s_an[t] = s_sperre[t] = 0;
  __syncthreads();
  if (t < a.n) { bs[t] = p.zweit[t] ? p.best3[t] : p.best[t];
    p.siegtok[t] = token_aus(bs[t]); }
  __syncthreads();
  auto wer = [&](int r) -> int64_t { return bs[r] ? (int64_t)token_aus(bs[r]) : 0; };
  if (t < a.n) {
    p.siegwert[t] = bs[t] ? zurueck((uint32_t)(bs[t] >> 32)) : INFINITY;   // ohne Sieger bleibt die Liste leer
    p.breit[t] = !a.cu && a.kand_tok && p.z[t].aktiv && p.z[t].temp > 0.f && bs[t];
    if (bs[t]) p.ab[t] = p.siegwert[t] + p.z[t].weit;
    if (a.sieger) a.sieger[t] = wer(t);
    if (!a.cu) a.aus[t] = wer(t);
  }
  __syncthreads();
  if (a.cu && t < a.anfragen) {
    const int c0 = (int)lies(a.cu, t, a.cu64), m = (int)lies(a.cu, t + 1, a.cu64) - c0;
    int zahl = 0;
    for (int j = 0; j < m; j++) {
      const int64_t s = wer(c0 + j);
      if (j < a.spalten) a.aus[(size_t)t * a.spalten + j] = s;
      zahl = j + 1;
      if (j == m - 1 || !a.entwurf || s != lies(a.entwurf, c0 + j + 1, a.entwurf64)) break;
      if (a.gesperrt && a.gesperrt[c0 + j + 1]) { s_sperre[t] = 1; break; }   // richtig geraten, aber dahinter ist nichts gerechnet
    }
    for (int j = zahl; j < a.spalten; j++) a.aus[(size_t)t * a.spalten + j] = 0;
    if (a.aus_zahl) a.aus_zahl[t] = zahl;
    s_an[t] = zahl - 1;
    if (a.kand_tok && a.entwurf)                 // Zeugen: Zeilen hinter dem ersten falschen Entwurf, selbst mit echtem Token gerechnet
      for (int j = zahl; j < m; j++)
        p.breit[c0 + j] = p.z[c0 + j].aktiv && p.z[c0 + j].temp > 0.f && bs[c0 + j] && lies(a.entwurf, c0 + j, a.entwurf64) >= 0;
  }
  __syncthreads();
  if (t == 0) {
    for (int r = 0; r < a.n; r++) {
      p.stat[0] += p.z[r].aktiv; p.stat[4] += p.z[r].aktiv && bs[r] == 0; p.stat[5] += p.breit[r]; p.stat[11] += p.zweit[r];
    }
    if (a.cu && a.entwurf) { p.stat[8] += a.anfragen; for (int i = 0; i < a.anfragen; i++) { p.stat[9] += s_an[i]; p.stat[10] += s_sperre[i]; } }
  }
}

// ================================================================ 5. stufe: wie tief darf die breite Liste reichen?
// Alles mit oberer Schranke ueber Sieger + Tiefe steht in der Liste. Die Zahl haengt nur von den Zahlen ab, nicht von der Reihenfolge der Bloecke.
__global__ void __launch_bounds__(256) stufe(Arg a) {
  __shared__ int s_zahl[4];
  Puffer& p = *a.p;
  const int r = blockIdx.x, t = threadIdx.x;
  if (!p.breit[r]) return;
  const Zeile z = p.z[r];
  if (p.zweit[r]) { if (t == 0) p.breit[r] = 0; return; }   // Sieger gewechselt: Die Listen gelten fuer den alten
  const int n2 = p.zahl_w[r] < RAUM ? p.zahl_w[r] : RAUM;
  const float S = p.siegwert[r], ab[4] = {S + z.weit, S + .75f * z.weit, S + .5f * z.weit, S + .25f * z.weit};
  int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  auto zaehle = [&](const Eintrag* l, int m) {
    for (int i = t; i < m; i += 256) { const float o = l[i].wert; c0 += o >= ab[0]; c1 += o >= ab[1]; c2 += o >= ab[2]; c3 += o >= ab[3]; }
  };
  zaehle(p.weitl[r], n2);
  if (t < 4) s_zahl[t] = 0;
  __syncthreads();
  atomicAdd(&s_zahl[0], c0); atomicAdd(&s_zahl[1], c1); atomicAdd(&s_zahl[2], c2); atomicAdd(&s_zahl[3], c3);
  __syncthreads();
  if (t == 0) {
    int k = 0;
    while (k < 4 && (s_zahl[k] > LESE_MAX || (p.verloren[r] && p.verloren[r] >= ordnung(ab[k])))) k++;
    if (k == 4) { p.breit[r] = 0; atomicAdd((unsigned long long*)&p.stat[12], 1ull); }
    else { p.ab[r] = ab[k]; if (k) atomicAdd((unsigned long long*)&p.stat[13], 1ull); }
  }
}

// ================================================================ nachlesen: breite Listen auffuellen
__global__ void __launch_bounds__(128) nachlesen(Arg a) {
  __shared__ float h[D];
  Puffer& p = *a.p;
  const int r = blockIdx.x % a.n, t = threadIdx.x, lane = t & 31;
  if (!p.breit[r]) return;
  const Zeile z = p.z[r];
  const int menge = p.zahl_w[r] < RAUM ? p.zahl_w[r] : RAUM;
  const uint16_t* hg = a.h + (size_t)r * a.h_schritt;
  for (int i = t; i < D; i += 128) h[i] = bf(hg[i]);
  const float ab = p.ab[r];
  const uint32_t ra = rausch_anfang(z.seed, z.pos);
  int gelesen = 0;
  __syncthreads();
  while (true) {
    int s = 0;
    if (lane == 0) s = atomicAdd(&p.holen3[r], 32);
    s = __shfl_sync(0xFFFFFFFFu, s, 0);
    if (s >= menge) break;
    // 32 Eintraege auf einmal ansehen: Die meisten fallen schon an der oberen Schranke weg
    const int c = s + lane;
    Eintrag e{-1, 0.f};
    if (c < menge) e = p.weitl[r][c];
    for (uint32_t m = __ballot_sync(0xFFFFFFFFu, e.id >= 0 && e.wert >= ab); m; m &= m - 1u) {   // id < 0: schon genau bekannt
      const int id = __shfl_sync(0xFFFFFFFFu, e.id, __ffs(m) - 1);
      const float wz = genau_wert(a.zeilen + (size_t)id * D, h, lane) - z.mitte;
      gelesen++;
      if (lane == 0 && wz + z.temp * gumbel(ra, (uint32_t)id) >= ab + 1e-4f * z.weit) merke(p, r, id, wz);   // weit < 0: ein Hauch mehr, genau trennt erst "auswahl"
    }
  }
  if (lane == 0 && gelesen) atomicAdd((unsigned long long*)&p.stat[7], (unsigned long long)gelesen);
}

// ================================================================ 6. auswahl: die 64 besten je Zeile, sortiert, und die Schranke fuer den Rest
__global__ void __launch_bounds__(256) auswahl(Arg a) {
  __shared__ int s_teil[8], s_n;
  __shared__ uint32_t s_ord[KAND], s_rest;
  __shared__ int s_id[KAND];
  __shared__ float s_wert[KAND];
  Puffer& p = *a.p;
  const int r = blockIdx.x, t = threadIdx.x, m = p.zahl2[r];
  const Zeile z = p.z[r];
  const uint32_t ra = rausch_anfang(z.seed, z.pos), unterste = ordnung(p.ab[r]);
  if (!p.breit[r] || m > TREFF) {                // nur der Sieger; nichts Zulaessiges liegt ueber ihm, also ist er selbst die Schranke
    const float S = p.siegwert[r], T = z.temp > 0.f ? z.temp : 1.f;
    const bool hat = z.aktiv && S != INFINITY;
    if (t < KAND) {
      a.kand_tok[(size_t)r * KAND + t] = hat && t == 0 ? p.siegtok[r] : -1;
      a.kand_wert[(size_t)r * KAND + t] = hat && t == 0 ? (S - (z.temp > 0.f ? z.temp * gumbel(ra, (uint32_t)p.siegtok[r]) : 0.f) + z.mitte) / T : -INFINITY;
    }
    if (t == 0) { a.kand_zahl[r] = hat; a.kand_schranke[r] = hat ? (S + z.mitte) / T : INFINITY; }
    return;
  }
  uint32_t* rang = p.rang[r];
  for (int c = t; c < m; c += 256) {
    const Eintrag e = p.treffer[r][c];
    const uint32_t o = ordnung(e.wert + z.temp * gumbel(ra, (uint32_t)e.id));
    rang[c] = e.wert == e.wert && e.wert >= p.mpgrenze[r] && o >= unterste ? o : 0u;
  }
  auto zaehle = [&](uint32_t ab) {               // wie viele Eintraege liegen bei `ab` oder darueber
    int c = 0;
    for (int i = t; i < m; i += 256) c += rang[i] >= ab;
    for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xFFFFFFFFu, c, o);
    __syncthreads();
    if ((t & 31) == 0) s_teil[t >> 5] = c;
    __syncthreads();
    int s = 0;
    for (int i = 0; i < 8; i++) s += s_teil[i];
    return s;
  };
  __syncthreads();
  uint32_t ab = 1u;
  if (m > KAND && zaehle(1u) > KAND) {
    uint32_t lo = 1u, hi = 0xFFFFFFFFu;          // lo: zu viele, hi: passt
    while (hi - lo > 1u) { const uint32_t mi = lo + (hi - lo) / 2u; if (zaehle(mi) > KAND) lo = mi; else hi = mi; }
    ab = hi;
  }
  __syncthreads();
  if (t == 0) { s_n = 0; s_rest = 0; }
  __syncthreads();
  uint32_t rest = 0;
  for (int c = t; c < m; c += 256) {
    const uint32_t o = rang[c];
    if (o >= ab) { const int k = atomicAdd(&s_n, 1); s_ord[k] = o; s_id[k] = p.treffer[r][c].id; s_wert[k] = p.treffer[r][c].wert; }
    else rest = o > rest ? o : rest;
  }
  if (rest) atomicMax(&s_rest, rest);
  __syncthreads();
  const float teiler = z.temp > 0.f ? z.temp : 1.f;
  int32_t* tok = a.kand_tok + (size_t)r * KAND;
  float* wert = a.kand_wert + (size_t)r * KAND;
  if (t < KAND) {
    if (t < s_n) {                               // Platz = wie viele sind besser; so ist die Reihenfolge von Lauf zu Lauf gleich
      int platz = 0;
      for (int i = 0; i < s_n; i++) platz += s_ord[i] > s_ord[t] || (s_ord[i] == s_ord[t] && s_id[i] < s_id[t]);
      tok[platz] = s_id[t]; wert[platz] = (s_wert[t] + z.mitte) / teiler;
    } else { tok[t] = -1; wert[t] = -INFINITY; }
  }
  if (t == 0) {
    const uint32_t o = s_rest > unterste ? s_rest : unterste;
    const float s = zurueck(o);
    a.kand_zahl[r] = s_n;
    a.kand_schranke[r] = (s + z.mitte) / teiler;
    if (s_n) {
      uint32_t kl = 0xFFFFFFFFu;
      for (int i = 0; i < s_n; i++) kl = s_ord[i] < kl ? s_ord[i] : kl;
      if (o > kl) atomicAdd((unsigned long long*)&p.stat[6], 1ull);
    }
  }
}

__global__ void rauschen(const int64_t* seed, const int64_t* pos, const int64_t* tok, float* aus, int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) aus[i] = gumbel(rausch_anfang(seed[i], pos[i]), (uint32_t)tok[i]);
}

template <int NG> cudaError_t starte_grob(const Arg& a, cudaStream_t s) {
  const size_t smem = (size_t)(KS + MS) * NG * 256 + (size_t)NG * 8 * sizeof(Spalte);
  static bool gesetzt = false;
  if (!gesetzt) {
    const cudaError_t e = cudaFuncSetAttribute(grob<NG>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) return e;
    gesetzt = true;
  }
  grob<NG><<<(a.gruppen + 8 * GJW - 1) / (8 * GJW), 256, smem, s>>>(a);
  return cudaGetLastError();
}
}  // namespace

extern "C" {
int gx_sieb_arg_bytes() { return (int)sizeof(Arg); }
int gx_sieb_arg_rand() { return (int)offsetof(Arg, rand); }
long long gx_sieb_puffer_bytes() { return (long long)sizeof(Puffer); }
long long gx_sieb_stat_versatz() { return (long long)offsetof(Puffer, stat); }
int gx_sieb_zeilen_max() { return NSIEB; }
int gx_rennen_zeilen_max() { return NMAX; }
int gx_sieb_k() { return K; }
int gx_sieb_m() { return M; }
int gx_sieb_gruppe_bytes() { return GB; }
int gx_sieb_satz_bytes() { return SATZ; }
// Lage der Zwischenwerte fuer die Probe: 0 gkey, 1 o, 2 hk, 3 qm, 4 qb, 5 z, 6 best
long long gx_sieb_lage(int was) {
  const long long l[] = {(long long)offsetof(Puffer, gkey), (long long)offsetof(Puffer, o), (long long)offsetof(Puffer, hk), (long long)offsetof(Puffer, qm),
                         (long long)offsetof(Puffer, qb), (long long)offsetof(Puffer, z), (long long)offsetof(Puffer, best)};
  return was >= 0 && was < 7 ? l[was] : -1;
}

// Wunsch-Aufteilung von L1 und gemeinsamem Speicher in Prozent (-1: Vorgabe des Treibers), fuer ALLE Kerne dieser Datei.
int gx_sieb_aufteilung(int prozent) {
  const cudaFuncAttribute w = cudaFuncAttributePreferredSharedMemoryCarveout;
  int rc = 0;
  auto setze = [&](auto kern) { if (!rc) rc = (int)cudaFuncSetAttribute(kern, w, prozent); };
  setze(haupt); setze(rest); setze(vorbereiten); setze(grob<1>); setze(grob<2>); setze(grob<3>); setze(grob<4>); setze(spitze);
  setze(sammeln); setze(sieben); setze(kandidaten<0>); setze(kandidaten<1>); setze(kandidaten<2>); setze(zwischen); setze(abschluss); setze(stufe); setze(nachlesen); setze(auswahl);
  setze(voll_vorbereiten); setze(voll<0>); setze(voll<1>);
  return rc;
}

// Beide Laeufe: a zeigt auf ein ausgefuelltes Arg. Rueckgabe: CUDA-Fehlernummer, -1 bei falschen Groessen (mit min_p hoechstens NSIEB / 2 Zeilen).
// Fester Ablauf ohne Lesen auf der CPU, deshalb auch in einer Graphaufnahme zulaessig. bis: nur fuer die Probe, haelt nach so vielen Kernen an.
int gx_sieb_lauf_bis(const void* arg, void* stream, int bis) {
  Arg a = *(const Arg*)arg;
  a.nz = a.minp ? 2 * a.n : a.n;
  if (a.n < 1 || a.nz > NSIEB || a.gruppen < 1 || a.gruppen > GMAX || (a.cu && a.anfragen > 256)) return -1;
  cudaStream_t s = (cudaStream_t)stream;
  if (K) { haupt<<<a.n * HT, 256, 0, s>>>(a); rest<<<a.n * HT, 192, 0, s>>>(a); }
  if (bis == 1) return (int)cudaGetLastError();
  vorbereiten<<<a.nz, 256, 0, s>>>(a);
  if (bis == 2) return (int)cudaGetLastError();
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return (int)e;
  switch ((a.nz + 7) / 8) {
    case 1: e = starte_grob<1>(a, s); break;
    case 2: e = starte_grob<2>(a, s); break;
    case 3: e = starte_grob<3>(a, s); break;
    default: e = starte_grob<4>(a, s); break;
  }
  if (e != cudaSuccess || bis == 3) return (int)e;
  spitze<<<a.nz * TEIL, 256, 0, s>>>(a);
  if (bis == 4) return (int)cudaGetLastError();
  if (M < D) {
    const int kap = listen_platz(a.nz);
    sammeln<<<a.nz * SAB, 256, 0, s>>>(a, kap);
    sieben<<<GENAU_BLOECKE, 128, 0, s>>>(a, kap);
    if (kap < VOK) kandidaten<0><<<GENAU_BLOECKE, 128, 0, s>>>(a);   // nur fuer Zeilen, deren Liste ueberlief
  } else kandidaten<0><<<GENAU_BLOECKE, 128, 0, s>>>(a);
  if (a.minp) {                                          // kehrt sofort zurueck, wenn keine Zeile ihn braucht; ob, weiss nur die GPU
    zwischen<<<1, 256, 0, s>>>(a);
    kandidaten<1><<<GENAU_BLOECKE, 128, 0, s>>>(a);
  }
  if (bis == 5) return (int)cudaGetLastError();
  abschluss<<<1, 256, 0, s>>>(a);
  if (a.kand_tok) {
    kandidaten<2><<<GENAU_BLOECKE, 128, 0, s>>>(a);
    stufe<<<a.n, 256, 0, s>>>(a);
    nachlesen<<<GENAU_BLOECKE, 128, 0, s>>>(a);
    auswahl<<<a.n, 256, 0, s>>>(a);
  }
  return (int)cudaGetLastError();
}
int gx_sieb_lauf(const void* arg, void* stream) { return gx_sieb_lauf_bis(arg, stream, 0); }

int gx_rennen_voll(const void* arg, void* stream) {
  Arg a = *(const Arg*)arg;
  if (a.n < 1 || a.n > NMAX || !a.bewertungen || (a.cu && a.anfragen > 256)) return -1;
  cudaStream_t s = (cudaStream_t)stream;
  voll_vorbereiten<<<1, 256, 0, s>>>(a);
  voll<0><<<a.n * TEILE, 256, 0, s>>>(a);
  abschluss<<<1, 256, 0, s>>>(a);
  if (a.kand_tok) {
    voll<1><<<a.n * TEILE, 256, 0, s>>>(a);
    auswahl<<<a.n, 256, 0, s>>>(a);
  }
  return (int)cudaGetLastError();
}

int gx_rauschen(const void* seed, const void* pos, const void* tok, void* aus, int n, void* stream) {
  rauschen<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>((const int64_t*)seed, (const int64_t*)pos, (const int64_t*)tok, (float*)aus, n);
  return (int)cudaGetLastError();
}
}
