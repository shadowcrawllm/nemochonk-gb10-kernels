// Zweite Expertentabelle: Humming-Ablage <-> Spaltenablage des Nullsprung-Kernels, 4 Woerter hinein, 4 Woerter heraus je Faden.
// Beide Ablagen brauchen je Experte und 16er-Gruppe g dieselben N*8 Byte am selben Ort, deshalb geht der Tausch an Ort und Stelle.
// Spaltenablage W: Wort [k][T][r], Nibble Bit 8q+4h = Zeile n = 64T+16q+8h+r.   (k = 16g + 8a + 2t + b)
// Humming H:       Wort [g][T][r*4+t][q], Nibble m = (h,a,b), je nach NATIV geradeaus oder verschraenkt.
#ifndef FKT
#define FKT __device__ __forceinline__
#endif
FKT unsigned nibble_ort(unsigned h, unsigned a, unsigned b) {
  const unsigned q = h * 4 + a * 2 + b;                 // Platz in der unverschraenkten Folge
#if NATIV
  return q;
#else
  return (q & 1) * 4 + (q >> 1);                        // Umkehrung von m -> (m%4)*2 + m/4
#endif
}
FKT void nach_humming(const unsigned (&w)[4], unsigned (&o)[4]) {   // w[2a+b]
  for (unsigned q = 0; q < 4; q++) {
    o[q] = 0;
    for (unsigned h = 0; h < 2; h++) for (unsigned i = 0; i < 4; i++)
      o[q] |= ((w[i] >> (8 * q + 4 * h)) & 15u) << (4 * nibble_ort(h, i >> 1, i & 1));
  }
}
FKT void nach_spalten(const unsigned (&o)[4], unsigned (&w)[4]) {
  for (unsigned i = 0; i < 4; i++) {
    w[i] = 0;
    for (unsigned q = 0; q < 4; q++) for (unsigned h = 0; h < 2; h++)
      w[i] |= ((o[q] >> (4 * nibble_ort(h, i >> 1, i & 1))) & 15u) << (8 * q + 4 * h);
  }
}
