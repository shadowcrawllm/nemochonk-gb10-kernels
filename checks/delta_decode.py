"""Delta-Schicht beim Schreiben: heutiger Weg (Tore einzeln, Auffaechern, Kopie) gegen den verschmolzenen Kern. Bitvergleich von Ausgabe und Zustand, Zeit. Kuenstliche Eingaben. PYTHONPATH=/work/src-einlesen"""
import statistics as st, time, torch
from vllm.models.mistral.mistral_large5.nvidia import gdp
from vllm.models.mistral.mistral_large5.nvidia.gdp_decode_triton import try_gdp_decode_triton
d = "cuda"; H, U, K, V = 24, 3, 128, 64; torch.manual_seed(3); print("Quelle", gdp.__file__); alles = True
with torch.inference_mode():
    a_log = torch.randn(H, device=d, dtype=torch.bfloat16); dt = torch.randn(H, device=d, dtype=torch.bfloat16)
    for seqs, w in ((1, 1), (1, 3), (2, 3), (8, 3), (8, 1), (16, 3)):
        for lb in (None, -8.0):
            z = {0: [], 1: []}; gleich = 0; mo = ms = 0.0
            for i in range(24):
                n = seqs * w; q = torch.randn(n, H, K, device=d, dtype=torch.bfloat16) * 2; k = torch.randn(n, H, U, K, device=d, dtype=torch.bfloat16) * 2; v = torch.randn(n, H, U, V, device=d, dtype=torch.bfloat16) * 2
                dec = torch.randn(n, H, device=d, dtype=torch.bfloat16) * 4; bl = torch.randn(n, H, U, device=d, dtype=torch.bfloat16) * 4
                s0 = torch.randn(1 + 2 * n, H, V, K, device=d, dtype=torch.float32); idx = (1 + torch.randperm(2 * n, device=d)[:n]).view(seqs, w).to(torch.int32); loc = torch.arange(0, n + 1, w, device=d, dtype=torch.int32)
                acc = torch.randint(1, w + 1, (seqs,), device=d, dtype=torch.int32) if w > 1 else None; s1, s2 = s0.clone(), s0.clone(); o1, o2 = torch.zeros(n, H, V, device=d, dtype=torch.bfloat16), torch.zeros(n, H, V, device=d, dtype=torch.bfloat16)
                def alt():
                    g = gdp.compute_log_decay(a_log, dec, dt, lb); o1.copy_(gdp.gated_delta_net_decode(q, k, v, g, bl.float().sigmoid(), s1, idx, loc, acc))
                def neu(): assert try_gdp_decode_triton(q, k, v, dec, bl, s2, idx, loc, acc, o2, a_log=a_log, dt_bias=dt, decay_lower_bound=lb), "Kern lehnt die Form ab"
                for j, f in ((0, alt), (1, neu)) if i % 2 else ((1, neu), (0, alt)):
                    torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); z[j].append((time.perf_counter() - t) * 1e6)
                gleich += torch.equal(o1, o2) and torch.equal(s1, s2); mo = max(mo, (o1.float() - o2.float()).abs().max().item()); ms = max(ms, (s1 - s2).abs().max().item())
            alles &= gleich == 24; print(f"{seqs} Folgen x {w} Tokens, Grenze {lb}: bitgleich {gleich}/24, groesste Abweichung Ausgabe {mo:.2e} Zustand {ms:.2e}; mit Startkosten {st.median(z[0][4:]):.0f} -> {st.median(z[1][4:]):.0f} us", flush=True)
print("ALLES BITGLEICH" if alles else "NICHT BITGLEICH")
