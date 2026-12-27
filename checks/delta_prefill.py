"""Eine Delta-Schicht beim Einlesen: Weg von heute gegen CONV_PACK+ZERO_COPY, gleiche Eingaben. Laeuft gegen /work/src-einlesen.
Misst Abweichung (auch heute gegen heute) und Zeit. Kuenstliche Eingaben, keine Modellgewichte."""
import os, time, statistics as st, torch
from types import SimpleNamespace as NS
S = ("VLLM_ML5_GDP_PREFILL_CONV_PACK", "VLLM_ML5_GDP_PREFILL_ZERO_COPY")
for s in S: os.environ[s] = "0"
import vllm.envs as envs
from vllm.models.mistral.mistral_large5.nvidia import gdp
from vllm.models.mistral.mistral_large5.nvidia.gdp_prefill_conv_pack import conv_pack_prefill, CHANNELS
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata
print("Quelle", gdp.__file__); d = "cuda"; H, U, K, V = 24, 3, 128, 64; torch.manual_seed(7)
def schalter(an):
    for s in S: os.environ[s] = "1" if an else "0"
    assert envs.VLLM_ML5_GDP_PREFILL_ZERO_COPY == an
def eingaben(L):
    n = sum(L); st_ = torch.tensor([0] + list(torch.tensor(L).cumsum(0)), dtype=torch.int32)
    nd, bp, tp = compute_causal_conv1d_metadata(st_, device=torch.device(d)); m = len(L)
    meta = NS(non_spec_state_indices_tensor=torch.arange(1, m + 1, device=d, dtype=torch.int32), non_spec_query_start_loc=st_.to(d), has_initial_state=torch.tensor([i % 2 == 0 for i in range(m)], device=d),
              nums_dict=nd, batch_ptr=bp, token_chunk_offset_ptr=tp, num_decode_tokens=0, num_prefills=m)
    return NS(n=n, m=m, meta=meta, x=torch.randn(n, CHANNELS, device=d, dtype=torch.bfloat16) * 1.5, w=torch.randn(CHANNELS, 4, device=d, dtype=torch.bfloat16) * .5,
              conv=torch.randn(m + 1, CHANNELS, 3, device=d, dtype=torch.bfloat16), s=torch.randn(m, H, V, K, device=d, dtype=torch.float32) * .1,
              g=-torch.rand(n, H, device=d) * .02, b=torch.rand(n, H, U, device=d) * .9)
def lauf(e, neu):
    schalter(neu); conv = e.conv.clone(); s = e.s.clone(); M = e.meta; torch.cuda.synchronize(); a = time.perf_counter()
    split = lambda y: (lambda q, k, v: (q.view(e.n, H, K), k.view(e.n, H, U, K), v.view(e.n, H, U, V)))(*y.split([H * K, H * U * K, H * U * V], -1))
    if neu:
        p = conv_pack_prefill(e.x, e.w, conv, M); assert p is not None, "CONV_PACK greift nicht"
        q, k, v = split(e.x); out = torch.empty(e.n, H, V, device=d, dtype=torch.bfloat16)
        o, f = gdp.gated_delta_net_prefill(q, k, v, e.g, e.b, s, M.non_spec_query_start_loc, packed_qkv=p, core_attn_out=out.view(-1))
    else:
        y = causal_conv1d_fn(e.x.transpose(0, 1), e.w, None, activation="silu", conv_states=conv, has_initial_state=M.has_initial_state, cache_indices=M.non_spec_state_indices_tensor,
                             query_start_loc=M.non_spec_query_start_loc, metadata=M).transpose(0, 1)
        q, k, v = split(y); o, f = gdp.gated_delta_net_prefill(q, k, v, e.g, e.b, s, M.non_spec_query_start_loc)
    torch.cuda.synchronize(); return (o.float(), f.float(), conv.float()), (time.perf_counter() - a) * 1e3
def ab(a, b): return [f"{(x - y).norm().item() / max(x.norm().item(), 1e-9):.2e}" for x, y in zip(a, b)]
with torch.inference_mode():
    for L in ([8192], [7040], [1000], [7040, 1000, 151], [151, 640, 3000, 77]):
        e = eingaben(L); [lauf(e, z) for z in (0, 1, 0, 1)]
        A, B = lauf(e, 0)[0], lauf(e, 1)[0]; A2 = lauf(e, 0)[0]
        # Bezug: 1 Einheit bf16-Rundung in den Eingaben
        e2 = NS(**vars(e)); e2.x = e.x * (1 + (torch.randint(0, 2, e.x.shape, device=d, dtype=torch.int8) * 2 - 1).to(torch.bfloat16) * 2 ** -8); R = lauf(e2, 0)[0]; del e2
        print(f"{L}: Abweichung (Ausgabe, Zustand, Faltungsrest) neu/heute {ab(A, B)}, heute/heute {ab(A, A2)}, Eingabe um 1 Rundung gestoert {ab(A, R)}, endlich {all(t.isfinite().all().item() for t in B)}")
        t = {0: [], 1: []}
        for i in range(12):
            for z in ((0, 1) if i % 2 else (1, 0)): t[z].append(lauf(e, z)[1])
        print(f"   ms heute {st.median(t[0]):.2f} ({min(t[0]):.2f}-{max(t[0]):.2f}), neu {st.median(t[1]):.2f} ({min(t[1]):.2f}-{max(t[1]):.2f}), {100 * (st.median(t[1]) / st.median(t[0]) - 1):+.1f} %", flush=True)
