# Patches

Against Mistral's vLLM fork at `16916ca8d880553d3fa46e40715654c1b6d2f2c3`. Apply in order.

| Patch | Switch | Origin |
|---|---|---|
| 0001 sm121-recipe | `VLLM_ML5_*`, `VLLM_DISABLED_KERNELS` | tonyd2wild, unchanged |
| 0002 delta-layer | `VLLM_ML5_GDP_PREFILL_CONV_PACK`, `VLLM_ML5_GDP_PREFILL_ZERO_COPY`, `VLLM_ML5_GDP_FLA_PREFILL_CHECKPOINT` (reading), `VLLM_ML5_FAST_GDP_DECODE`, `VLLM_ML5_GDP_DECODE_FUSE_GATES` (writing) | 0x666c6f |
| 0003 think-markers | none, bug fix | own |
| 0004 parser-cache | `GX_PARSER_DROP_INFO_CACHE` (on; `0` = off) | own, after 0x666c6f |
| 0005 draft-head | `GX_MTP_DRAFT_VOCAB`, `GX_MTP_DRAFT_VOCAB_IDS` | own, idea known as FR-Spec |
| 0006 zero-skip | `GX_NULLSPRUNG` ("zero skip"), `GX_NULLSPRUNG_MAX`, `_V`, `_B3` (rows up to which the split kernel runs, look-ahead, groups per row; empty = off), `_DICHT`, `_ERSATZ`, `_PFAD` (module path) | own |
| 0007 search-16-heads | none | own |
| 0008 search-4-heads | `GX_LESEKOPF` ("read head"), `GX_LESEKOPF_AB` (from how many keys), `GX_GRUPPENAUSWAHL_PFAD` (module path) | own |
| 0009 side-stream | `GX_NEBENSTROM` ("side stream") plus the fork's `VLLM_MISTRAL_ROUTED_MOE_OVERLAP*` | own, on the fork's mechanism |
| 0010 draft-cache-only | `GX_MTP_NUR_CACHE` ("MTP cache only") | own |
| 0011 mtp-shortcut-norm | none, bug fix | own, after vLLM #75718 |
| 0012 grammar-no-messages | none | own, after vLLM #75904 |
| 0013 router-16-bit | `GX_ROUTER16`, `GX_ROUTER_LL` (rows up to which the router uses the small kernel), `GX_ABKLING_LL` (the same for the decay table) | own switches, kernel from vLLM |
