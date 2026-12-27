"""Schnellere Auswahl der besten 2.048 Schluessel beim Einlesen, siehe README.md. Kern: auswahl.cu.

Schalter: GX_GRUPPENAUSWAHL=1 (sonst wird dieses Modul nicht geladen, siehe indexer_topk.diff).
GX_GRUPPENAUSWAHL_AB: ab dieser Tabellenbreite (Schluessel) wird der neue Weg genommen, Vorgabe 65536."""
import ctypes
import os
from pathlib import Path

import cuda.bindings.driver as cbd
import torch
from humming.jit.runtime import KernelRuntime

K, GRUPPEN_MAX = 2048, 32768  # wie auswahl.cu; Gruppen je Zeile, 2 Byte gemeinsamer Speicher je Gruppe
AB = int(os.environ.get("GX_GRUPPENAUSWAHL_AB", "65536"))


def _ok(r):
    r = r if isinstance(r, tuple) else (r,)
    assert r[0] == 0, repr(r[0])
    return r[1] if len(r) > 1 else None


class Auswahlkern(KernelRuntime):
    disable_fast_math = True

    def __init__(self, GR):
        if self.inited:
            return
        self.GR = GR
        self.__post_init__()

    def init_kernel(self):
        from humming.jit.compiler import NVRTCCompiler

        text = f"#define GR {self.GR}\n" + Path(__file__).with_name("auswahl.cu").read_text()
        datei = NVRTCCompiler.compile(text, sm_version=self.sm_version_str, kernel_expr=None, disable_fast_math=True)
        self.f = _ok(cbd.cuModuleGetFunction(_ok(cbd.cuModuleLoad(datei.encode())), b"auswahl"))
        A = cbd.CUfunction_attribute
        self.fest = _ok(cbd.cuFuncGetAttribute(A.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, self.f))
        self.register = _ok(cbd.cuFuncGetAttribute(A.CU_FUNC_ATTRIBUTE_NUM_REGS, self.f))
        _ok(cbd.cuFuncSetAttribute(self.f, A.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 2 * GRUPPEN_MAX))


def vorbereiten():
    for gr in (16, 32):
        Auswahlkern(gr)


def auswahl(tab, enden, ziel, k, hoch=None) -> bool:
    """tab [Zeilen, Breite] fp32, enden [Zeilen] int32 (gueltige Schluessel je Zeile, ab Spalte 0), ziel [Zeilen, k] int32.
    hoch (wahlweise) [Zeilen, >= Breite/16] fp32: Hoechstwert je 16 Schluessel ab Spalte 0.
    False: Form nicht unterstuetzt, nichts geschrieben, der Aufrufer nimmt den alten Weg."""
    zeilen, breite = tab.shape
    # Nicht ausgerichtete Zeilen beginnen im Kern bis zu 3 Werte frueher
    laenge = breite + (3 if tab.data_ptr() % 16 or tab.stride(0) % 4 else 0)
    gr = 16 if laenge <= 16 * GRUPPEN_MAX else 32
    if (
        k != K or zeilen == 0 or breite < AB or laenge > gr * GRUPPEN_MAX
        or tab.dtype != torch.float32 or tab.stride(1) != 1 or tab.data_ptr() % 4
        or enden.dtype != torch.int32 or enden.numel() != zeilen or not enden.is_contiguous()
        or ziel.dtype != torch.int32 or ziel.stride(1) != 1 or tuple(ziel.shape) != (zeilen, k)
    ):
        return False
    if hoch is not None:
        assert hoch.dtype == torch.float32 and hoch.stride(1) == 1 and hoch.shape[0] == zeilen and hoch.shape[1] * 16 >= breite
        assert not any(v % 16 for v in (tab.data_ptr(), tab.stride(0) * 4, hoch.data_ptr(), hoch.stride(0) * 4)), "nicht auf 16 Byte ausgerichtet"
    werte = (tab.data_ptr(), 0 if hoch is None else hoch.data_ptr(), enden.data_ptr(), ziel.data_ptr(),
             tab.stride(0), 0 if hoch is None else hoch.stride(0), ziel.stride(0))
    typen = (ctypes.c_void_p,) * 4 + (ctypes.c_int,) * 3
    smem = 2 * ((laenge + gr - 1) // gr)
    _ok(cbd.cuLaunchKernel(Auswahlkern(gr).f, zeilen, 1, 1, 512, 1, 1, smem, torch.cuda.current_stream().cuda_stream, (werte, typen), 0))
    return True
