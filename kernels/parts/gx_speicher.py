"""Eine Stelle belegt den zusaetzlichen GPU-Speicher fuer alle Bauteile. Im Einsatz seit 29.12.2026 (Runde 7).
Schalter: GX_SPEICHER=1 (sonst tut das Modul nichts) · GX_SPEICHER_KUNDEN=gx_ausgabe,gx_grund · GX_SPEICHER_FOLGE=spaet (Vorgabe, nach den Gewichten) oder frueh · GX_SPEICHER_MAX=17 (GB, 1e9)
Ein Kunde ist ein Modul mit zwei Funktionen:
    bedarf() -> {name: bytes}          wird vor dem Laden gerufen, ohne GPU; leer = heute nichts
    einrichten(model_runner)           wird nach dem Laden gerufen und holt sich den Platz mit gx_speicher.nimm(name)
Alles liegt in einem Block, jeder Platz beginnt auf 2 MiB. Ueberzogener Rahmen, doppelter Name oder zu wenig freier Speicher brechen den Start ab, statt still auszuweichen.
Einbau in gpu_worker.py: eine Zeile vor und eine nach self.model_runner.load_model(...) in load_model:
    import gx_speicher; gx_speicher.vor_dem_laden(self.device)
    gx_speicher.nach_dem_laden(self.model_runner)"""
import importlib, os, torch
MIB2, RESERVE = 2 << 20, 8 << 30
_plan, _kunden, _block, _geraet = {}, [], None, None
def an(): return os.environ.get("GX_SPEICHER", "0") == "1"
def _rund(n): return -(-n // MIB2) * MIB2
def _frei(): return int(next(z for z in open("/proc/meminfo") if z.startswith("MemAvailable")).split()[1]) * 1024
def _bloecke():
    """freier Speicher in GiB: unter 2 MiB, 2 bis 16 MiB, ab 32 MiB (Zone Normal); zeigt, woraus der Treiber genommen hat"""
    try: z = [int(v) * (4096 << o) / 2 ** 30 for o, v in enumerate(next(l for l in open("/proc/buddyinfo") if " Normal " in l).split()[4:])]
    except (OSError, StopIteration): return "unbekannt"
    return "%.1f / %.1f / %.1f GiB" % (sum(z[:9]), sum(z[9:13]), sum(z[13:]))
def anmelden(name, bytes_):
    if name in _plan: raise RuntimeError(f"GX_SPEICHER: {name} ist doppelt angemeldet")
    if _block is not None: raise RuntimeError(f"GX_SPEICHER: {name} kommt nach dem Belegen")
    if bytes_ <= 0: raise RuntimeError(f"GX_SPEICHER: {name} ohne Groesse")
    _plan[name] = [sum(_rund(b) for _, b in _plan.values()), int(bytes_)]
def _belegen():
    global _block
    n = sum(_rund(b) for _, b in _plan.values()); grenze = float(os.environ.get("GX_SPEICHER_MAX", "17")) * 1e9
    liste = ", ".join(f"{k} {b / 1e9:.2f}" for k, (_, b) in _plan.items())
    if n > grenze: raise RuntimeError(f"GX_SPEICHER: {n / 1e9:.2f} GB verlangt, erlaubt {grenze / 1e9:.0f} ({liste})")
    if not n: return
    if str(_geraet).startswith("cuda"): torch.cuda.empty_cache()           # sonst kommen alte Reste des Ladens zurueck
    frei = _frei()
    if frei < n + RESERVE: raise RuntimeError(f"GX_SPEICHER: nur {frei / 2 ** 30:.1f} GiB frei, noetig {(n + RESERVE) / 2 ** 30:.1f}")
    vor = _bloecke(); roh = torch.empty(n + MIB2, dtype=torch.uint8, device=_geraet); a = -roh.data_ptr() % MIB2; _block = roh[a:a + n]
    _block.fill_(0); print(f"GX_SPEICHER belegt {n / 1e9:.2f} GB in einem Stueck: {liste}; freie Bloecke vorher {vor}, nachher {_bloecke()}", flush=True)
def nimm(name, dtype=torch.uint8, form=None):
    """Platz eines angemeldeten Namens als Tensor (Nullen). Passt die Form nicht genau, ist das ein Fehler."""
    if _block is None or name not in _plan: raise RuntimeError(f"GX_SPEICHER: {name} ist nicht angemeldet oder noch nicht belegt")
    a, b = _plan[name]; t = _block[a:a + b].view(dtype); return t if form is None else t.view(form)
def vor_dem_laden(geraet):
    global _geraet
    if not an(): return
    _geraet = geraet; _kunden[:] = [importlib.import_module(k.strip()) for k in os.environ.get("GX_SPEICHER_KUNDEN", "").split(",") if k.strip()]
    for k in _kunden:
        for n, b in (k.bedarf() or {}).items(): anmelden(n, b)
    folge = os.environ.get("GX_SPEICHER_FOLGE", "spaet")
    if folge not in ("spaet", "frueh"): raise RuntimeError("GX_SPEICHER_FOLGE: spaet oder frueh")
    if folge == "frueh": _belegen()
def nach_dem_laden(model_runner):
    if not an(): return
    if _block is None: _belegen()
    for k in _kunden: k.einrichten(model_runner)
if __name__ == "__main__":                                                  # Selbsttest ohne GPU
    import sys, types
    k = types.ModuleType("kunde"); k.bedarf = lambda: {"a": 3 << 20, "b": 100}; k.einrichten = lambda m: m.append((nimm("a", torch.int32, (-1, 256)).shape, nimm("b").numel()))
    sys.modules["kunde"] = k; os.environ.update(GX_SPEICHER="1", GX_SPEICHER_KUNDEN="kunde", GX_SPEICHER_MAX="0.007"); m = []; vor_dem_laden("cpu"); nach_dem_laden(m)
    assert m == [(torch.Size([3072, 256]), 100)] and nimm("a").data_ptr() % MIB2 == 0 and nimm("b").data_ptr() - nimm("a").data_ptr() == 2 * MIB2
    try: nimm("c"); raise SystemExit("Fehler: unbekannter Name angenommen")
    except RuntimeError: pass
    _block = None; _plan.clear(); os.environ["GX_SPEICHER_MAX"] = "0.005"
    try: vor_dem_laden("cpu"); nach_dem_laden([]); raise SystemExit("Fehler: Rahmen nicht geprueft")
    except RuntimeError as e: assert "erlaubt" in str(e), e
    print("SELBSTTEST gut")
