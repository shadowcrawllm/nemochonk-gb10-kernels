"""Hauptrichtungen fuer das Ausgabe-Sieb, nur CPU. Aufruf: make_directions.py <vectors.pt aus kernels/parts/gx_mitschnitt.py> <Modellordner> <halb|alle> <richtungen.pt>
halb: nur die erste Haelfte der Vektoren (wer an der zweiten misst). alle: fuer den Betrieb.
Richtungen: Eigenvektoren der Summe aus der (auf Spur 1 gebrachten) Streuung der Endvektoren und der Tabellenzeilen ohne Mittelzeile: Beide Reste sollen klein sein.
Die Datei enthaelt nur Richtungen und Stauchungen, keine einzelnen Vektoren."""
import json, struct, sys, torch
torch.set_num_threads(8); torch.set_grad_enabled(False); V, D, CH, KMAX = 262144, 3072, 8192, 256
kopf, mod, teil, ziel = sys.argv[1:5]; d = torch.load(kopf); h, n = d["h"].float(), d["n"].long(); bis = len(n) // 2 if teil == "halb" else len(n)
X = torch.cat([h[i, :int(n[i])] for i in range(bis) if n[i] > 0]); Ch = X.T @ X / len(X)
j = json.load(open(mod + "/consolidated.safetensors.index.json"))["weight_map"]; f = open(mod + "/" + j["output.weight"], "rb"); nk = struct.unpack("<Q", f.read(8))[0]; k = json.loads(f.read(nk))["output.weight"]
assert k["shape"] == [V, D] and k["dtype"] == "BF16"; mu, Cw = torch.zeros(D, dtype=torch.float64), torch.zeros(D, D); f.seek(8 + nk + k["data_offsets"][0])
for i in range(0, V, CH): W = torch.frombuffer(bytearray(f.read(CH * D * 2)), dtype=torch.bfloat16).view(CH, D).float(); mu += W.double().sum(0); Cw += W.T @ W
mu = (mu / V).float(); Cw = Cw / V - mu[:, None] @ mu[None]
e, U = torch.linalg.eigh((Ch / Ch.trace() + Cw / Cw.trace()).double()); U = U.flip(1)[:, :KMAX].float(); a = ((U.T @ Ch) * U.T).sum(1).clamp(min=0).sqrt()
torch.save({"haupt": U.T.contiguous(), "stauchung": a.clamp(min=1e-3 * float(a.max())), "vektoren": len(X)}, ziel)
print(f"{ziel}: {len(X)} Vektoren, Rest der Staerke jenseits von 64 Richtungen: Vektoren {1 - float((X @ U[:, :64]).square().sum() / X.square().sum()):.3f}, Tabelle {1 - float(((U[:, :64].T @ Cw) * U[:, :64].T).sum() / Cw.trace()):.3f}")
