# nemochonk-gb10-kernels: Mistral 5 Nano schneller auf dem DGX Spark (GB10) mit vLLM

CUDA-Kerne und vLLM-Patches, die **Mistral 5 Nano** (NemoChonk-Nano-95B-A7B-Preview) auf einem Rechner mit **NVIDIA GB10** schnell machen
(DGX Spark, ASUS Ascent GX10 und Verwandte): Experten, Sparse-Attention, Delta-Schichten, Entwürfe (MTP), INT4-Gewichte.
[English](README.md)

## Was wir erreicht haben

| Tokens je Sekunde | Original¹ | 4-Bit-Rezept allein¹ | Runde 7² | **Heute²** |
|---|---|---|---|---|
| 1 Nutzer | 18,0 | 49,7 | 91,1 | **103,8** |
| 2 Nutzer | – | – | 150,9 | **166,6** |
| 4 Nutzer | – | – | 198,3 | **211,8** |
| 8 Nutzer | 103,3 | 158,6 | 283,4 | **295,2** |

¹ eine Messreihe am 28. Dezember, je drei Starts. ² eine zweite Reihe am 29. Dezember, je zwei Starts im Wechsel; zwei weitere folgen zur Prüfung. Beide auf stillem Rechner, Mittel über die Starts.
Tokens je Sekunde hängen vom Text ab, genau vergleichen lässt sich nur innerhalb einer Reihe.

### Was es kostet: Ja, wir nutzen die 4-Bit-Fassung

Alles in der Spalte „Heute“ läuft damit. Das [Rezept E32](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) rundet die großen Tabellen beim Laden auf 4 Bit; die Dateien auf der Platte bleiben Mistrals Originale.
Die Experten liefert Mistral selbst schon in 4 Bit, sie bleiben unverändert. Die Attention behält ihre 8 Bit.

| Original gegen das 4-Bit-Rezept | Original | 4 Bit |
|---|---|---|
| Mittlerer Abstand zum Original (KL je Token, 9.725 Stellen; 0 = gleich) | 0,0047 (Original gegen sich selbst) | 0,0276 |
| Gleiche erste Wahl wie das Original | 97,7 % | 95,1 % |
| GSM-Hard, 400 Aufgaben | 336 richtig | 337 richtig |
| MGSM Deutsch, 250 Aufgaben | 232 richtig | 234 richtig |
| Eigene Rechenaufgaben, 240 | 238 richtig | 234 richtig |

Bei etwa 1 von 20 Tokens wäre die erste Wahl also eine andere gewesen, beim Original gegen sich selbst bei 1 von 43. In diesen Aufgaben machte das keinen klaren Unterschied. Je ein Lauf, bei den eigenen Aufgaben zwei Starts.
Seit dem Ausgabe-Sieb entscheidet die letzte Tabelle wieder mit den 16-Bit-Originalgewichten, dieser Teil des Verlusts ist also weg; die Zahlen oben sind von davor. Jede Abweichung: [AENDERUNGEN-GEGENUEBER-ORIGINAL.md](AENDERUNGEN-GEGENUEBER-ORIGINAL.md).

## Wie wir das geschafft haben, und warum so

**Der Ausgangspunkt.** Der GB10 hat viel Rechenleistung, aber einen schmalen Speicherbus: praktisch rund 240 GB/s (gemessen). In einem Schreibschritt liest das Modell mehrere GB Gewichte, um etwa zwei Tokens zu erzeugen, und das Rechnen wartet auf den Bus.
Schneller wird es also auf drei Wegen: weniger Bytes je Schritt lesen, mehr Tokens aus jedem Schritt holen oder zwischen zwei Lesevorgängen nicht warten. Alles Folgende ist einer davon.

„Schritt“ ist ein Schreibschritt bei einem Nutzer, wenn nichts anderes dasteht. Jeder Gewinn ist am ganzen Modell gegen den Stand davor gemessen. Gewinne überlappen sich und dürfen nicht addiert werden.

Die Schritte stehen in der Reihenfolge, in der wir sie gebaut haben. Jeder beginnt also ungefähr dort, wo der davor endete:

| Im Einsatz seit | Schritt | Ein Schreibschritt, 1 Nutzer | 8 Nutzer, Tokens/s |
|---|---|---|---|
| 20. Dez. | 1 4-Bit-Rezept | – | 114,2 → 158,6 |
| 22. Dez. | 2 Entwürfe, 3 Server-Code | – | – |
| 23. Dez., nachts | 4 Nullen überspringen | – | 179,6 → 218,6 |
| 23. Dez., morgens | 6 zweiter Strom | 24,6 → 22,4 ms | 218,0 → 221,5 |
| 27. Dez. | 7 Delta-Schichten, ein Entwurf ab 6 Anfragen | 22,5 → 22,2 ms | 212,6 → 241,1 |
| 28. Dez., nachts | 2 behobener Fehler bei den Entwürfen | – | 241,1 → 246,0 |
| 28. Dez., mittags | 8 Multiplizieren, 9 Router | 22,0 → 20,1 ms | 248,8 → 267,1 |
| 29. Dez., nachts | 10 weniger schreiben, kleinere Skalen | 20,4 → 20,2 ms | 268,4 → 282,4 |
| 29. Dez., nachmittags | 11 Ausgabe-Sieb | 20,2 → 18,1 ms | 283,4 → 295,2 |

Jede Zeile ist eine eigene Messreihe mit eigenen Texten, benachbarte Zeilen treffen sich deshalb nicht genau. Schritt 5 hilft nur beim Lesen langer Texte und ist hier nicht zu sehen.

### 1. Kleinere Gewichte: das 4-Bit-Rezept

- **Warum:** Die großen Tabellen kommen in 16 oder 8 Bit. Halb so viele Bits sind halb so viele Bytes auf dem Bus.
- **Was:** Beim Laden werden Delta-Projektionen, geteilte Experten, dichte Schichten und Ausgabeschicht auf 4 Bit gerundet, in Gruppen zu 32 mit je einer Skala. Das ist das Rezept E32 von tonyd2wild, nicht unsere Arbeit.
- **Ergebnis:** 1 Nutzer 20,0 → 49,7 Tokens/s, 8 Nutzer 114,2 → 158,6. Nur dieser Schritt macht das Modell messbar ungenauer (siehe oben).
- **Code:** Patch 0001

### 2. Mehr Tokens je Schritt: bessere Entwürfe

- **Warum:** Eine kleine Zusatzschicht rät die nächsten Tokens, das volle Modell prüft sie in einem Zug. Falsche kosten Zeit, richtige sind geschenkt.
- **Was:** Zwei Entwürfe statt drei und ab 6 Anfragen einer, weil mehr zu oft abgelehnt wurden; Entwürfe wählen nur unter 49.152 häufigen Tokens; und ein behobener Fehler: Die Entwurfsschicht las den Stand nach statt vor der Attention.
- **Ergebnis:** 1 Nutzer +10,7 % (zwei Entwürfe), +9,9 % (kurze Liste) und später +4,5 % (behobener Fehler) Tokens/s; 8 Nutzer 219,1 → 233,4 Tokens/s mit einem Entwurf. Das volle Modell prüft jeden Entwurf, die Antworten behalten also ihre Verteilung.
- **Code:** Patches 0005, 0010 und 0011, `config/serve-args.txt`, `tools/make_draft_ids.py`

### 3. Server-Code vor dem ersten Token

- **Warum:** Bevor die GPU überhaupt anfing, baute der Server für jede Anfrage seine Parser-Tabellen neu, schrieb das ganze Gespräch für eine Grammatik aus, die es nie liest, und zerlegte denselben Text immer wieder in Tokens.
- **Was:** Tabellen werden einmal gebaut, die Grammatik bekommt nur, was sie braucht, und jeder Textabschnitt wird einmal zerlegt.
- **Ergebnis:** erstes Token 0,288 → 0,101 s; Grammatik 54,5 → 0,2 ms bei 382 Nachrichten.
- **Code:** Patches 0004, 0012 und 0016, `kernels/parts/gx_textband.py`

### 4. Nullen in den Experten überspringen

- **Warum:** Jeder Experte besteht aus zwei Tabellen, dazwischen setzt eine Aktivierung negative Werte auf null. 74 bis 91 % der Eingänge der zweiten Tabelle sind genau null (in sechs Schichten gezählt). Mal null ergibt null, die Bibliothek las diese Spalten trotzdem.
- **Was:** Unser Kern sieht zuerst nach, welche Eingänge nicht null sind, und liest nur deren Spalten.
- **Ergebnis:** 8 Nutzer +21,2 %, 1 Nutzer +11,5 % Tokens/s.
- **Code:** Patch 0006, `kernels/zero_skip/`

### 5. Ein Suchkern, der zum Modell passt

- **Warum:** Die Sparse-Attention durchsucht alle früheren Tokens und behält die besten 2.048. Das Modell hat 4 Suchköpfe, den Kern der Bibliothek gibt es nur für 32 oder mehr, 28 Köpfe wurden also umsonst gerechnet. In langen Gesprächen bestimmte das die Zeit.
- **Was:** Ein eigener Kern für 4 Köpfe. Er schätzt aus einer Stichprobe der Schlüssel eine Schwelle je Zeile und behält nur Treffer darüber, statt die ganze Tabelle in den Speicher zu schreiben.
- **Ergebnis:** Lesen von 410.000 Tokens 166,4–169,9 → 132,8–135,4 s, bei gleichen Werten.
- **Code:** Patches 0007 und 0008, `kernels/search_head/`

### 6. Den Bus beschäftigen: Experten im zweiten Strom

- **Warum:** Attention und Experten liefen nacheinander. Während ein Kern rechnete oder anlief, stand der Bus still.
- **Was:** Die Experten laufen in einem zweiten GPU-Strom neben der Attention.
- **Ergebnis:** Schritt 24,56 → 22,39 ms, 1 Nutzer +11 % Tokens/s.
- **Code:** Patch 0009, `config/overlap.json`

### 7. Die Delta-Schichten: weniger Kerne, weniger Kopien

- **Warum:** Die 32 Delta-Schichten tragen ein Gedächtnis des Gesprächs. Der Server bereitete jeden Schritt mit vielen kleinen Kernen und Kopien vor.
- **Was:** Verschmolzene Kerne ohne Kopien (von 0x666c6f).
- **Ergebnis:** Lesen von 82.000 Tokens 25,57 → 23,22 s.
- **Code:** Patch 0002

### 8. Auch das Multiplizieren überspringen

- **Warum:** Das erste Überspringen sparte das Lesen, multiplizierte aber weiter alle 4.096 Spalten.
- **Was:** Beim Schreiben sammeln acht kleine Gruppen je Zeile die Eingänge ungleich null und summieren nur über sie, ohne das Matrixrechenwerk.
- **Ergebnis:** Schritt 22,06 → 21,28 ms, 8 Nutzer 249,4 → 263,2 Tokens/s.
- **Code:** `kernels/zero_skip/gx_nullsprung_b3.py`, Schalter `GX_NULLSPRUNG_B3`

### 9. Der Router in seiner eigenen Genauigkeit

- **Warum:** Der Router wählt in 28 Schichten 10 von 512 Experten. Seine Gewichte liegen in 16 Bit vor, auf dem GB10 blies der Server sie auf 32 Bit auf und nahm einen langsamen allgemeinen Kern: doppelt so viele Bytes für dieselbe Information.
- **Was:** Die Gewichte bleiben in 16 Bit, und ein kleiner Kern von vLLM, der nur für andere GPUs freigeschaltet war, summiert in 32 Bit.
- **Ergebnis:** Schritt 22,02 → 21,06 ms, gemessen gegen denselben Stand wie Schritt 8. Beide zusammen: 20,1 ms.
- **Code:** Patch 0013

### 10. Weniger schreiben, Skalen kleiner ablegen

- **Warum:** Nach jedem Token schrieb der Server das ganze Gedächtnis der Delta-Schichten zurück, 786 KB je Schicht. Und in den Expertentabellen brauchte jede Gruppe von Gewichten eine Skala von einem ganzen Byte, obwohl die Skalen einer Zeile nah beieinanderliegen.
- **Was:** Der volle Zustand wird nur alle paar Tokens geschrieben, dazwischen genügt eine Mitschrift von 37 KB, die der nächste Schritt mit denselben Befehlen nachspielt. Die Skalen liegen als Grundwert plus 2 Bit vor, mit einer Ausnahme für die wenigen, die nicht passen; jede Tabelle wird beim Laden ausgepackt und verglichen.
- **Ergebnis:** Schritt 20,4 → 20,2 ms, 4 Nutzer +6,7 %, 8 Nutzer 268,4 → 282,4 Tokens/s. Die nachgespielten Zustände wurden im laufenden Modell mit den üblichen verglichen: 69.485.568 Kacheln, 0 falsche Zahlen.
- **Code:** Patches 0014 und 0015, `kernels/parts/gx_delta.py`, `kernels/zero_skip/gx_experten_dicht.py`

### 11. Das nächste Token finden, ohne die ganze Ausgabetabelle zu lesen: das Ausgabe-Sieb

- **Warum:** Um ein Token zu wählen, multiplizierte der Server sein Ergebnis mit einer Tabelle von 262.144 Zeilen, rund 0,45 GB je Schritt. Alle Zeilen bis auf eine werden verworfen.
- **Was:** Zu jedem Token gibt es einen kleinen Steckbrief: 32 Hauptrichtungen in 4 Bit und 1.536 Vorzeichen. Daraus folgt eine obere Schranke: Wie gut kann dieses Token höchstens sein? Liegt sie unter dem besten genauen Wert bisher, kann es nicht gewinnen, und seine Zeile wird nie gelesen. Übrig bleiben rund 100 Zeilen, die genau gerechnet werden, mit den 16-Bit-Originalgewichten.
- **Der Kniff beim Ziehen:** Bei Temperatur 1 könnte jedes Token gezogen werden, auf den ersten Blick braucht man also alle Zeilen. Der Zufall lässt sich aber vorher ziehen, eine Zahl je Token, und auf die Bewertung addieren. Dann gibt es einen festen Sieger, und das Sieb kann ihn suchen. Das Ergebnis hat dieselbe Verteilung wie gewöhnliches Ziehen.
- **Auch die Entwürfe:** Die Entwurfsschicht wählt ihre Vorschläge mit demselben Sieb.
- **Ergebnis:** 1 Nutzer: Schritt 20,2 → 18,1 ms, 91,1 → 103,8 Tokens/s; 8 Nutzer 283,4 → 295,2 Tokens/s. Zwei Starts je Seite; zwei weitere laufen zur Bestätigung.
- **Stimmt es?** Im laufenden Modell wichen 0 von 2.394 Tokens von der genauen Rechnung ab. Die ersetzte 4-Bit-Tabelle hätte 70 davon anders gewählt, dieser Schritt ist also schneller und zugleich genauer. Eigene Rechenaufgaben 119 → 120 von 120, Werkzeugaufrufe 96 von 96 auf beiden Seiten.
- **Grenzen:** Die Schranke lässt fünf Standardabweichungen Platz. Ein verlorener Sieger ist damit sehr selten, ein Beweis ist es nicht; an 3.740 aufgenommenen Stellen ging keiner verloren. Schritte mit `min_p`, `top_p`, `top_k`, Strafen oder Logprobs lesen weiter die ganze Tabelle.
- **Code:** `kernels/output_sieve/`, `kernels/parts/gx_ausgabe.py`, `kernels/parts/gx_kopf.py`

Spannen, Zahl der Starts, Kernproben und Fehlversuche: [DETAILS.de.md](DETAILS.de.md).

## So benutzt man es

Nötig sind ein Rechner mit GB10, das Container-Abbild `vllm/vllm-omni:nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1` (Humming 0.1.20) und ein CUDA-13-Übersetzer, der `sm_121a` kennt.

1. **Fork installieren** mit dem [Rezept E32](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark). Es enthält 0001 schon.
2. **Patches anwenden**, im eigenen Ordner des Forks (er muss ein eigenes Git-Repo sein, sonst überspringt `git apply` alles ohne Meldung):
   `for p in /pfad/zu/diesem/repo/patches/000[2-9]*.diff /pfad/zu/diesem/repo/patches/001*.diff; do git apply "$p"; done`
3. **Sieb bauen:** `kernels/output_sieve/build.sh`
4. **Token-Liste** für den kleinen Entwurfskopf mit `tools/make_draft_ids.py` erzeugen.
5. **Hauptrichtungen rechnen**, einmalig: Server mit `GX_SPEICHER_KUNDEN=gx_mitschnitt` und `GX_MITSCHNITT=/ein/pfad/vectors.pt` starten, ein paar Texte schreiben lassen, bis die Datei da ist, dann
   `python kernels/output_sieve/make_directions.py vectors.pt /pfad/zum/modell alle kernels/output_sieve/richtungen.pt`
6. **Container starten** mit `--env-file config/deployed.env`, den Schaltern aus `config/serve-args.txt` und den Einhängungen `kernels` → `/kernels`, `config` → `/config`, eigene Token-Liste → `/draft-ids.json`.

Geprüft: Alle Patches lassen sich auf eine frische Kopie des Forks anwenden, und der gepatchte Baum hat denselben Code wie unser laufender, bis auf ein Diagnoseprotokoll, einen wirkungslosen Schalter, übersetzte Texte und den Ordner, aus dem die Module geladen werden. **Noch nicht geprüft:** ein Start ganz aus diesem Repo und die Aufnahme in Schritt 5. Dieser Test ist eingereiht.

**Nur für diese Versionen.** Die Kerne lesen Hummings innere Ablage der Gewichte; ab CUDA 13.2 legt Humming die Expertentabellen anders ab.

## Wo der Code ist

| Pfad | Was |
|---|---|
| `patches/` | Änderungen am vLLM-Fork, der Reihe nach, meist mit Schalter ([Liste](patches/README.md)) |
| `kernels/output_sieve/` | Ausgabe-Sieb: Kern, Bauskript, Werkzeug für die Hauptrichtungen |
| `kernels/zero_skip/` | Expertenkerne: Nullen überspringen und Skalen in 2 Bit |
| `kernels/search_head/` | Suchkern mit 4 Köpfen |
| `kernels/parts/` | zur Laufzeit geladene Module: Sieb, Entwurfskopf, Delta-Zustand, Textband, Speicher |
| `config/` | unsere Schalter und Serverargumente |
| `checks/`, `results/` | Vergleiche neu gegen alt, Rohzusammenfassungen |
| [DETAILS.de.md](DETAILS.de.md), [AENDERUNGEN-GEGENUEBER-ORIGINAL.md](AENDERUNGEN-GEGENUEBER-ORIGINAL.md), [CHANGELOG.md](CHANGELOG.md) | jede Messung, jede Abweichung vom Original, was neu ist |

Kommentare in den Kernen und die meisten Schalternamen sind deutsch; die Patchliste übersetzt die Schalter.

## Lizenz

Aufgebaut auf Mistrals [vLLM-Fork](https://github.com/mistral/Mistral5-NemoChonk-Preview), dem Rezept E32 von tonyd2wild und den Kernen der Delta-Schicht von [0x666c6f](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview), siehe [NOTICE](NOTICE).

Code: Apache License 2.0 ([LICENSE](LICENSE)), Teile unter MIT ([LICENSES/](LICENSES)). **Gewichte sind nicht enthalten.** Für sie gilt Mistrals eigene [Lizenz](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md), auch für die im Speicher erzeugte 4-Bit-Fassung. Wer das Modell anderen anbieten will, liest sie vorher.

Inoffizielle Arbeit aus der Community, nicht mit Mistral AI, NVIDIA oder dem vLLM-Projekt verbunden.
