# Einzelheiten: jede Messung

Die lange Fassung zum [README](README.de.md): alle Ergebnisse mit Spanne und Zahl der Starts, Kernproben, Fehlversuche und was nur gerechnet ist.
Englisch: [DETAILS.md](DETAILS.md).

## Ergebnisse je Hebel

Stand: mit dem Ausgabe-Sieb. **Jede Zahl gehört zu einer von vier Arten:** *gemessen* am ganzen Modell, *Kernprobe* (an einem einzelnen Kern gemessen, mit künstlichen oder echten Gewichten, ohne ganzes Modell), *gerechnet* oder *vorläufig* (gemessen, während andere Programme liefen, oder mit zu wenigen Starts; eine Wiederholung ist geplant).
Klammern zeigen die Spanne über die Serverstarts. **Gewinne überlappen sich und dürfen nicht addiert werden.** „Schritt“ ist ein Schreibschritt bei einem Nutzer.
Klassen: *bitgleich* = gleiche Bits, *Rundung* = gleiche Formel, andere Reihenfolge der Summen, *Näherung* = gröbere Rechnung, *Ablauf* = nur anderer Zeitpunkt, *Entwürfe* = ändert nur Vorschläge, die das volle Modell prüft.

### Im Einsatz

| Hebel | Was es ist | Ergebnis | Art | Klasse |
|---|---|---|---|---|
| 4-Bit-Gewichte, Rezept E32 (0001) | große Tabellen beim Laden auf 4 Bit gerundet | mit 3 Entwürfen auf beiden Seiten: 1 Nutzer 20,0 → 49,7 Tokens/s, 8 Nutzer 114,2 → 158,6; siehe „Vom Original bis heute“ | gemessen, je 3 Starts | **Näherung** (KL 0,0276 gegen 0,0047 beim Original gegen sich selbst) |
| Nullen-Kernel (0006) | 74 bis 91 % der Eingänge der zweiten Expertentabelle sind genau null (in sechs Schichten gezählt); ihre Spalten werden nicht gelesen | 1 Nutzer +11,5 % (zweite Reihe: +5,8 %), 8 Nutzer +21,2 % | gemessen, je 2 Starts | bitgleich mit Hummings wiederholbarem Modus |
| **Nullen-Kernel ohne Matrixrechenwerk, geteilt (`GX_NULLSPRUNG_B3`)** | beim Schreiben mit bis zu 24 Zeilen sammeln 8 kleine Gruppen je Zeile die Eingänge ungleich null und summieren nur über sie | Schritt 22,06 → 21,28 ms (21,15–21,42), 1 Nutzer 79,0 → 81,8 Tokens/s, 8 Nutzer 249,4 → 263,2 (262,6–263,7); Lesen unverändert | gemessen, je 2 Starts | Rundung; auf den echten Tabellen bei 1 bis 16 Zeilen kein Wert anders |
| **Router in 16 Bit mit kleinem Kern (0013)** | siehe „Router“ unten; die Abkling-Tabelle der Delta-Schichten nutzt ihn auch | Schritt 22,02 (21,99–22,04) → 21,06 ms (20,99–21,15), 1 Nutzer 80,2 → 83,2 Tokens/s, 8 Nutzer 248,8 → 251,9, 82.000 Tokens kalt 22,19 → 21,61 s | gemessen, je 4 Starts | Rundung |
| **Ausgabe-Sieb (`kernels/output_sieve/`)** | siehe „Ausgabe-Sieb“ unten | Schritt, 1 Nutzer 20,2 → 18,1 ms, 2 Nutzer 26,4 → 24,2, 4 Nutzer 36,3 → 34,2, 8 Nutzer 44,6 → 42,5; Tokens/s, 1 Nutzer 90,9 (88,7–93,5) → 104,2 (101,9–107,2), 2 Nutzer 151,7 → 166,1, 4 Nutzer 199,2 → 213,5, 8 Nutzer 283,3 (282,2–284,5) → 296,0 (294,9–297,4) | gemessen, je 4 Starts | 16-Bit-Originalgewichte statt 4 Bit; Schranke mit fünf Standardabweichungen |
| **Runde 7: drei Teile fürs Schreiben (0014 bis 0016)** | siehe „Runde 7“ unten | Schritt, 8 Nutzer 47,2 → 44,6 ms, 1 Nutzer 20,4 → 20,2 ms; 4 Nutzer 187,1 (184,6–189,0) → 199,6 Tokens/s (196,8–203,4), 8 Nutzer 268,4 (266,8–270,6) → 282,4 (281,0–283,3); Tokens/s bei 1 und 2 Nutzern nicht belegt; 24.500 Tokens kalt 6,43 → 6,54 s, nicht belegt | zusammen gemessen, je 4 Starts | Rundung |
| **Suchkern mit 4 Köpfen (0008)** | siehe „Lesekopf“ unten | 410.000 Tokens kalt: 166,4–169,9 → 132,8–135,4 s | gemessen, je 3 Läufe | gleiche Werte |
| Suche auf 16 statt 32 Köpfe aufgefüllt (0007) | erster Schritt zu 0008 | 410.000 Tokens kalt −5,3 %, 16.400 neue Tokens −10,5 %; 98.000 Tokens kein Unterschied | gemessen, je 2 Starts | gleiche Formel |
| Experten im zweiten Strom (0009) | Experten laufen neben statt nach der Attention | Schritt 24,56 → 22,39 ms, 1 Nutzer +11 %, 8 Nutzer gleich | gemessen, je 2 Starts | Ablauf |
| Zwei statt drei Entwürfe | weniger geprüfte Tokens je Schritt | 1 Nutzer +10,7 % (95-%-Bereich +5,7 bis +16,0), 8 Nutzer +8,3 % (+3,7 bis +13,1) | gemessen, 14 Starts | Entwürfe |
| Kleiner Entwurfskopf (0005) | Entwürfe wählen unter 49.152 Tokens | 1 Nutzer +9,9 % (+5,5 bis +14,3); 8 Nutzer +2,2 % (−1,5 bis +6,1), nicht belegt | gemessen, 14 Starts | Entwürfe |
| Ein Entwurf ab 6 Anfragen | bei vielen Anfragen lohnen Entwürfe weniger | 8 Nutzer 219,1 (218,3–219,6) → 233,4 Tokens/s (232,4–235,2) | gemessen, je 3 Starts | Entwürfe |
| Delta-Schicht, Lesen (0002) | verschmolzene Vorbereitung, keine Kopien | 82.000 Tokens kalt 25,57 (25,49–25,65) → 23,22 s (23,16–23,27) | gemessen, je 3 Starts | bitgleich |
| Delta-Schicht, Schreiben (0002) | kleine Kerne verschmolzen | Schritt 24,51 (24,42–24,70) → 23,42 ms (23,36–23,51); neben dem zweiten Strom bei 1 Nutzer kein Gewinn mehr | gemessen, je 6 Starts | Rundung |
| Die letzten drei zusammen, mit dichten Zuständen | dritte Runde, wie eingespielt | 8 Nutzer 212,6 → 241,1 Tokens/s, 1 Nutzer 68,1 → 69,2, 24.500 Tokens kalt 7,25 → 6,55 s, 330.000 Tokens 102,7 → 94,0 s | gemessen, je 3 Starts | Rundung |
| Fehlerbehebung in der Entwurfsschicht (0011) | sie las den Stand nach statt vor der Attention (derselbe Fehler wie vLLM #75718) | Tokens/s bei stillem Rechner: 1 Nutzer 69,2 → 72,3 (71,6–72,7), 3 Nutzer 149,2 → 156,6, 8 Nutzer 241,1 → 246,0 (245,5–246,4) | gemessen, je 3 Starts | Entwürfe |
| Grammatik ohne Nachrichten (0012) | der Server gibt nicht mehr das ganze Gespräch aus, um eine Grammatik zu bauen, die es nie liest | 15,1 → 0,2 ms bei 102 Nachrichten, 54,5 → 0,2 ms bei 382 | gemessen auf der CPU | gleich in 192 von 192 Anfrageformen |
| Entwurfsschicht füllt beim Lesen nur ihren Cache (0010) | die ausgelassenen Entwürfe würde niemand lesen | 330.000 Tokens kalt 130,7 / 132,6 → 126,2 / 125,5 s | gemessen, je 2 Starts | Ablauf |
| Parser-Tabellen einmal gebaut (0004) | Server-Code | erstes Token 0,288 (0,287–0,290) → 0,101 s (0,101–0,102) | gemessen, je 3 Starts | bitgleich |
| Lange Prompts gedrosselt | gelesen wird nur jeden dritten Schritt, solange andere schreiben | vier Chats 3,8 (3,2–4,1) → 7,9 Tokens/s (7,8–8,1), der lange Prompt 47,6 → 50,0 s | gemessen, je 4 Durchgänge | Ablauf |
| KV-Cache fest auf 16 GiB | Speicher | rund 8 GiB mehr frei, kein Tempo | gemessen | – |

### Vom Original bis heute

Vier Stände in einer Reihe am 28. Dezember, je drei Starts im Wechsel, stiller Rechner (gemessen, Mittel und Spanne). „Heute“ ist die vierte Runde.

| | Original ohne Entwürfe | Original, 3 Entwürfe | Rezept E32 allein | Runde 4 |
|---|---|---|---|---|
| 1 Nutzer, Tokens/s | 18,0 (17,95–18,01) | 20,0 (19,8–20,3) | 49,7 (49,7–49,8) | **78,2** (78,0–78,7) |
| 8 Nutzer, Tokens/s | 103,3 | 114,2 | 158,6 (157,7–160,2) | **248,4** (247,6–249,6) |
| 82.000 Tokens kalt | 31,5 s | 32,8 s | 26,7 s | **22,2 s** |
| erstes Token, kurzer Text | 0,35 s | 0,42 s | 0,32 s | **0,10 s** |

- Gegen das Original ohne Entwürfe: bei einem Nutzer 4,3-mal so schnell. Gegen das Rezept allein: +57 % bei einem Nutzer und bei acht.
- Tokens je Sekunde hängen vom Text ab, weil Entwürfe mehr oder weniger oft angenommen werden. Vergleiche gelten nur innerhalb einer Reihe.
- Der Autor des Rezepts nennt 29,3 Tokens/s für das Original und 71,5 für E32, mit anderen Testfragen.

### Ausgabe-Sieb

- **Kernprobe**, echte Endvektoren, Mitte / schlechtestes Zehntel: Ausgabeschicht in 4 Bit 1.928 / 1.954 µs bei 3 Zeilen, Sieb 334 / 424 µs; bei 24 Zeilen 2.046 / 2.182 → 724 / 944 µs.
- **Entwurfskopf**, Kernprobe: 401 → 115 µs bei 1 Zeile, 409 → 135 µs bei 8.
- **Genauigkeit im laufenden Modell:** 0 von 2.394 Tokens und 0 von 5.790 Entwürfen wichen von der genauen Rechnung ab; der 4-Bit-Kopf hätte 70 der Tokens anders gewählt.
- **Zwei Fehler unterwegs:** Zwei Register des Matrixbefehls waren vertauscht, jedes Token wurde so mit dem 8 Plätze weiter vermischt; und das Runden der Anfrage auf 8 Bit war von der Schranke nicht gedeckt. Beides ist in dieser Fassung behoben.
- **Langsamer** nur bei erfundenen Zufallsvektoren ab 3 Zeilen (3,7 statt 3,1 ms); so flache Verteilungen kamen in unseren Aufnahmen nicht vor.
- **Speicher:** rund 2,0 GB mehr, vor allem die Originalzeilen der Ausgabetabelle in 16 Bit (1,61 GB).
- **Alter Weg** bei Schritten mit `min_p`, `top_p`, `top_k`, Strafen, Logprobs oder mehr als 32 Zeilen.
- **Güte ohne Logprobs:** Unser üblicher Test schreibt mit Logprobs und umgeht damit das Sieb. Deshalb schrieb jede Seite zusätzlich 208 Texte ohne (230.000 Tokens), und das Original las sie nach. Überraschung über die eigene Unsicherheit des Originals hinaus, je Token: 0,0467 → 0,0366, Unterschied −0,0101 (95-%-Bereich −0,0179 bis −0,0022), also näher am Original.
- **Mit Logprobs** (alter Weg auf beiden Seiten, zur Kontrolle): 0,0398 → 0,0406, kein Unterschied. Rechenaufgaben 237 → 236 von 240, Werkzeugaufrufe 192 von 192 auf beiden Seiten. Das Lesen ist gleich schnell.

### Runde 7

Gemessen mit vier Starts je Seite, zwei am 28. und zwei am 29. Dezember. Diese Zahlen ersetzen die vorläufigen aus den ersten zwei Starts. „Nicht belegt“ heißt, dass sich die Bereiche beider Seiten überlappen.

Drei Teile, nur zusammen gemessen. Wie viel jeder einzelne im ganzen Modell beiträgt, können wir nicht sagen.

| Teil | Was es tut | Beleg |
|---|---|---|
| Delta-Zustand mit faulem Grundbild (`gx_delta.py`, braucht 0014) | statt nach jedem Token einen vollen Zustand zu schreiben (786 KB je Schicht), bleibt ein älterer liegen, dazu eine Mitschrift zum Nachspielen der letzten Tokens (37 KB) | nachgespielte gegen übliche Zustände: 69.485.568 Kacheln verglichen, 0 falsche Zahlen (gemessen im laufenden Modell) |
| Beide Expertentabellen mit Skalen in 2 Bit (0015, `gx_experten_dicht.py`) | weniger Bytes je Experte, ohne Verlust an Information. Erste Tabelle samt Aktivierung in einem Kern, ab 5 Zeilen; zweite Tabelle bis 32 Zeilen | Kernprobe: zweite Tabelle bei 3 / 16 Zeilen 43,5 → 37,9 µs / 210,5 → 181,4 µs, erste Tabelle bei 6 / 16 Zeilen 283 → 269 µs / 643 → 623 µs. Kein Bit anders als Hummings wiederholbarer Modus (erste) und als unser geteilter Kern (zweite) |
| Textband (0016, `gx_textband.py`) | jeder Textabschnitt wird nur einmal in Tokens zerlegt, die eigenen Tokens des Modells kommen unverändert zurück, der Präfix-Cache hasht Rohbytes | gleiche Tokens im Test. Wirkt vor dem ersten Token; der Gewinn bei 300.000 Tokens (0,07 bis 0,27 s) ist nur gerechnet |

- Vier und acht Nutzer: Schritt 38,1 → 36,5 ms und 47,2 → 44,6 ms, Tokens/s +6,7 % und +5,2 %.
- Zwei Nutzer: Schritt 27,4 → 26,4 ms; Tokens/s 149,2 (144,6–152,0) → 152,2 (150,8–154,6), nicht belegt.
- Ein Nutzer: Schritt 20,4 → 20,2 ms, etwa die Hälfte der 0,41 ms, die die Kernproben versprachen. Ein zweiter Schritt-Test mit anderen Fragen zeigt denselben Gewinn, 20,2 → 20,0 ms. Unser Güteskript rechnet den Schritt anders und trennt die beiden Seiten nicht (20,3 → 20,2 ms), wegen eines Starts. Tokens/s 90,2 (89,2–91,7) → 92,5 (88,3–96,0), nicht belegt: Sie hängen davon ab, wie viele Entwürfe ein Text durchlässt. Die zuerst gemeldeten +3,3 % haben sich nicht bestätigt.
- Kalt lesen: 24.500 Tokens 6,43 (6,39–6,53) → 6,54 s (6,45–6,61), nicht belegt, aber in 3 von 4 Runden langsamer; 82.000 Tokens 21,55 → 21,60 s, nicht belegt.
- **Güte:** Abstand zum Original auf selbst geschriebenen Texten 0,0404 (95-%-Bereich 0,0372–0,0436) → 0,0403 (0,0375–0,0436), eigene Rechenaufgaben 236 → 235 von 240, Werkzeugaufrufe 192 von 192 auf beiden Seiten. Beide Stände überschreiten unsere selbst gesetzte Grenze von 0,028.
- **Wiederholungszähler, berichtigt:** Seine Treffer haben wir bisher „Endlosschleifen“ genannt. Das war falsch. Er markierte hier 1 → 6 der 240 Antworten, und alle hörten von selbst auf und waren richtig. Dasselbe gilt für alle 65 Treffer in 4.560 gespeicherten Antworten.
- **Antworten, die nicht enden:** Was der Zähler übersah, ist eine Rechenaufgabe, die in 13 von 52 Versuchen an die Grenze von 16.000 Tokens lief. Das gab es auch vor Runde 7: 1 von 4 Versuchen in Runde 6, 2 von 4 in Runde 7, 0 von 4 mit dem Original. Zu wenige für einen Vergleich; eine größere Probe ist eingereiht.
- **Die Abnahmeregel wurde geändert**, nach der ersten der zwei Messrunden. Die alte zählte auch Tokens je Schritt, die vom Text abhängen, und hätte diese Runde nach zwei Starts je Seite durchfallen lassen (8 Nutzer, 1,59 → 1,58). Die neue sieht auf die Zeit je Schritt. Mit vier Starts besteht die Runde beide. Beide Urteile stehen in `results/round7-speed.txt`.
- **Das erste Einspielen nahm sich selbst zurück:** 21,05 ms je Schritt und 266 Tokens/s bei 8 Nutzern, während ein CPU-Auftrag danebenlief. Ohne ihn bestand der zweite Anlauf (ein Start): 20,10 ms und 278 Tokens/s. Dass der Auftrag die Ursache war, ist wahrscheinlich, nicht bewiesen.
- Zusätzlicher Speicher: rund 1,2 GB (0,33 gemessen für die Mitschrift, 0,87 gerechnet für die Skalen).

### Lesekopf

Die Sparse-Attention durchsucht zuerst alle früheren Tokens und behält die besten 2.048. In langen Gesprächen bestimmt das die Zeit: Bei 16.400 neuen Tokens hinter 410.000 im Cache kosteten Bewerten 31,3 % und Auswahl 19,5 % der GPU-Zeit (gemessen).

- **Fund:** Das Modell hat 4 Suchköpfe. Den Kern der Bibliothek gibt es nur ab 32, also waren 28 von 32 gerechneten Köpfen Nullen. Dazu wurde die ganze Tabelle der Bewertungen in den Speicher geschrieben und wieder gelesen.
- **Unser Bau:** ein eigener Kern für 4 Köpfe. Ab 1.024 Zeilen schreibt er die Tabelle gar nicht mehr: Er bewertet rund 2 % der Schlüssel als Stichprobe, leitet je Zeile eine Schwelle ab, legt nur Treffer darüber ab und rechnet die wenigen Zeilen nach, bei denen das nicht reicht.
- **Kernprobe**, Bewerten und Auswahl je 1.000 Zeilen, gegen die Fassung mit 16 Köpfen:

  | Schlüssel, Zeilen | 16 Köpfe | eigener Kern | Anteil |
  |---|---|---|---|
  | 98.000, 3.072 | 10,3 ms | 7,3 ms | 71 % |
  | 98.000, 8.064 | 5,8 ms | 2,2 ms | 38 % |
  | 410.000, 1.024 | 27,5 ms | 15,9 ms | 58 % |
  | 410.000, 3.072 | 27,8 ms | 5,8 ms | 21 % |
  | 410.000, 8.064 | 27,2 ms | 6,5 ms | 24 % |
  | 850.000, 3.072 | 207 ms | 11,1 ms | 5 % |

- Alle Werte waren in jedem geprüften Fall gleich. Bei nur 320 Zeilen ist die Fassung ohne Tabelle langsamer (178 %), kurze Stücke nehmen deshalb eine zweite Fassung, die sie behält (44 bis 61 %).
- **Genutzt** ab 65.536 Schlüsseln, darunter läuft der Weg der Bibliothek. Der Kern dient dem Lesen, nicht dem Schreiben.
- **Nächste Kandidaten:** Start schon ab 16.384 Schlüsseln (gerechnet: Lesen −2 bis −4 % bei 25.000 bis 82.000 Tokens). Eine zweistufige *ungefähre* Suche fand im Median 99,1 % der wahren Treffer, in der schlechtesten Zeile 96,9 %, und liest 37 % der Bytes (gezählt an einer Schicht und einem Text bei rund 70.000 Tokens). Sie braucht einen Gütetest.
- **Ausgeschlossen:** Eine zweistufige *exakte* Suche spart selbst im besten Fall höchstens 28 % der Bytes (gezählt). Die Trefferliste zwischen benachbarten Tokens zu teilen scheitert daran, dass sie nur 36 % davon gemeinsam haben (gezählt an einem gleichförmigen Text).

### Router

**Er lässt sich verbessern, und seit der sechsten Runde ist das im Einsatz.** Der Router wählt in 28 Schichten 10 von 512 Experten. Mistrals Fork verlangt Summen in FP32. vLLM hat einen kleinen Kern, der die 16-Bit-Gewichte behält und in FP32 summiert, schaltet ihn aber nur für Hopper und Rechenzentrums-Blackwell frei. Auf dem GB10 lief der langsame allgemeine Weg mit FP32-Gewichten: doppelt so viele Bytes ohne zusätzliche Information. Patch 0013 lässt die Gewichte in 16 Bit und nimmt bis 4 Zeilen diesen kleinen Kern.

Wir haben diesen kleinen Kern auf dem GB10 mit den echten Router-Gewichten laufen lassen (Kernprobe):

| Zeilen | vorher | kleiner Kern | Abstand zu FP64, vorher → kleiner Kern |
|---|---|---|---|
| 1 | 29,4 µs | 13,5 µs | 8,6e-8 → 7,6e-8 |
| 2 | 35,6 µs | 13,5 µs | 9,7e-8 → 7,7e-8 |
| 3 (1 Nutzer, 2 Entwürfe) | 36,9 µs | 13,5 µs | 9,7e-8 → 7,7e-8 |
| 6 | 34,6 µs | 26,9 µs | 9,8e-8 → 1,3e-7 |
| 16 | 37,9 µs | 26,9 µs | 9,8e-8 → 1,3e-7 |
| 24 | 62,4 µs | 45,1 µs | 1,25e-7 → 1,31e-7 |

- Bei einem Nutzer ist er rund 2,7-mal so schnell und sogar etwas näher am genauen Ergebnis. Ab 6 Zeilen liegt er etwas weiter weg.
- Auch für die Abkling-Tabelle der Delta-Schichten genutzt (13,0 → 8,7 µs bei 3 Zeilen), sollte er gerechnet rund 0,8 ms je Schritt sparen. Im ganzen Modell waren es 0,96 ms, 4,4 % (gemessen, je 4 Starts).
- Klasse: Rundung. Bei Fast-Gleichstand kann ein anderer Experte gewählt werden, deshalb der Gütetest mit 960 eigenen Rechenaufgaben je Seite: vorher 944 richtig, damit 942; von unserem Wiederholungszähler markierte Antworten 15 und 22, davon 11 der 22 in einem einzigen Start; alle hörten von selbst auf und waren richtig. Kein Verlust über die Streuung hinaus, kleinere würden aber nicht auffallen.
- **Nicht geklappt:** das Auffüllen auf 512 Zeilen weglassen (unser Schalter saß in einem Weg für mehrere GPUs und tat nichts, der zuerst gesehene Gewinn war Streuung). **Durch Rechnung ausgeschlossen:** 8-Bit-Gewichte für den Router (höchstens 0,2 ms, ändert die Auswahl), der Router auf der CPU (rund 4 ms), oft gemeinsam gewählte Experten nebeneinander legen (die Leserate hängt nicht daran: 227 GB/s bei 109 Stücken, 222 GB/s bei 63).

### Geprüft, nicht im Einsatz

| Hebel | Ergebnis | Art | Klasse | Stand |
|---|---|---|---|---|
| Lange Entwürfe aus dem bisherigen Gespräch | Datei bearbeiten +35 % (+31 bis +42), 8 Nutzer +12 % (+10 bis +15); Prosa −0,8 %, Denken −1,8 %, Werkzeugaufrufe −2,1 %; Cache −10 % | gemessen, 6 Starts | Entwürfe | unsere vorab gesetzte Regel verfehlt; verbesserte Fassung eingereiht |
| Lese-Kerne aus konnosena/nemochonk-gb10-engine | bei 8.064 Tokens: Delta-Schicht −67 %, Attention −37 bis −50 %, Suche unter 64.500 Schlüsseln −57 bis −75 % | Kernprobe | Rundung, gleicher Abstand zu FP64 | Messung im ganzen Modell eingereiht |
| Beide Expertentabellen in einem Kern, beim Lesen | ab 1.146 Tokens −24 bis −34 % | Kernprobe, künstliche Tabellen | Rundung, mindestens 99,9 % bitgleich | eingereiht |
| Dichter gepackte Gewichte (Trellis, 4,1 statt 4,6 Bit) | größte Tabelle 142,9 (140–152) → 131,0 µs (130–134) bei 3 Zeilen; bei 6 Zeilen kein Gewinn | Kernprobe | **Näherung** | Güte nicht gemessen |
| Gewichte in den Zwischenspeicher vorausladen | Kette eines Blocks 10 bis 13 % kürzer | Kernprobe | der Bauart nach bitgleich | startet im ganzen Modell nicht, Ursache wird gesucht |
| Leseschritte von 16.384 Tokens | 82.000 Tokens −2 % | gemessen, 3 Starts | Rundung | wird wiederholt |

### Entwürfe: nur gerechnet, nichts gemessen

| Idee | Gerechnet |
|---|---|
| Skalengruppen zu 64 statt 32 in den 4-Bit-Tabellen | Schritt −2,2 bis −3,3 %, ungenauer |
| Suche neben anderen Anfragen: Schlüssel im Zwischenspeicher teilen | Schritt −8 bis −9 % bei 300.000 Tokens und einer weiteren Anfrage, allein nichts |
| Delta-Zustand in 16 statt 32 Bit | 1,0 % (1 Nutzer), 2,5 % (8 Nutzer), Fehler können sich aufsummieren |
| Routerkopf in zwei Kerne verschmolzen | 0,7 bis 0,9 ms gegen heute, höchstens 0,15 ms über den kleinen Router-Kern hinaus |
| Festes Fenster statt Suche in der Entwurfsschicht | höchstens 1,6 % bei 300.000 Tokens |

### Hat nicht funktioniert

| Versucht | Was herauskam | Art |
|---|---|---|
| Große Speicherseiten | Schritt 24,55 ms, Basis 24,67: kein Unterschied | gemessen, 2 Starts |
| Leseschritte von 4.096 Tokens | 82.000 Tokens 27,0 statt 25,6 s | gemessen, 3 Starts |
| Niedrigere Temperatur, `min_p`, `top_p` | Temperatur 1,0 allein: 176 von 180 richtig, 3 von unserem Wiederholungszähler markierte Antworten (ob sie von selbst aufhörten, haben wir nicht geprüft). Mit `min_p` 0,02: 168 und 15. `top_p` 0,95: 170 und 12. Temperatur 0,7: 163 und 24 | gemessen |
| Früheren Denktext aus dem Gespräch weglassen | 10,6 % mehr Zeit, weil das Modell mehr schrieb; die Aufgaben waren zu leicht für ein Urteil über die Güte | gemessen, 6 Paare |
| Beide Expertentabellen in einem Kern, beim Schreiben | bitgleich, aber 100 bis 180 % der heutigen Zeit | Kernprobe |
| Nullen-Kernel, der auch die Rechnung leerer Gruppen überspringt | 4 bis 17 % **langsamer** bei 1 und 3 Zeilen | Kernprobe |
| Eigener verschmolzener Delta-Kern | +1,2 % (−2,3 bis +4,9), nicht belegt; ersetzt durch den von 0x666c6f | gemessen, 14 Starts |
| Gewichtstabellen zusammenfassen oder zerlegen | die Tabellen haben vollen Rang; wo es sich lohnen würde, fehlen 13 bis 36 % des Ergebnisses | gezählt |
| Nullen-Kernel für die geteilten Experten | alle Zeilen teilen sich eine Tabelle, bei 24 Zeilen werden 95 % der Spalten gebraucht | gerechnet |

### Rechnen unsere Kerne richtig?

Der Server wiederholt sich nicht Bit für Bit, mit und ohne unsere Änderungen. Wir haben ihn deshalb Texte schreiben und zurücklesen lassen (Stand nach der dritten Runde) und je Token die Log-Wahrscheinlichkeit verglichen. Als Maßstab haben wir dieselben Texte auch zweimal gelesen.

| Texte | Schreiben gegen Lesen | Lesen gegen Lesen |
|---|---|---|
| 36 kurze, eine Anfrage (21.600 Stellen) | 0,052 | 0,052 |
| 108 kurze, acht Anfragen (64.800) | 0,058 | 0,058 |
| 2 lange, eine Anfrage (6.000) | 0,049 | 0,014 |
| 12 lange, acht Anfragen (36.000) | 0,042 | 0,022 |
| **Original**: 2 lange, eine Anfrage (6.000) | 0,046 | 0,044 |
| **Original**: 12 lange, acht Anfragen (36.000) | 0,042 | 0,041 |

(gemessen, mittlere Abweichung.) Bei kurzen Texten trägt das Schreiben nichts Sichtbares bei. Bei langen Texten unterscheiden sich Schreiben und Lesen stärker als zwei Lesungen. **Das Original zeigt denselben Abstand** (ein Start, 28. Dezember); sechs Läufe unserer Stände ergaben 0,026 bis 0,049 (eine Anfrage) und 0,036 bis 0,050 (acht). Bei uns liegen nur zwei Lesungen oft enger beieinander. Grenze: Einzelne Ausreißer waren bei acht Anfragen in unseren Ständen größer (bis 9,9 gegen 3,1). Nach einer großen Abweichung blieben 2 der 144 kurzen Anfragen weiter entfernt, von den 14 langen keine.

Jede Abweichung vom Original im Einzelnen: [AENDERUNGEN-GEGENUEBER-ORIGINAL.md](AENDERUNGEN-GEGENUEBER-ORIGINAL.md); Rohzusammenfassungen: [results/](results/README.md).
