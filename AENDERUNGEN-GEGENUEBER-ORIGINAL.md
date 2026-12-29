# Was wir am Modell und am Server geändert haben, und warum

Stand: 28. Dezember 2026. Deutsche Fassung von [CHANGES-FROM-STOCK.md](CHANGES-FROM-STOCK.md). „Original“ heißt: Mistrals Gewichte NemoChonk-Nano-95B-A7B-Preview in Mistrals vLLM-Fork (Commit `16916ca`).
Die Gewichtsdateien auf der Platte sind Mistrals Originale (SHA-256 aller vier Teile geprüft). Alles Folgende passiert beim Laden oder beim Rechnen.

**In einem Satz:** Wir fahren eine auf 4 und 8 Bit gerundete Fassung des Modells, nicht die Originalgenauigkeit. Das ist die eine große Abweichung, sie kostet messbar Treue, und der größte Teil des Tempos kommt daher. Die Kerne darüber rechnen bis auf Rundung dasselbe.

So liest man die Tabellen:

- **Klasse** – *bitgleich*: gleiche Bits in der Kernprobe. *Rundung*: gleiche Formel, andere Reihenfolge der Summen. *Näherung*: andere, gröbere Rechnung. *Ablauf*: ändert, wann gerechnet wird, nicht was.
- **Beleg** – *gemessen* (am Gerät; Spanne über die Serverstarts in Klammern), *gerechnet* (aus Größen oder anderen Messwerten), *Einschätzung* (Urteil ohne Zahl).
- Die Gewinne überlappen sich und dürfen nicht addiert werden.

## 1. FP32: wo es benutzt wird, und dass es nicht unsere Änderung ist

Drei Stellen zählen. An keiner haben wir die Genauigkeit auf FP32 angehoben, an einer haben wir sie gesenkt.

| Stelle | Datei / Mistrals Absicht | Was hier läuft | Wer hat das entschieden |
|---|---|---|---|
| **Router der Experten** (28 Schichten, wählt 10 von 512 Experten) | Gewichte in 16 Bit gespeichert; der Fork verlangt die Rechnung in FP32 (`GateLinear(..., out_dtype=float32, force_fp32_compute=True)`) | Gewichte **liegen** in FP32 und werden in FP32 gerechnet | Mistrals Fork. Für Hopper und Rechenzentrums-Blackwell hat er eigene Kerne, die 16-Bit-Gewichte behalten und in FP32 summieren. GB10 ist keins von beiden, deshalb wandelt `gate_linear.py` die Gewichte nach FP32 und nimmt den allgemeinen Weg. |
| **Zustand der Delta-Schichten** (lineare Attention) | FP32, „as the trainer keeps it“ (`gdp.py`) | FP32, unverändert | Mistrals Fork |
| **Ausgabeschicht (Logits)** | `params.json` verlangt FP32 (`unemb_logits_in_fp32`) | 4-Bit-Gewichte, Ergebnis in **16 Bit**, danach nach FP32 gewandelt | das Rezept E32, das wir nutzen. Das ist **ungenauer** als das Original. |

Warum wir die ersten beiden so gelassen haben:

- **Router.** 16-Bit-Gewichte nach FP32 zu wandeln ist exakt und bringt keine neue Information; es geht um die Summe. Das Ergebnis des Routers ist eine Rangliste, und ein kleiner Fehler kann den zehnten und elften Experten vertauschen (Überlegung, nicht gemessen). Der Preis ist bekannt: 176 MB gelesene Bytes je Token (gerechnet) und 36,9 µs je Aufruf, 1,07 ms je Schreibschritt (gemessen). Ein kleiner vLLM-Kern, der 16-Bit-Gewichte behält und in FP32 summiert, läuft auch auf dem GB10: 13,5 µs je Aufruf bei 3 Zeilen, dort sogar etwas näher am FP64-Ergebnis (Kernprobe, siehe README, „Router“). Bis er im ganzen Modell einen Gütetest bestanden hat, bleibt der heutige Weg.
- **Delta-Zustand.** Er wird durch das ganze Gespräch weitergetragen, Rundungsfehler könnten sich aufsummieren (Einschätzung). Ein 16-Bit-Zustand sparte 1,0 % je Schritt bei einem Nutzer und 2,5 % bei acht (gerechnet). Nicht genutzt.

Was die 16-Bit-Logits bewirken (gerechnet, grob): Zwischen 16 und 32 hat das 16-Bit-Raster Schritte von 0,125, nahe Kandidaten können also auf denselben Wert fallen; die 4-Bit-Gewichte verrauschen jedes Logit um rund 0,14. Wie viel vom gesamten Güteverlust von hier kommt, ist nicht gemessen.

## 2. Genauigkeit der Gewichte: das Rezept E32 (Patch 0001)

Nicht unsere Arbeit: [tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark), Variante E32. Wir haben sie gewählt, also legen wir sie offen.
Grund: Beim GB10 begrenzt der Speicherbus das Tempo, und jedes nicht gelesene Byte Gewicht ist gesparte Zeit.

| Baustein | Mistral liefert | Wir rechnen mit | Klasse | Abstand zu den Originalgewichten (an den echten Tabellen gezählt) |
|---|---|---|---|---|
| Delta-Projektionen, 32 Schichten | 16 Bit | 4 Bit, Gruppen zu 32 | Näherung | 7,9 % |
| Ausgang der Delta-Schichten | 16 Bit | 4 Bit | Näherung | 8,0 % |
| Ausgabeschicht | 16 Bit | 4 Bit | Näherung | 8,0 % |
| Geteilte Experten, 28 Schichten | für 8 Bit trainiert | 4 Bit | Näherung | 8,4 % |
| Dichte Schichten, 4 Stück | für 8 Bit trainiert | 4 Bit | Näherung | 8,6 % |
| Projektionen der Entwurfsschicht (MTP) | 16 oder 8 Bit | 4 Bit | Näherung, betrifft nur Entwürfe | nicht aufgeführt |
| Latente Projektionen der Experten | 16 Bit | 8 Bit (e4m3) | Näherung | 3,0 % |
| **Gewählte Experten** (512 je Schicht) | 4 Bit, dafür trainiert | wie geliefert | unverändert | 0 |
| Sparse-Attention und ihre Suchabfragen | für 8 Bit trainiert | 8 Bit | unverändert | 0 |
| Router | 16 Bit | FP32, exakt gewandelt | unverändert | 0 |

Was es kostet und bringt:

| | Original | E32 | Beleg |
|---|---|---|---|
| Mittlere KL zum Original, 9.725 Stellen | 0,0047 (Original gegen sich selbst, Wert des Rezepts) | 0,0276 | gemessen, ein Lauf |
| Gleiche erste Wahl wie das Original | 97,7 % (Rezept) | 95,1 % | gemessen, ein Lauf |
| GSM-Hard, 400 Aufgaben | 336 richtig | 337 richtig | gemessen, je ein Lauf |
| MGSM deutsch, 250 Aufgaben | 232 richtig | 234 richtig | gemessen, je ein Lauf |
| Eigene Rechenaufgaben, 240 | 238 richtig, 1 vom Wiederholungszähler markiert | 234 richtig, 2 markiert (alle 3 hörten von selbst auf und waren richtig) | gemessen, je 2 Starts |
| 1 Nutzer | 22,5 Tokens/s (22,2–22,8) | 66,9 (66,9–67,0) | gemessen, je 2 Starts, siehe Hinweis |
| 8 Nutzer zusammen | 120,6 (120,4–120,8) | 218,8 (218,6–219,1) | gemessen, je 2 Starts, siehe Hinweis |

Hinweis: In den letzten drei Zeilen liefen beide Seiten mit zwei Entwürfen und Patch 0004; die E32-Seite enthielt außerdem 0005, 0006 und 0007. Der Tempogewinn kommt also nicht vom Rezept allein, und 22,5 ist nicht ganz das unberührte Original. Der Lauf, der sie trennt (28. Dezember, je drei Starts): Original ohne Entwürfe 18,0, Original mit drei Entwürfen 20,0, das Rezept allein 49,7, die vierte Runde 78,2 Tokens/s bei einem Nutzer; 103,3, 114,2, 158,6 und 248,4 bei acht (andere Testfragen als in der Tabelle).
Die Aufgaben zeigen keinen Verlust, der größer wäre als ihre Streuung. Der KL-Wert zeigt einen: Das Modell antwortet öfter anders als das Original, als das Original von sich selbst abweicht.

Das Rezept lenkt außerdem Experten und Attention auf Kerne, die es auf dem GB10 gibt (sonst startet das Modell nicht), rechnet die Aktivierung der Experten in einem Triton-Kern (laut Rezept bitgleich), führt die Entwurfsschritte in einem CUDA-Graphen aus und senkt `CHUNK_SIZE` für Prompt-Logprobs von 1024 auf 128, um Speicher zu sparen.

## 3. Kerne und Server-Code

| Patch | Was und warum | Klasse | Wirkung | Beleg |
|---|---|---|---|---|
| 0002 Lesen | Delta-Schicht liest Prompts mit verschmolzener Faltung und Vorbereitung, ohne Kopien. Herkunft: 0x666c6f | bitgleich in allen 5 geprüften Formen | 82.000 Tokens kalt: 25,57 s (25,49–25,65) → 23,22 s (23,16–23,27) | gemessen, je 3 Starts |
| 0002 Schreiben | Kleine Kerne der Delta-Schicht zu einem verschmolzen. Herkunft: 0x666c6f | **Rundung**, größte Abweichung 7e-7 im Zustand, 5e-4 in der 16-Bit-Ausgabe | Schritt 24,51 ms (24,42–24,70) → 23,42 ms (23,36–23,51) ohne 0009; neben 0009 bei 1 Nutzer kein Gewinn mehr | gemessen, je 6 Starts |
| 0003 | `[THINK]`-Marken werden als Steuerzeichen erkannt. Vorher blieb ein Denkdeckel wirkungslos | Fehlerbehebung | der Deckel wirkt | beobachtet |
| 0004 | Tabellen des Ausgabe-Parsers werden einmal gebaut statt je Anfrage | gleich in 300 von 300 Zufallsfolgen | erstes Token 0,288 s (0,287–0,290) → 0,101 s (0,101–0,102) | gemessen, je 3 Starts |
| 0005 | Entwürfe wählen unter 49.152 häufigen statt 262.144 Tokens | Entwürfe: Näherung; Antwort: siehe unten | 1 Nutzer +9,9 % (95-%-Bereich +5,5 bis +14,3); 8 Nutzer +2,2 % (−1,5 bis +6,1), nicht belegt | gemessen, 14 Starts, Regression |
| 0006 | Zweite Expertentabelle: Spalten mit Eingang null werden nicht gelesen. Die Tabelle wird beim Start an Ort und Stelle umsortiert und gegen das Original geprüft | bitgleich mit Hummings wiederholbarem Modus; Hummings normaler Modus ist selbst nicht wiederholbar | 1 Nutzer +11,5 %, 8 Nutzer +21,2 %; eine zweite Reihe ergab +5,8 % bei 1 Nutzer | gemessen, je 2 Starts |
| 0007 | Suche der Sparse-Attention auf 16 statt 32 Köpfe aufgefüllt (das Modell hat 4) | gleiche Formel, die Füllköpfe sind null | 410.000 Tokens kalt −5,3 %; 98.000 kein Unterschied | gemessen, je 2 Starts |
| 0008 | Eigener Suchkern mit 4 Köpfen, ab 65.536 Schlüsseln | gleiche Werte in der Kernprobe; Gleichstände am letzten Platz können anders ausgehen | 410.000 Tokens kalt: 166,4–169,9 s → 132,8–135,4 s | gemessen, je 3 Läufe |
| 0009 | Gewählte Experten laufen auf einem zweiten GPU-Strom neben der Attention | Ablauf | Schritt 24,56 → 22,39 ms (Starts höchstens 0,03 ms auseinander); 8 Nutzer unverändert | gemessen, je 2 Starts |
| 0010 | Solange ein Prompt noch gelesen wird, füllt die Entwurfsschicht nur ihren Cache | Ablauf; die ausgelassenen Entwürfe würde niemand lesen | 330.000 Tokens kalt: 130,7 / 132,6 s → 126,2 / 125,5 s | gemessen, je 2 Starts |

**Zu den Entwürfen.** Entwürfe sind Vorschläge. Das volle Modell prüft jeden gegen den ganzen Wortschatz; der Bauart nach ändern sie das Tempo, nicht die Verteilung der Antworten.

**Zu „bitgleich“.** Auch ohne unsere Änderungen gibt dieser Server bei Temperatur 0 nicht zweimal denselben Text aus, weil Hummings normaler Modus in wechselnder Reihenfolge summiert. Gleichheit Token für Token lässt sich am ganzen Modell deshalb nicht zeigen. Stattdessen vergleichen wir die Log-Wahrscheinlichkeit jedes geschriebenen Tokens mit dem Wert beim Zurücklesen desselben Textes. Der Abstand blieb im Bereich der älteren Starts: Bei acht Anfragen lag das Mittel über 21.600 Stellen vor der dritten Runde bei 0,052 bis 0,061 und mit ihr bei 0,058 bis 0,059; um mehr als 1 daneben lagen je Start vorher 3 bis 20 Stellen, mit ihr 8 bis 19. Eine feinere Probe vom 28. Dezember (144 Texte, 86.400 Stellen) fand keinen Fehler im Schreibweg: Schreiben gegen Lesen wich um 0,052 (eine Anfrage) und 0,058 (acht) ab, zweimaliges Lesen desselben Textes genauso stark. In 14 längeren Texten wich das Schreiben stärker ab als zweimaliges Lesen (0,049 gegen 0,014 und 0,042 gegen 0,022); das Original zeigt denselben Abstand zwischen Schreiben und Lesen (0,046 und 0,042, ein Start).

## 4. Server-Einstellungen, die von Vorgabe oder Rezept abweichen

| Einstellung | Wert | Warum | Klasse, Beleg |
|---|---|---|---|
| Entwürfe je Schritt | 2 (Rezept: 3) | 1 Nutzer +10,7 % (+5,7 bis +16,0), 8 Nutzer +8,3 % (+3,7 bis +13,1) | nur Entwürfe; gemessen, 14 Starts |
| Entwürfe ab 6 gleichzeitigen Anfragen | 1 | 8 Nutzer 219,1 (218,3–219,6) → 233,4 Tokens/s (232,4–235,2). Gemessen mit Schwelle 3; die eingespielte Schwelle 6 ist nur bei 8 Anfragen bestätigt | nur Entwürfe; gemessen, je 3 Starts |
| `--prefill-schedule-interval` | 3 | laufende Chats schreiben weiter, während ein langer Prompt gelesen wird: 3,8 → 7,9 Tokens/s für vier Chats; der lange Prompt braucht 47,6 → 50,0 s | Ablauf; gemessen, je 4 Durchgänge |
| `--kv-cache-memory-bytes` | 16 GiB | lässt dem Rest der Maschine rund 8 GiB mehr | kein Tempo; gemessen |
| `--prefix-cache-retention-interval` | None | sichert Delta-Zustände dicht; nach einem Bruch im Cache wird mehr vom Gespräch wiederverwendet (22.848 statt 14.784 von 45.062 Tokens) | gemessen, je 1 Start |
| `--gpu-memory-utilization` | 0,70 (Rezept: 0,75) | Speicher wird mit anderen Programmen geteilt | – |
| Attention des Bildteils | `TORCH_SDPA` | der mitgelieferte Kern lädt mit dem Treiber des Rezepts nicht | aus dem Rezept |
| Telemetrie | aus | Privatsphäre | – |
| Abtastung | Temperatur 1,0, kein `min_p`, kein `top_p` | Mistral empfiehlt `min_p 0.005`, das haben wir nicht getestet. Mit `min_p 0.02` markierte unser Wiederholungszähler 15 statt 3 von 180 Antworten; ob sie von selbst aufhörten, haben wir nicht geprüft | gemessen, 180 Antworten je Wert |

Ein kleiner Vorschalter entfernt `chat_template`-Felder aus Anfragen, weil der Weg über den Mistral-Tokenizer sie ablehnt. Er gehört nicht zu diesem Repo.

## 5. Alles zusammen

Dritte Runde (0002, ein Entwurf ab 6 Anfragen, dichte Zustände) gegen den Stand davor, je zwei Starts. **Diese Zahlen sind vorläufig:**

| | vorher | nachher |
|---|---|---|
| Schritt, 1 Nutzer | 22,31 ms | 22,25 ms |
| 8 Nutzer | 217,4 Tokens/s | 244,8 Tokens/s |
| 24.500 Tokens kalt lesen | 7,31 s | 6,67 s |
| 82.000 Tokens kalt lesen | 24,85 s | 22,72 s |
| 330.000 Tokens kalt lesen | 104,8 s | 102,9 s |
| GSM8K, 50 Aufgaben, je Start | 48, 48 | 49, 48 |
| eigene Rechenaufgaben, 120 | 119 | 119 |

Bei einem der beiden Paare rechneten andere Programme auf dem Prozessor mit. Der Gewinn bei 8 Nutzern und der bei 24.500 Tokens zeigen sich in beiden Paaren. Der bei 330.000 Tokens nicht (7 % schneller im ungestörten, 4 % langsamer im gestörten Paar). Wiederholt bei stillem Rechner am 28. Dezember, je drei Starts (Stand vor der dritten Runde → dritte Runde): Schritt 22,49 → 22,18 ms, 1 Nutzer 68,1 → 69,2 Tokens/s, 8 Nutzer 212,6 → 241,1, 24.500 Tokens 7,25 → 6,55 s, 82.000 Tokens 24,5 → 22,3 s, 330.000 Tokens 102,7 → 94,0 s. Der Gewinn bei 330.000 Tokens ist also echt.

## 6. Vierte Runde, im Einsatz seit 28. Dezember, 00:27 Uhr

| Patch | Was | Klasse | Wirkung |
|---|---|---|---|
| 0011 | Die Entwurfsschicht normierte den Eingang ihrer Abkürzung erst, nachdem er überschrieben war (derselbe Fehler wie vLLM #75718) | Fehlerbehebung, nur Entwürfe | Tokens je Schritt +5,0 % (1 Anfrage), +4,5 % (3), +3,9 % (8); Tokens/s rund +2 %, Zeiten durch Fremdlast gestört |
| 0012 | Der Server gab das ganze Gespräch aus, um eine Grammatik zu bauen, die es nie liest (vergleiche vLLM #75904) | gleiche Grammatik in 192 von 192 Anfrageformen | 54,5 → 0,2 ms bei 382 Nachrichten (CPU) |

Die erste Annahmeregel für 0011 (Schritt höchstens 2 % länger) fiel wegen der gestörten Zeiten durch. Sie wurde danach geändert in „mehr Tokens pro Sekunde über alle Starts“; diese Regel ist bei 1, 2, 3, 6 und 8 Anfragen erfüllt (+1,9 bis +3,3 %).
Wiederholt bei stillem Rechner, je drei Starts (dritte → vierte Runde): 1 Nutzer 69,2 → 72,3 Tokens/s (+4,5 %), 3 Nutzer 149,2 → 156,6 (+5,0 %), 8 Nutzer 241,1 → 246,0 (+2,0 %); die Spannen überlappen nicht.

## 6a. Fünfte Runde, im Einsatz seit 28. Dezember, 13:17 Uhr

`GX_NULLSPRUNG_B3=24,8,8`: Beim Schreiben (bis 24 Zeilen) rechnet ein Kern ohne Matrixrechenwerk die zweite Expertentabelle. Der Nullen-Kernel aus 0006 spart bei Null-Spalten nur das *Laden* und multipliziert trotzdem alle 4.096; dieser sammelt die Eingänge ungleich null und summiert nur über sie. Acht Gruppen je Zeile teilen sich die Arbeit, ihre Teilsummen werden in fester Reihenfolge addiert.

- **Kernprobe**, zweite Tabelle allein, echte Tabelle, nachgebildete Eingänge (µs je Aufruf bei 1 / 3 / 6 / 16 / 24 Zeilen): 49,3 / 74,9 / 125,1 / 342,9 / 459,9 → 23,0 / 44,3 / 81,0 / 223,2 / 328,0.
- **Klasse: Rundung.** Gegen Hummings wiederholbaren Modus wich bei 1 bis 16 Zeilen kein Wert ab, bei 24 Zeilen 1 bis 2 von 5,5 Millionen.
- **Ganzes Modell**, je zwei Starts: 1 Nutzer +3,6 %, 8 Nutzer +5,5 %, Lesen unverändert. GSM8K, 50 Aufgaben: 48 und 48 richtig damit, 48 und 49 ohne. Das findet nur grobe Verluste.
- Nach dem Einspielen (ein Start): Schritt 21,22 ms, 8 Nutzer 263,2 Tokens/s.
- **Herkunft:** eigener Code. Die Idee ist nicht neu: tessera und spark.cu enthalten nahe Verwandte (siehe NOTICE).

## 6b. Sechste Runde, im Einsatz seit 28. Dezember, 13:27 Uhr

Patch 0013: Der Router behält seine 16-Bit-Gewichte und rechnet bis 4 Zeilen mit dem kleinen Kern von vLLM, der in FP32 summiert; die Abkling-Tabelle der Delta-Schichten bis 6 Zeilen ebenso. Klasse: Rundung. Die Angaben zum Router in Abschnitt 1 und 2 beschreiben den Stand davor (Gewichte in FP32 gehalten).
Je vier Starts, stiller Rechner: Schritt 22,02 → 21,06 ms, 1 Nutzer +3,8 %, 8 Nutzer +1,3 %, Lesen von 24.500 und 82.000 Tokens −3 %. Güte: 960 Rechenaufgaben je Seite, 944 und 942 richtig. Nach dem Einspielen, zusammen mit der fünften Runde (ein Start): Schritt 20,14 ms, 8 Nutzer 267,1 Tokens/s.

## 6c. Siebte Runde, im Einsatz seit 29. Dezember, 02:58 Uhr

Patches 0014 bis 0016 mit `kernels/parts/` und `kernels/zero_skip/gx_experten_dicht.py`. Kein Gewicht wird weiter gerundet.

- **Delta-Zustand:** weiter FP32. Ein voller Zustand wird nur alle paar Tokens geschrieben (`GX_DELTA_FAUL=4`), dazwischen werden die letzten Tokens mit denselben Befehlen nachgespielt. 69.485.568 Kacheln im laufenden Modell verglichen, keine falsche Zahl. Nahe an Blockgrenzen wird jeder Zustand wie bisher geschrieben, weil der Präfix-Cache ihn dort liest. Klasse: bitgleich.
- **Expertentabellen:** Die Skalen sind auf 2 Bit gepackt, mit Ausweichweg für die wenigen, die nicht passen; jede Tabelle wird beim Laden ausgepackt und verglichen. Die erste Tabelle (5 bis 32 Zeilen) gleicht Bit für Bit Hummings wiederholbarem Modus, der selbst in den letzten Bits von Hummings Vorgabe abweicht. Klasse: Rundung.
- **Textband:** Schon gesehener Text behält seine Tokens. Mit `GX_TEXTBAND_EIGEN=1` kommt die eigene Antwort des Modells mit genau den Tokens zurück, die es geschrieben hat; selten sind das andere, als der Zerleger für denselben Text wählen würde. Die Hashkette des Präfix-Cache nutzt andere Hashes, weiter SHA-256. Klasse: gleicher Text, selten andere Tokens.
- **Ganzes Modell**, je vier Starts: 4 Nutzer +6,7 %, 8 Nutzer +5,2 % Tokens/s; bei 1 und 2 Nutzern ist nur der kürzere Schritt belegt (−0,9 % und −3,8 %). 24.500 Tokens kalt 1,7 % langsamer, nicht belegt. Güte, die geänderte Abnahmeregel und das zurückgenommene erste Einspielen: README, „Runde 7“.

## 6d. Ausgabe-Sieb, im Einsatz seit 29. Dezember, 14:24 Uhr

Die Ausgabeschicht läuft beim Schreiben nicht mehr in 4 Bit. Ein Steckbrief jeder Zeile (32 Hauptrichtungen in 4 Bit, 1.536 Vorzeichen) gibt eine obere Schranke, der Zufall beim Ziehen wird vorher bestimmt und addiert, und nur Zeilen, die noch gewinnen können, werden gerechnet, mit den 16-Bit-Originalgewichten. Die Entwurfsschicht nutzt denselben Kern.

- **Klasse:** näher am Original als vorher, weil die Originalgewichte entscheiden. Ein Sieger geht nur verloren, wenn seine Schätzung um mehr als fünf Standardabweichungen danebenliegt; an 3.740 aufgenommenen Stellen ging keiner verloren, im laufenden Modell wichen 0 von 2.394 Tokens ab.
- **Nicht erfasst:** Schritte mit `min_p`, `top_p`, `top_k`, Strafen oder Logprobs nutzen weiter die Ausgabeschicht in 4 Bit.
- **Ganzes Modell**, je zwei Starts, zwei weitere folgen: 1 Nutzer +13,9 %, 2 Nutzer +10,4 %, 4 Nutzer +6,8 %, 8 Nutzer +4,2 % Tokens/s.

## 7. Versucht und nicht genutzt

- **Router ohne Auffüllen auf 512 Zeilen:** Unser Schalter war wirkungslos. Der Codeweg läuft nur mit mehreren GPUs. Der zuerst gesehene Unterschied war Streuung.
- Große Speicherseiten, Leseschritte von 4.096 Tokens, niedrigere Temperatur, `min_p` 0,02, `top_p` 0,95: kein Gewinn oder schlechter.

## 8. Nicht enthalten

- **Gewichte des Modells.** Siehe den Lizenzabschnitt im README.
- **Unsere Token-Liste für den kleinen Entwurfskopf.** Sie könnte private Texte widerspiegeln. `tools/make_draft_ids.py` baut eine aus eigenen Texten. Der Gewinn von 0005 hängt an dieser Liste.
