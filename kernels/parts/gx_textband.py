"""gx_textband: Jeder Textabschnitt wird nur einmal in Tokens zerlegt, und die eigenen Tokens des Modells kommen unveraendert zurueck.

Drei Teile, je ein Schalter, Vorgabe aus:
  GX_TEXTBAND=1        Textgedaechtnis. Der Mistral-Zerleger ruft je Abschnitt (Nachricht, Denktext, Argumente) Tekkenizer.encode(text) auf.
                       Das Ergebnis haengt nur vom Text ab. Es wird gemerkt; ein Verlauf kostet danach nur noch das, was neu ist. Tokengleich.
  GX_TEXTBAND_EIGEN=1  Endet eine Antwort, merkt sich das Band je Abschnitt zwischen zwei Steuerzeichen die Tokens, die das Modell wirklich
                       geschrieben hat. Kommt derselbe Text im naechsten Aufruf zurueck, stehen genau diese Tokens im Prompt und der
                       Praefix-Cache trifft die eigene Ausgabe. Gleicher Text, in wenigen Faellen andere Tokens als heute.
                       Regel: Ein schon bekannter Text behaelt seine Tokens, sonst rissen Verlaeufe anderer Chats.
  GX_ROHHASH=1         Hashkette des Praefix-Cache ueber die Rohbytes der Token-Nummern statt ueber Liste, Tupel und pickle.
                       hashlib gibt dabei die Python-Sperre frei (ab 2.048 Byte), die Schritte anderer Chats laufen weiter.

GX_TEXTBAND_MB (256) begrenzt das Gedaechtnis; 1 Mio. Tokens brauchen gerechnet 8 MB Verweise und 5 bis 9 MB Text.
GX_TEXTBAND_STEUER=<Datei> nur fuer den Messstand: Inhalt 0 aus, 1 Band, 2 Band und eigene Tokens, umschaltbar im laufenden Server.
Ins Protokoll gehen nur Zahlen, nie Text."""
import hashlib
import logging
import os
import pickle
import struct
import threading
import time
from array import array
from collections import OrderedDict

log = logging.getLogger("vllm.gx_textband")
EIGEN_AB = 8  # kuerzere Abschnitte lohnen nicht und kommen in fremden Chats eher wortgleich vor
EIGEN_HOECHSTENS = 4096
MELDEN_S = 600.0
_LAENGE = struct.Struct("<I").pack


def rohhash(eltern, tokens, extra) -> bytes:
    """SHA-256 ueber Vorgaenger (32 Byte), Tokenzahl, Tokens als int32 und, falls vorhanden, Zusatzschluessel (Bilder, Salz)."""
    roh = tokens if isinstance(tokens, array) and tokens.typecode == "i" else array("i", tokens)
    h = hashlib.sha256(eltern)
    h.update(_LAENGE(len(roh)))
    h.update(roh)
    if extra is not None:
        h.update(pickle.dumps(extra, protocol=pickle.HIGHEST_PROTOCOL))
    return h.digest()


class Textband:
    def __init__(self, urform, grenze_mb=256.0, eigen=False, steuer=None):
        self._urform = urform  # Tekkenizer.encode, wie ausgeliefert
        self._grenze = int(grenze_mb * 1e6)
        self._steuer = steuer
        self._modus_jetzt = 0 if steuer else (2 if eigen else 1)
        self._gelesen = -1.0
        self._sperre = threading.Lock()
        self._band: OrderedDict = OrderedDict()  # Text -> Tokens, zuletzt benutzt am Ende; die Listen aendert niemand
        self._eigen: OrderedDict = OrderedDict()  # Text -> vom Modell geschriebene Tokens, bis der Text zum ersten Mal zurueckkommt
        self._bytes = 0
        self._zerleger = None
        self._kennung = None
        self._zahlen: list = []
        self._gemeldet = time.monotonic()
        self.z = dict(treffer=0, neu=0, tokens_treffer=0, tokens_neu=0, verdraengt=0, eigen_gemerkt=0, eigen_genutzt=0, eigen_anders=0, fehler=0)

    # --- Einstellungen -------------------------------------------------------------------------------------------------------------
    def modus(self) -> int:
        if self._steuer:
            jetzt = time.monotonic()
            if jetzt - self._gelesen > 0.05:
                self._gelesen = jetzt
                try:
                    with open(self._steuer) as f:
                        self._modus_jetzt = int(f.read(1) or 0)
                except (OSError, ValueError):
                    self._modus_jetzt = 0
        return self._modus_jetzt

    @staticmethod
    def _kenne(z):
        try:
            pfad = str(z.file_path)
        except Exception:
            pfad = ""
        return (z.n_words, z.num_special_tokens, pfad)

    def _gehoert(self, z) -> bool:
        """Ein Band je Wortschatz. Ein zweiter, anderer Zerleger im selben Prozess laeuft am Band vorbei."""
        if z is self._zerleger:
            return True
        with self._sperre:
            if self._zerleger is None:
                self._zahlen = list(range(z.n_words))  # ein Zahlobjekt je Token-Nummer: 8 statt 40 Byte je gemerktem Token
                self._kennung = self._kenne(z)
                self._zerleger = z
                return True
        return self._kenne(z) == self._kennung

    # --- Zerlegen ------------------------------------------------------------------------------------------------------------------
    def zerlege(self, z, s, bos, eos):
        modus = self.modus()
        if modus == 0 or not self._gehoert(z):
            return self._urform(z, s, bos, eos)
        with self._sperre:
            tokens = self._band.get(s)
            if tokens is not None:
                self._band.move_to_end(s)
                self.z["treffer"] += 1
                self.z["tokens_treffer"] += len(tokens)
        if tokens is None:
            tokens = self._neu(z, s, modus)
        aus = tokens.copy()  # der Aufrufer darf seine Liste aendern
        if bos:
            aus.insert(0, z.bos_id)
        if eos:
            aus.append(z.eos_id)
        return aus

    @staticmethod
    def _kosten(s, tokens) -> int:
        return 300 + 2 * len(s) + 8 * len(tokens)

    def _neu(self, z, s, modus):
        zahlen = self._zahlen
        tokens = [zahlen[t] for t in self._urform(z, s, False, False)]  # ausserhalb der Sperre, das ist der teure Teil
        with self._sperre:
            self.z["neu"] += 1
            self.z["tokens_neu"] += len(tokens)
            eigen = self._eigen.pop(s, None)
            if eigen is not None and modus >= 2:
                self.z["eigen_genutzt"] += 1
                if eigen != tokens:
                    self.z["eigen_anders"] += 1
                    tokens = eigen
            schneller = self._band.get(s)
            if schneller is not None:
                return schneller
            self._band[s] = tokens
            self._bytes += self._kosten(s, tokens)
            while self._bytes > self._grenze and len(self._band) > 1:
                alt_s, alt_t = self._band.popitem(last=False)
                self._bytes -= self._kosten(alt_s, alt_t)
                self.z["verdraengt"] += 1
        self.melde()
        return tokens

    # --- Eigene Tokens -------------------------------------------------------------------------------------------------------------
    def eigene(self, detok) -> None:
        """Am Ende einer Antwort: die geschriebenen Tokens je Abschnitt zwischen zwei Steuerzeichen merken. Darf nie eine Antwort stoeren."""
        try:
            z = self._zerleger
            if z is None or detok is None or self.modus() < 2:
                return
            n = z.num_special_tokens
            lauf: list = []
            for t in detok.token_ids[getattr(detok, "prompt_len", 0):]:
                if t < n:
                    self._merke(z, n, lauf)
                    lauf = []
                else:
                    lauf.append(t)
            self._merke(z, n, lauf)
        except Exception:
            self.z["fehler"] += 1
            if self.z["fehler"] <= 3:
                log.warning("gx_textband: eigene Tokens nicht gemerkt", exc_info=True)

    def _merke(self, z, n, lauf) -> None:
        if len(lauf) < EIGEN_AB:
            return
        try:
            text = z._model.decode_bytes([t - n for t in lauf]).decode("utf-8")
        except UnicodeDecodeError:
            return  # halbes Zeichen: dieser Text kann so nicht zurueckkommen
        zahlen = self._zahlen
        with self._sperre:
            if text in self._band:
                return  # schon in einem Prompt gewesen, dessen Tokens gelten weiter
            self._eigen[text] = [zahlen[t] for t in lauf]
            self._eigen.move_to_end(text)
            self.z["eigen_gemerkt"] += 1
            while len(self._eigen) > EIGEN_HOECHSTENS:
                self._eigen.popitem(last=False)

    # --- Zaehler -------------------------------------------------------------------------------------------------------------------
    def stand(self) -> dict:
        return dict(self.z, abschnitte=len(self._band), mb=round(self._bytes / 1e6, 1), wartend=len(self._eigen))

    def melde(self, sofort=False) -> None:
        jetzt = time.monotonic()
        if sofort or jetzt - self._gemeldet > (30.0 if self._steuer else MELDEN_S):
            self._gemeldet = jetzt
            log.info("gx_textband Stand: %s", " ".join(f"{k}={v}" for k, v in self.stand().items()))


BAND = None


def einhaengen(klasse) -> Textband:
    """Ersetzt Tekkenizer.encode fuer den ganzen Prozess. Mehrfach aufrufen schadet nicht."""
    global BAND
    if BAND is None:
        BAND = Textband(
            klasse.encode,
            float(os.environ.get("GX_TEXTBAND_MB", "256")),
            os.environ.get("GX_TEXTBAND_EIGEN") == "1",
            os.environ.get("GX_TEXTBAND_STEUER") or None,
        )
        band = BAND

        def encode(self, s, bos, eos):
            return band.zerlege(self, s, bos, eos)

        klasse.encode = encode
        log.info("gx_textband aktiv: Grenze %.0f MB, eigene Tokens %s, Steuerdatei %s", band._grenze / 1e6, os.environ.get("GX_TEXTBAND_EIGEN") == "1", bool(band._steuer))
    return BAND


def eigene(detok) -> None:
    if BAND is not None:
        BAND.eigene(detok)
