# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Synaptics Incorporated.

"""On-board sentence embeddings with numpy only.

Runs a BERT-style sentence-transformer (exported by tools/export_model.py)
on the CPU: a sentencepiece Unigram tokenizer in plain Python and the
transformer forward pass in numpy. Used by the /api/text endpoint to match
speech-to-text output against a catalogue of actions.
"""
import json
import os
import re
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import numpy as np


class Tokenizer:
    """Unigram (sentencepiece) tokenizer: NFKC, split on spaces, '▁' prefix, Viterbi."""

    def __init__(self, path):
        v = json.load(open(path, encoding="utf-8"))
        self.ids = {}
        scores = []
        for i, (piece, score) in enumerate(v["pieces"]):
            self.ids[piece] = (i, score)
            scores.append(score)
        self.unk, self.bos, self.eos, self.pad = v["unk_id"], v["bos_id"], v["eos_id"], v["pad_id"]
        self.unk_score = min(scores) - 10.0
        self.maxlen = max(len(p) for p, _ in v["pieces"])
        self.cache = {}

    def word(self, w):
        hit = self.cache.get(w)
        if hit is not None:
            return hit
        n = len(w)
        best = [(-1e18, 0, -1)] * (n + 1)      # (score, start, id)
        best[0] = (0.0, 0, -1)
        for end in range(1, n + 1):
            top = (-1e18, 0, -1)
            for start in range(max(0, end - self.maxlen), end):
                if best[start][0] <= -1e17:
                    continue
                e = self.ids.get(w[start:end])
                if e is not None:
                    s = best[start][0] + e[1]
                    if s > top[0]:
                        top = (s, start, e[0])
            if top[2] < 0 and best[end - 1][0] > -1e17:      # unknown character
                top = (best[end - 1][0] + self.unk_score, end - 1, self.unk)
            best[end] = top
        out, i = [], n
        while i > 0:
            _, start, tid = best[i]
            if tid == self.unk and out and out[-1] == self.unk:
                pass                                       # fuse consecutive unknowns
            else:
                out.append(tid)
            i = start
        out.reverse()
        if len(self.cache) < 20000:
            self.cache[w] = out
        return out

    def encode(self, text, max_len=128):
        text = unicodedata.normalize("NFKC", text)
        ids = [self.bos]
        for w in text.split():
            ids.extend(self.word("▁" + w))
        return ids[:max_len - 1] + [self.eos]


def _layer_norm(x, g, b, eps):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * g + b


def _gelu(x):
    # exact GELU, erf by Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7)
    z = x * 0.7071067811865476
    s = np.sign(z)
    a = np.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
               + 0.254829592) * t * np.exp(-a * a)
    return 0.5 * x * (1.0 + s * y)


def _mm(x, w):
    # np.einsum instead of @ everywhere in this file: the board's numpy has no
    # BLAS, and its @ is about 90x slower than einsum on the Cortex-A cores.
    return np.einsum("btk,kn->btn", x, w)


class Encoder:
    def __init__(self, model_dir, threads=2):
        self.cfg = json.load(open(os.path.join(model_dir, "config.json")))
        self.tok = Tokenizer(os.path.join(model_dir, "vocab.json"))
        self.emb = np.load(os.path.join(model_dir, "word_emb.npy"), mmap_mode="r")
        w = np.load(os.path.join(model_dir, "weights.npz"))
        self.w = {k: w[k] for k in w.files}
        # Each dense layer is split by output columns, one part per thread:
        # einsum releases the GIL, so the board's cores work in parallel.
        self.threads = max(1, int(threads))
        self.pool = ThreadPoolExecutor(self.threads - 1) if self.threads > 1 else None
        self.parts = {}
        for k, v in self.w.items():
            if v.ndim == 2 and k.startswith("encoder."):
                self.parts[k] = [np.ascontiguousarray(c) for c in np.array_split(v, self.threads, axis=1)]
        self.lock = threading.Lock()

    def _dense(self, x, name):
        parts = self.parts[name]
        if len(parts) == 1:
            return _mm(x, parts[0])
        futs = [self.pool.submit(_mm, x, p) for p in parts[1:]]
        first = _mm(x, parts[0])
        return np.concatenate([first] + [f.result() for f in futs], axis=-1)

    def _forward(self, batch):
        c, w = self.cfg, self.w
        B = len(batch)
        T = max(len(ids) for ids in batch)
        ids = np.full((B, T), self.tok.pad, dtype=np.int64)
        mask = np.zeros((B, T), dtype=np.float32)
        for i, seq in enumerate(batch):
            ids[i, :len(seq)] = seq
            mask[i, :len(seq)] = 1.0
        x = np.asarray(self.emb[ids.ravel()], dtype=np.float32).reshape(B, T, -1)
        x = x + w["embeddings.position_embeddings.weight"][:T] + w["embeddings.token_type_embeddings.weight"][0]
        x = _layer_norm(x, w["embeddings.LayerNorm.weight"], w["embeddings.LayerNorm.bias"], c["eps"])
        H, D = c["heads"], c["hidden"]
        d = D // H
        neg = ((1.0 - mask) * -1e9)[:, None, None, :]
        scale = 1.0 / float(d) ** 0.5     # a Python float: np.sqrt() would promote to float64
        for L in range(c["layers"]):
            p = "encoder.layer.%d." % L

            def lin(t, name):
                return self._dense(t, p + name + ".weight") + w[p + name + ".bias"]

            def heads(t):
                return t.reshape(B, T, H, d).transpose(0, 2, 1, 3)

            q = heads(lin(x, "attention.self.query"))
            k = heads(lin(x, "attention.self.key"))
            v = heads(lin(x, "attention.self.value"))
            a = np.einsum("bhqd,bhkd->bhqk", q, k) * scale + neg
            a = np.exp(a - a.max(-1, keepdims=True))
            a /= a.sum(-1, keepdims=True)
            ctx = np.einsum("bhqk,bhkd->bhqd", a, v).transpose(0, 2, 1, 3).reshape(B, T, D)
            x = _layer_norm(x + lin(ctx, "attention.output.dense"),
                            w[p + "attention.output.LayerNorm.weight"], w[p + "attention.output.LayerNorm.bias"], c["eps"])
            h = _gelu(lin(x, "intermediate.dense"))
            x = _layer_norm(x + lin(h, "output.dense"),
                            w[p + "output.LayerNorm.weight"], w[p + "output.LayerNorm.bias"], c["eps"])
        assert x.dtype == np.float32, x.dtype
        pooled = (x * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True)
        return pooled

    def embed(self, texts, batch_size=32, normalize=True):
        """Return one row per text: mean-pooled embeddings, unit length by default."""
        seqs = [self.tok.encode(t, self.cfg["max_len"]) for t in texts]
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))   # less padding
        out = np.zeros((len(seqs), self.cfg["hidden"]), dtype=np.float32)
        with self.lock:                     # one forward pass at a time
            for s in range(0, len(order), batch_size):
                idx = order[s:s + batch_size]
                out[idx] = self._forward([seqs[i] for i in idx])
        if normalize:
            out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
        return out


# --------------------------------------------------------------------------
# Command interpreter: text -> (action, target, value)
# --------------------------------------------------------------------------

def norm(s):
    """Lowercase, no accents, words and % only: 'Éteins-moi l'applique !' -> 'eteins moi l applique'."""
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^\w%]+", " ", s)
    return " ".join(s.split())


def _has(rx, s):
    return re.search(rx, s) is not None


def _phrase_in(phrase, text):
    """Whole-word match of a normalised phrase inside normalised text."""
    return bool(phrase) and re.search(r"(^| )" + re.escape(phrase) + r"( |$)", text) is not None


# Keyword rules, applied to norm(text). Embeddings cannot tell "turn on" from
# "turn off" (cosine 0.99), so the polarity of a command comes from these.
RX = {
    "dim": r"\b(baisse[rsz]?|diminue[rsz]?|tamise[rsz]?|monte[rsz]?|augmente[rsz]?|dim|dimmer|brighter|brighten|darker|luminosite|brightness|intensite)\b"
           r"|plus fort|moins fort|turn (it |the \w+ )?(up|down)|%|\bpour ?cent\b|\bpercent\b|\bper cent\b",
    "toggle": r"\b(inverse[rsz]?|bascule[rsz]?|toggle|flip)\b",
    "off": r"\b(eteins?|eteint|eteignez|eteindre|coupe[rsz]?|ferme[rsz]?|desactive[rsz]?|arrete[rsz]?|off)\b",
    "on": r"\b(allume[rsz]?|allumez|rallume[rsz]?|ouvre[rsz]?|active[rsz]?|lance[rsz]?|demarre[rsz]?|start|run)\b|\b(turn|switch|power|put|lights?)\b( \w+){0,4} on\b",
    "up": r"\b(monte[rsz]?|augmente[rsz]?|brighter|brighten|increase|raise)\b|plus fort|plus de lumiere|turn (it |the \w+ )?up",
    "down": r"\b(baisse[rsz]?|diminue[rsz]?|tamise[rsz]?|dim|dimmer|darker|decrease|lower|reduce)\b|moins fort|turn (it |the \w+ )?down",
    "all": r"\b(tout|toute|toutes|tous|all|everything|everywhere|partout)\b",
}

NUM_WORDS = {
    "zero": 0, "un": 1, "une": 1, "one": 1, "deux": 2, "two": 2, "trois": 3, "three": 3, "quatre": 4, "four": 4,
    "cinq": 5, "five": 5, "six": 6, "sept": 7, "seven": 7, "huit": 8, "eight": 8, "neuf": 9, "nine": 9,
    "dix": 10, "ten": 10, "quinze": 15, "fifteen": 15, "vingt": 20, "twenty": 20, "vingts": 20,
    "trente": 30, "thirty": 30, "quarante": 40, "forty": 40, "cinquante": 50, "fifty": 50,
    "soixante": 60, "sixty": 60, "septante": 70, "seventy": 70, "octante": 80, "eighty": 80,
    "nonante": 90, "ninety": 90, "cent": 100, "hundred": 100,
}
LEVEL_WORDS = {"moitie": 50, "half": 50, "demi": 50, "max": 100, "maximum": 100, "fond": 100,
               "full": 100, "min": 5, "minimum": 5}


def extract_level(t):
    """Brightness in percent from normalised text, or None. '40 %', 'à moitié', 'fifty percent'."""
    m = re.search(r"\b(\d{1,3})\s*(%|pour ?cent|percent|per cent)?", t)
    if m and (m.group(2) or _has(RX["dim"], t)):
        return max(0, min(100, int(m.group(1))))
    v = spoken_number(t)
    if v is not None and v <= 100 and (_has(r"%|pour ?cent|percent", t) or _has(RX["dim"], t)):
        return v
    for w, v in LEVEL_WORDS.items():
        if _phrase_in(w, t):
            return v
    return None


COLORS_WORDS = "rouge red orange jaune yellow vert verte green cyan turquoise bleu bleue blue violet violette purple mauve rose pink magenta blanc blanche white neutre neutral chaude chaud warm froide cool cold"
# Words dropped from the text before matching the target: verbs, numbers, politeness.
DROP = set('''allume allumer allumes allumez rallume rallumer eteins eteint eteindre eteignez coupe couper coupes coupez
ferme fermer fermes fermez ouvre ouvrir ouvres ouvrez active activer desactive desactiver arrete arreter baisse baisser
diminue diminuer tamise tamiser monte monter augmente augmenter mets met mettre metez regle regler bascule basculer
inverse inverser lance lancer demarre demarrer execute executer declenche declencher turn switch shut power put set dim
brighten lower raise increase decrease toggle flip run start trigger on off up down please peux peut pourrais pouvez tu
vous could can would you bon euh moi merci ok plait stp svp plus moins fort brighter dimmer darker a to at pour cent
percent per il te s luminosite brightness intensite niveau level scenario scene flow routine mode
verrouille verrouiller deverrouille deverrouiller lock unlock open close stop stoppe halt descends descendre remonte leve
mute unmute muet sourdine silence pause play joue lecture reprends resume suivant suivante next skip precedent precedente
previous volume son sound louder quieter degre degres degree degrees celsius chaud froid frais warmer cooler colder
rechauffe refroidis temperature thermostat chauffage heating clim climatisation couleur color colour en quelle quel quels
quelles combien est ce que qu quoi what whats how is are does do tell dis musique music lumineux remets remettre
chanson morceau titre track song piste''' .split())
DROP |= set(COLORS_WORDS.split())


def target_phrase(text):
    """The part of a command that names the target: 'éteins la lampe du salon stp' -> 'la lampe du salon'."""
    words = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)?|\d+|%", text)
    keep = []
    for w in words:
        n = norm(w)
        if not n or n in DROP or n in NUM_WORDS or n in LEVEL_WORDS or n.isdigit() or n == "%":
            continue
        if n.split()[-1] in DROP:          # "s'il" -> "s il"
            continue
        keep.append(w)
    return " ".join(keep)


# Words that name no particular target: "éteins la lumière" alone is not enough.
GENERIC = set(("lumiere lumieres light lights lumi eclairage lampe lampes lamp lamps ici here maison house home tout "
               "volet volets store stores rideau rideaux blind blinds shutter shutters curtain curtains enceinte speaker "
               "appareil device chanson morceau titre track song piste musique music").split())
STOP = set("le la les l du de des d un une au aux en dans sur the a an of in on at to my mon ma mes".split())


# --------------------------------------------------------------------------
# Intents beyond lights, mapped to Homey capabilities (homey-lib 2.55 names)
# --------------------------------------------------------------------------

# For each intent, the capabilities that can carry it, in order of preference.
# The first one the target device has (and can set) is used. Values:
#   True/False/"enum id" are sent as they are; "level" is a 0-100 % -> 0-1;
#   "temp" is °C; "toggle", "color" and "white" are handled by the API.
CAPS = {
    "on": [("onoff", True), ("homealarm_state", "armed"), ("vacuumcleaner_state", "cleaning")],
    "off": [("onoff", False), ("homealarm_state", "disarmed"), ("vacuumcleaner_state", "docked")],
    "toggle": [("onoff", "toggle")],
    "dim": [("dim", "level"), ("fan_speed", "level")],
    "open": [("windowcoverings_state", "up"), ("windowcoverings_set", 1.0), ("windowcoverings_closed", False),
             ("garagedoor_closed", False)],
    "close": [("windowcoverings_state", "down"), ("windowcoverings_set", 0.0), ("windowcoverings_closed", True),
              ("garagedoor_closed", True)],
    "stop": [("windowcoverings_state", "idle"), ("speaker_stop", True), ("speaker_playing", False)],
    "position": [("windowcoverings_set", "level")],
    "temperature": [("target_temperature", "temp")],
    "lock": [("locked", True)],
    "unlock": [("locked", False)],
    "volume": [("volume_set", "level")],
    "volume_up": [("volume_set", "level"), ("volume_up", True)],
    "volume_down": [("volume_set", "level"), ("volume_down", True)],
    "mute": [("volume_mute", True)],
    "unmute": [("volume_mute", False)],
    "play": [("speaker_playing", True)],
    "pause": [("speaker_playing", False)],
    "next": [("speaker_next", True), ("channel_up", True)],
    "previous": [("speaker_prev", True), ("channel_down", True)],
    "color": [("light_hue", "color")],
    "white": [("light_temperature", "white")],
}
# A room or "all" switched on or off means its lights, never the fridge.
LIGHT_ONLY = {"on", "off", "toggle", "dim", "color", "white"}
# What a question reads, by topic.
READ = {
    "temperature": ["measure_temperature", "target_temperature"],
    "humidity": ["measure_humidity"],
    "power": ["measure_power", "meter_power"],
    "battery": ["measure_battery"],
    "level": ["dim", "volume_set", "windowcoverings_set", "fan_speed"],
    "state": ["onoff", "locked", "windowcoverings_state", "windowcoverings_closed", "garagedoor_closed",
              "windowcoverings_set", "speaker_playing", "homealarm_state", "vacuumcleaner_state",
              "target_temperature", "measure_temperature"],
}
PCT_CAPS = {"dim", "volume_set", "windowcoverings_set", "fan_speed", "light_saturation", "target_humidity"}


# Homey device classes (homey-lib 2.55) as people say them, English then French.
CLASS_WORDS = {
    "airconditioning": ["air conditioning", "air conditioner", "climatisation", "clim"], "airfryer": ["air fryer", "friteuse"],
    "airpurifier": ["air purifier", "purificateur"], "amplifier": ["amplifier", "ampli"], "blinds": ["blinds", "stores"],
    "boiler": ["boiler", "chaudière"], "camera": ["camera", "caméra"], "coffeemachine": ["coffee machine", "machine à café", "cafetière"],
    "cooktop": ["cooktop", "plaque de cuisson"], "curtain": ["curtains", "rideaux"], "dehumidifier": ["dehumidifier", "déshumidificateur"],
    "dishwasher": ["dishwasher", "lave-vaisselle"], "doorbell": ["doorbell", "sonnette"], "dryer": ["dryer", "sèche-linge"],
    "evcharger": ["charger", "borne de recharge"], "fan": ["fan", "ventilateur"], "fireplace": ["fireplace", "cheminée"],
    "freezer": ["freezer", "congélateur"], "fridge": ["fridge", "frigo", "réfrigérateur"], "garagedoor": ["garage door", "porte du garage"],
    "heater": ["heater", "heating", "chauffage", "radiateur"], "heatpump": ["heat pump", "pompe à chaleur"],
    "homealarm": ["alarm", "alarme"], "hood": ["hood", "hotte"], "humidifier": ["humidifier", "humidificateur"],
    "kettle": ["kettle", "bouilloire"], "lawnmower": ["lawn mower", "tondeuse"], "light": ["light", "lumière"],
    "lock": ["lock", "door lock", "serrure"], "mediaplayer": ["media player", "lecteur"], "microwave": ["microwave", "micro-ondes"],
    "oven": ["oven", "four"], "radiator": ["radiator", "heater", "heating", "radiateur", "chauffage"],
    "settopbox": ["set-top box", "décodeur"], "shutterblinds": ["shutters", "volets"], "socket": ["socket", "plug", "prise"],
    "speaker": ["speaker", "enceinte", "haut-parleur"], "sunshade": ["sunshade", "store banne"],
    "thermostat": ["thermostat"], "tv": ["tv", "television", "télé", "télévision"], "vacuumcleaner": ["vacuum", "vacuum cleaner", "aspirateur"],
    "washer": ["washing machine", "machine à laver", "lave-linge"], "waterheater": ["water heater", "chauffe-eau"],
    "windowcoverings": ["blinds", "volets", "stores"],
}


def class_words(cls):
    return CLASS_WORDS.get(cls or "", [cls] if cls and cls not in ("other", "sensor", "button") else [])


CATEGORY_CAPS = {"cover": ("windowcoverings", "garagedoor_closed"),
                 "media": ("speaker_", "volume_", "channel_")}


def in_category(caps, category):
    if not category:
        return True
    return any(c.startswith(CATEGORY_CAPS[category]) for c in caps)


def capability_for(action, caps):
    """(capability, value spec) that carries `action` on a device with these capabilities, or None.

    `caps` maps capability id -> {"setable": bool, ...} as the API returns it.
    """
    for cap, spec in CAPS.get(action, []):
        c = caps.get(cap)
        if c is not None and c.get("setable"):
            return cap, spec
    return None


def abilities(caps):
    """Every intent a device with these capabilities can carry out."""
    return sorted(a for a in CAPS if capability_for(a, caps))


def readable(topic, caps):
    return [c for c in READ.get(topic, READ["state"]) if c in caps]


def supports(target, intent):
    """Can this target carry out the intent? Rooms and 'all' need one member that can."""
    action = intent["action"]
    if target["kind"] == "flow":
        return action == "flow"
    if action == "flow":
        return False
    if target["kind"] == "device":
        caps = target.get("caps", {})
        if action == "query":
            return bool(readable(intent.get("what"), caps))
        return capability_for(action, caps) is not None and in_category(caps, intent.get("category"))
    return bool(members_for(target, intent))


def members_for(target, intent):
    """Devices of a room or of 'all' that the intent applies to."""
    action = intent["action"]
    out = []
    for d in target.get("members", []):
        caps = d.get("caps", {})
        if action == "query":
            ok = bool(readable(intent.get("what"), caps))
        else:
            ok = capability_for(action, caps) is not None and (action not in LIGHT_ONLY or d.get("light"))
            ok = ok and in_category(caps, intent.get("category"))
        if ok:
            out.append(d)
    return out


COLORS = {  # hue 0-1, Homey light_hue
    "rouge": 0.0, "red": 0.0, "orange": 0.08, "jaune": 0.16, "yellow": 0.16, "vert": 0.33, "verte": 0.33,
    "green": 0.33, "cyan": 0.5, "turquoise": 0.48, "bleu": 0.64, "bleue": 0.64, "blue": 0.64,
    "violet": 0.77, "violette": 0.77, "purple": 0.77, "mauve": 0.8, "rose": 0.92, "pink": 0.92, "magenta": 0.85,
}
# light_temperature in Homey: 0 = cold white, 1 = warm white
WHITES = [(r"\b(blanc chaud|warm white|lumiere chaude|warm light|chaleureuse?)\b", 1.0),
          (r"\b(blanc froid|cool white|cold white|lumiere froide|daylight|lumiere du jour)\b", 0.0),
          (r"\b(blanc|blanche|white|neutre|neutral)\b", 0.5)]

IRX = {
    "query": r"^(quel|quelle|quels|quelles|combien|est ce que|est ce qu|est il|est elle|c est quoi|dis moi|what|whats|"
             r"how|is|are|does|do|tell me)\b",
    "polite": r"\b(peux|peut|pourrais|pourriez|pouvez|veux tu|voudrais|can|could|would|will you)\b",
    "q_temperature": r"\b(temperature|degres?|degrees?|chaud|froid|hot|cold|warm)\b",
    "q_humidity": r"\b(humidite|humidity|humide|humid)\b",
    "q_power": r"\b(consommation|consomme|puissance|power|watts?|energie|energy|kwh)\b",
    "q_battery": r"\b(batterie|battery|piles?)\b",
    "q_level": r"\b(luminosite|brightness|niveau|level|volume|position)\b",
    "flowword": r"\b(scenarios?|scenes?|flows?|routines?)\b",
    "unlock": r"\b(deverrouille[rsz]?|deverrouiller|unlock|unlocks)\b",
    "lock": r"\b(verrouille[rsz]?|verrouiller|lock|locks)\b|ferme a cle[f]?",
    "cover": r"\b(volets?|stores?|rideaux?|rideau|persiennes?|blinds?|shutters?|curtains?|covers?|garage|portail|gate)\b",
    "c_open": r"\b(ouvre[rsz]?|ouvrir|monte[rsz]?|remonte[rsz]?|leve[rsz]?|open|raise|up)\b",
    "c_close": r"\b(ferme[rsz]?|fermer|baisse[rsz]?|descends?|descendre|close|lower|shut|down)\b",
    "c_stop": r"\b(stop|stoppe[rsz]?|arrete[rsz]?|halt)\b",
    "unmute": r"\bunmute\b|\b(remets?|reactive|retablis|rallume) le son\b|\bsound back on\b",
    "mute": r"\b(mute|muet|sourdine|silence)\b|\bcoupe[rsz]? (le )?son\b",
    "pause": r"\bpause\b",
    "play": r"\b(play|joue|lecture|reprends?|resume)\b|\b(mets?|lance[rsz]?|joue) (de )?(la )?musique\b|\bplay music\b",
    "next": r"\b(suivant|suivante|next|skip)\b",
    "previous": r"\b(precedent|precedente|previous)\b",
    "volume": r"\b(volume|son|sound)\b|\b(louder|quieter)\b",
    "v_up": r"\b(monte[rsz]?|augmente[rsz]?|plus fort|louder|up|increase|raise)\b",
    "v_down": r"\b(baisse[rsz]?|diminue[rsz]?|moins fort|quieter|down|decrease|lower)\b",
    "temp": r"\b(degres?|degrees?|celsius|temperature|thermostat|chauffage|heating|clim|climatisation)\b|°",
    "temp_unit": r"\b(degres?|degrees?|celsius)\b|°",
    "t_up": r"\b(plus chaud|rechauffe[rsz]?|warmer|heat up|monte[rsz]?|augmente[rsz]?|increase|raise|up)\b",
    "t_down": r"\b(plus frais|plus froid|refroidis|cooler|colder|baisse[rsz]?|diminue[rsz]?|decrease|lower|down)\b",
    "warmer": r"\b(plus chaud|warmer)\b",
    "cooler": r"\b(plus frais|plus froid|cooler|colder)\b",
    "stop": r"\b(stop|stoppe[rsz]?)\b",
}
FR_CUES = set("le la les du des de est quelle quel allume eteins mets ferme ouvre dans et au peux tu stp svp moi lumiere "
              "volets son plus monte baisse lance verrouille chauffage degres".split())
EN_CUES = set("the turn switch is what set in please to of lights light and how can you open close lock volume "
              "louder play degrees heating up down".split())


def language(t):
    w = t.split()
    fr, en = sum(x in FR_CUES for x in w), sum(x in EN_CUES for x in w)
    return "en" if en > fr else "fr"


def extract_number(raw, t):
    """First number in the text: digits ('21,5', '40'), else words (spoken_number). None if none."""
    m = re.search(r"(\d+(?:[.,]\d+)?)", raw)
    if m:
        v = float(m.group(1).replace(",", "."))
        return int(v) if v.is_integer() else v
    return spoken_number(t)


def spoken_number(t):
    """First number said in words: 'vingt et un', 'quatre vingt', 'twenty five', 'dix-neuf et demi'."""
    words = t.split()
    for i, w in enumerate(words):
        if w in NUM_WORDS and w not in ("un", "une", "one"):
            v, j = NUM_WORDS[w], i + 1
            if w == "quatre" and j < len(words) and words[j] in ("vingt", "vingts"):
                v, j = 80, j + 1
            while j < len(words) and words[j] in ("et", "and"):
                j += 1
            if j < len(words) and words[j] in NUM_WORDS and NUM_WORDS[words[j]] < v and v >= 20:
                v += NUM_WORDS[words[j]]
                j += 1
            if j + 1 < len(words) and words[j] == "et" and words[j + 1] == "demi":
                v += 0.5
            return v
    return None


def detect_intent(t, raw, lex, flows_exist):
    """Keyword rules, most specific first. `t` is norm(text) with the matched target name
    removed; `lex` is the target named in the text (or None). Returns an intent dict or None."""
    caps = (lex or {}).get("caps", {})
    num = extract_number(raw, t)
    level = extract_level(t)

    def it(action, **kw):
        return dict(action=action, how="keyword", **kw)

    # questions: "quelle est la température du salon", "is the test switch on"
    if (_has(IRX["query"], t) or raw.strip().endswith("?")) and not _has(IRX["polite"], t):
        for topic in ("temperature", "humidity", "power", "battery", "level"):
            if _has(IRX["q_" + topic], t):
                return it("query", what=topic)
        return it("query", what="state")
    if flows_exist and (_has(IRX["flowword"], t) or (lex and lex["kind"] == "flow")):
        return it("flow")
    # a unit of temperature decides the intent whatever verb was heard:
    # "pause [unk] degrees" is a misheard "put … degrees", never a media pause
    if _has(IRX["temp_unit"], t):
        if num is not None:
            return it("temperature", value=num)
        if _has(IRX["t_up"], t):
            return it("temperature", relative="up")
        if _has(IRX["t_down"], t):
            return it("temperature", relative="down")
        return {"action": "temperature", "how": "keyword", "error": "level_not_understood"}
    if _has(IRX["unlock"], t):
        return it("unlock")
    if _has(IRX["lock"], t):
        return it("lock")
    cover_caps = any(c.startswith("windowcoverings") or c == "garagedoor_closed" for c in caps)
    if _has(IRX["cover"], t) or cover_caps:
        if level is not None or (num is not None and _has(r"%|pour ?cent|percent", t)):
            return it("position", level=level if level is not None else num, category="cover")
        for a in ("stop", "open", "close"):
            if _has(IRX["c_" + a], t):
                return it(a, category="cover")
    if _has(IRX["unmute"], t):
        return it("unmute", category="media")
    if _has(IRX["mute"], t):
        return it("mute", category="media")
    if _has(IRX["pause"], t):
        return it("pause", category="media")
    if _has(IRX["next"], t):
        return it("next", category="media")
    if _has(IRX["previous"], t):
        return it("previous", category="media")
    if _has(IRX["volume"], t):
        if num is not None and num <= 100:
            return it("volume", level=num, category="media")
        if _has(IRX["v_up"], t):
            return it("volume_up", relative="up", category="media")
        if _has(IRX["v_down"], t):
            return it("volume_down", relative="down", category="media")
    if _has(IRX["play"], t):
        return it("play", category="media")
    if _has(IRX["temp"], t) or _has(IRX["warmer"], t) or _has(IRX["cooler"], t):
        if num is not None and _has(IRX["temp"], t):
            return it("temperature", value=num)
        if _has(IRX["warmer"], t) or (_has(IRX["temp"], t) and _has(IRX["t_up"], t)):
            return it("temperature", relative="up")
        if _has(IRX["cooler"], t) or (_has(IRX["temp"], t) and _has(IRX["t_down"], t)):
            return it("temperature", relative="down")
    if num is not None and "target_temperature" in caps and "dim" not in caps and not _has(r"%|pour ?cent|percent", t):
        return it("temperature", value=num)
    for rx, v in WHITES[:2]:
        if _has(rx, t):
            return it("white", value=v, color=re.search(rx, t).group(0))
    for w, h in COLORS.items():
        if _phrase_in(w, t):
            return it("color", value=h, color=w)
    if _has(WHITES[2][0], t):
        return it("white", value=0.5, color=re.search(WHITES[2][0], t).group(0))
    if _has(IRX["stop"], t):
        return it("stop", category="media" if _has(r"\b(musique|music|chanson|song|morceau|track|lecture|son|sound)\b", t) else None)
    if level is not None or _has(RX["dim"], t):
        rel = None
        if level is None:
            rel = "up" if _has(RX["up"], t) else "down" if _has(RX["down"], t) else None
            if rel is None:
                return {"action": "dim", "how": "keyword", "error": "level_not_understood"}
        return it("dim", level=level, relative=rel)
    if _has(RX["toggle"], t):
        return it("toggle")
    hits = [a for a in ("off", "on") if _has(RX[a], t)]
    if len(hits) == 1:
        return it(hits[0])
    return None


ACTIONS = ["on", "off", "dim", "toggle", "flow", "other"]
_OBJ = (["la lumière", "la lampe", "le salon", "la cuisine", "la chambre", "le plafonnier", "les lumières", "la salle de bain"],
        ["the light", "the lamp", "the living room", "the kitchen", "the bedroom", "the ceiling light", "the lights", "the bathroom"])
_FLOW = (["bonne nuit", "cinéma", "réveil", "départ"], ["good night", "movie", "wake up", "leaving home"])
EXEMPLARS = {
    "on": (["allume {o}", "allumer {o}", "mets {o} en marche", "ouvre {o}", "peux-tu allumer {o}", "il fait trop sombre dans {o}",
            "j'ai besoin de lumière dans {o}", "rallume {o}", "il fait noir dans {o}", "on n'y voit rien dans {o}",
            "un peu de lumière dans {o}", "donne-moi de la lumière dans {o}"],
           ["turn on {o}", "switch on {o}", "turn {o} on", "switch {o} on", "lights on in {o}", "can you turn on {o}",
            "it's too dark in {o}", "power on {o}", "I can't see anything in {o}", "I need some light in {o}",
            "give me light in {o}", "light up {o}"]),
    "off": (["éteins {o}", "éteindre {o}", "coupe {o}", "ferme {o}", "peux-tu éteindre {o}", "arrête {o}", "désactive {o}",
             "plus de lumière dans {o}", "je n'ai plus besoin de lumière dans {o}", "on peut éteindre {o}"],
            ["turn off {o}", "switch off {o}", "turn {o} off", "switch {o} off", "lights off in {o}", "can you turn off {o}",
             "shut off {o}", "kill {o}", "I don't need {o} anymore", "no more light in {o}"]),
    "dim": (["baisse {o}", "tamise {o}", "mets {o} à moitié", "règle {o} à 30 %", "diminue la luminosité de {o}", "monte {o}",
             "augmente la luminosité de {o}", "{o} à 70 pour cent"],
            ["dim {o}", "set {o} to 30 percent", "brighten {o}", "lower {o}", "make {o} brighter", "{o} to half brightness",
             "reduce the brightness of {o}", "set the brightness of {o} to 70%"]),
    "toggle": (["inverse {o}", "bascule {o}", "change l'état de {o}"], ["toggle {o}", "flip {o}", "switch {o} over"]),
    "flow": (["lance le scénario {f}", "démarre la routine {f}", "active le mode {f}", "exécute le flow {f}"],
             ["run the {f} flow", "start the {f} scene", "activate {f} mode", "trigger the {f} routine"]),
}
OTHER = ["quelle heure est-il", "quel temps fait-il demain", "raconte-moi une blague", "mets de la musique", "merci beaucoup",
         "bonjour", "euh", "d'accord", "c'est quoi la capitale de la France", "règle un minuteur de cinq minutes",
         "appelle maman", "ajoute du lait à la liste de courses", "comment ça va", "non rien laisse tomber",
         "quelle est la température dehors", "lis-moi mes messages",
         "what time is it", "what's the weather like tomorrow", "tell me a joke", "play some music", "thank you",
         "hello", "um", "okay", "what is the capital of France", "set a timer for five minutes", "call mom",
         "add milk to the shopping list", "how are you", "never mind", "what's the temperature outside", "read my messages"]
OTHER_OBJ = (["mets de la musique dans {o}", "quelle est la température dans {o}", "il y a quelqu'un dans {o}",
              "monte le son dans {o}", "passe l'aspirateur dans {o}", "il fait froid dans {o}"],
             ["play music in {o}", "what's the temperature in {o}", "is anyone in {o}", "turn the volume up in {o}",
              "vacuum {o}", "it's cold in {o}"])


def exemplars():
    out = []
    for a, (fr, en) in EXEMPLARS.items():
        objs = _FLOW if a == "flow" else _OBJ
        for lang, temps in ((0, fr), (1, en)):
            for t in temps:
                for o in objs[lang]:
                    out.append((t.format(o=o, f=o), a))
    out += [(t, "other") for t in OTHER for _ in range(4)]     # weight the small class
    for lang, temps in enumerate(OTHER_OBJ):
        for t in temps:
            for o in _OBJ[lang][2:6]:
                out.append((t.format(o=o), "other"))
    return out


UNK = re.compile(r"[\[<]\s*unk\s*[\]>]", re.I)


class Interpreter:
    """Understands one spoken command, given the current list of targets.

    Targets are dicts built by the API (homey_api.text_targets): {"kind": "device"|"zone"|"all"|"flow",
    "id", "name", "names": [said as is], "texts": [descriptions to embed]}; devices add "caps",
    "light", "zone_id" and "class_names", rooms and "all" add "members".
    """

    def __init__(self, encoder, cache_path, prefix="query: ", min_score=0.89, min_action=0.6, margin=0.015):
        self.enc, self.prefix = encoder, prefix
        self.min_score, self.min_action, self.margin = min_score, min_action, margin
        self.cache_path = cache_path
        self.lock = threading.RLock()      # request threads share the cache and its file
        self.cache = {}
        self.dirty = False
        self.key = json.dumps(encoder.cfg, sort_keys=True)
        try:
            z = np.load(cache_path, allow_pickle=False)
            if str(z["key"]) == self.key:
                self.cache = dict(zip([str(t) for t in z["texts"]], z["vecs"]))
        except (OSError, KeyError, ValueError):
            pass
        ex = exemplars()
        X = self.vectors([t for t, _ in ex])
        Y = np.array([ACTIONS.index(a) for _, a in ex])
        self.W, self.b = self._train(X, Y, len(ACTIONS))
        self.save()

    # -- embeddings with a persistent cache --------------------------------
    def vectors(self, texts):
        with self.lock:
            missing = sorted({t for t in texts if t not in self.cache})
            if missing:
                for t, v in zip(missing, self.enc.embed([self.prefix + t for t in missing])):
                    self.cache[t] = v
                self.dirty = True
            return np.stack([self.cache[t] for t in texts]) if texts else np.zeros((0, self.enc.cfg["hidden"]), np.float32)

    def save(self):
        with self.lock:
            if not self.dirty:
                return
            texts = sorted(self.cache)
            tmp = self.cache_path + ".tmp.npz"
            np.savez(tmp, key=np.array(self.key), texts=np.array(texts), vecs=np.stack([self.cache[t] for t in texts]))
            os.replace(tmp, self.cache_path)
            self.dirty = False

    @staticmethod
    def _train(X, Y, k, l2=1e-4, steps=2000, lr=4.0):
        """Softmax regression on the exemplar embeddings, plain numpy, under a second."""
        W = np.zeros((X.shape[1], k), np.float32)
        b = np.zeros(k, np.float32)
        Yh = np.eye(k, dtype=np.float32)[Y]
        for _ in range(steps):
            z = np.einsum("nd,dk->nk", X, W) + b
            z -= z.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            g = (p - Yh) / len(X)
            W -= lr * (np.einsum("nd,nk->dk", X, g) + l2 * W)
            b -= lr * g.sum(0)
        return W, b

    def classify(self, vec):
        z = np.einsum("d,dk->k", vec, self.W) + self.b
        p = np.exp(z - z.max())
        p /= p.sum()
        return {a: round(float(x), 3) for a, x in zip(ACTIONS, p)}

    # -- the decision ------------------------------------------------------
    def interpret(self, text, targets, default=None):
        # "[unk]" / "<unk>": the speech-to-text's mark for a word it could not recognise
        had_unk = bool(UNK.search(text))
        text = " ".join(UNK.sub(" ", text).split())
        t = norm(text)
        if not t:
            return {"ok": False, "reason": "empty_text"}
        lang = language(t)
        # 1. a target named in the text; its name is removed before reading the
        #    action, so "Test Switch" or "Lampe rouge" cannot look like keywords
        lex, said = self._lexical(t, targets)
        t_act = t
        for n in said:
            t_act = re.sub(r"(^| )" + re.escape(n) + r"( |$)", " ", t_act)
        t_act = " ".join(t_act.split())
        flows_exist = any(x["kind"] == "flow" for x in targets)

        # 2. the intent: keyword rules, then the embedding classifier
        probs = None
        intent = detect_intent(t_act, text.lower(), lex, flows_exist)
        if intent and intent.get("error"):
            return {"ok": False, "reason": intent["error"], "action": intent["action"], "lang": lang}
        if intent is None:
            probs = self.classify(self.vectors([text.strip()])[0])
            action = max(probs, key=probs.get)
            if action == "other" or probs[action] < self.min_action or (action == "flow" and not flows_exist):
                return {"ok": False, "reason": "action_not_understood", "action_scores": probs, "lang": lang}
            intent = {"action": action, "how": "embedding"}
            if action == "dim":
                intent["relative"] = "up" if _has(RX["up"], t_act) else "down" if _has(RX["down"], t_act) else None
                if intent["relative"] is None:
                    return {"ok": False, "reason": "level_not_understood", "action": action, "lang": lang}
        action = intent["action"]

        # 3. the target: named, else closest by embedding, else default or the only capable device
        pool = [x for x in targets if (x["kind"] == "flow") == (action == "flow")]
        if not pool:
            return {"ok": False, "reason": "no_targets", "action": action, "lang": lang}
        target = lex if lex is not None and lex in pool else None
        thow, ranked = "name", []
        phrase = target_phrase(text)
        specific = [w for w in norm(phrase).split() if w not in STOP and w not in GENERIC]
        if target is None and specific:
            ranked = self._rank(self.vectors([phrase])[0], [x for x in pool if x["texts"]])
            close = [r for r in ranked[1:] if ranked[0]["score"] - r["score"] < self.margin]
            if ranked and ranked[0]["score"] >= self.min_score and not close:
                target, thow = ranked[0]["target"], "embedding"
        if target is None and not specific and had_unk:
            # a word was said but not recognised: it may have been the device, so no fallback
            return {"ok": False, "reason": "target_not_recognised", "action": action, "target_phrase": phrase,
                    "lang": lang, "intent": intent}
        if target is None and not specific:
            capable = [x for x in pool if x["kind"] == "device" and supports(x, intent)]
            dflt = [x for x in pool if default and (x["id"] == default or x["name"].lower() == default.lower())]
            plural = _has(r"\b(volets|stores|rideaux|persiennes|blinds|shutters|curtains|lumieres|lights|lampes|lamps)\b", t)
            if dflt and supports(dflt[0], intent):
                target, thow = dflt[0], "default"
            elif plural and len(capable) > 1:
                target, thow = next(x for x in pool if x["kind"] == "all"), "plural"
            elif len(capable) == 1:
                target, thow = capable[0], "only capable device"
        if target is None:
            reason = "no_target_named" if not specific else "target_not_understood"
            out = {"ok": False, "reason": reason, "action": action, "target_phrase": phrase, "lang": lang,
                   "intent": intent}
            if ranked:
                out["candidates"] = self._candidates(ranked)
            return out
        self.save()
        out = {"ok": True, "action": action, "intent": intent, "target": target, "lang": lang,
               "how": {"action": intent["how"], "target": thow}, "target_phrase": phrase}
        if probs:
            out["action_scores"] = probs
        if ranked:
            out["candidates"] = self._candidates(ranked)
        return out

    @staticmethod
    def _candidates(ranked):
        return [{"name": r["target"]["name"], "kind": r["target"]["kind"], "score": r["score"]} for r in ranked[:3]]

    def _lexical(self, t, pool):
        """The target named in the text, and the name phrases found. Full names first."""
        def names(x):
            return [norm(n) for n in x.get("names", [x["name"]]) if norm(n)]

        def found(kind):
            hits = [x for x in pool if x["kind"] == kind and any(_phrase_in(n, t) for n in names(x))]
            return sorted(hits, key=lambda x: -max(len(n) for n in names(x)))

        def said(*xs):
            return [n for x in xs for n in names(x) if _phrase_in(n, t)]
        devs, zones, flows = found("device"), found("zone"), found("flow")
        if flows:
            return flows[0], said(flows[0])
        if not devs:
            # a device's class said instead of its name ("the radiator"): weaker than a
            # name, so it gives way to a room it is not in ("le chauffage dans le salon")
            zids = {z["id"] for z in zones}
            byclass = [x for x in pool if x["kind"] == "device"
                       and any(_phrase_in(norm(c), t) for c in x.get("class_names", []))
                       and (not zones or x.get("zone_id") in zids)]
            if len(byclass) == 1:
                cls = [norm(c) for c in byclass[0].get("class_names", []) if _phrase_in(norm(c), t)]
                return byclass[0], cls + said(*zones)
        if devs:
            if zones:            # "la lampe du salon": prefer the lamp that is in the salon
                inzone = [d for d in devs if d.get("zone_id") in {z["id"] for z in zones}]
                devs = inzone or devs
            return devs[0], said(devs[0], *zones)
        if zones:
            return zones[0], said(zones[0])
        if _has(RX["all"], t):
            return next((x for x in pool if x["kind"] == "all"), None), []
        # a significant word of one name only: "la chambre" -> "Chambre de maître"
        # generic words ("light", "lumière") never pick a target on their own
        words = {w for w in t.split() if len(w) >= 4 and w not in STOP and w not in DROP and w not in GENERIC}

        def sig(x):
            return {w for n in names(x) for w in n.split() if len(w) >= 4 and w not in STOP and w not in GENERIC}
        part = [x for x in pool if x["kind"] != "all" and words & sig(x)]
        kinds = {x["kind"] for x in part}
        pick = None
        if len(part) == 1:
            pick = part[0]
        elif len(part) > 1 and kinds == {"zone", "device"} and len([x for x in part if x["kind"] == "zone"]) == 1:
            z = next(x for x in part if x["kind"] == "zone")
            if all(x.get("zone_id") == z["id"] for x in part if x["kind"] == "device"):
                pick = z
        if pick is None:
            return None, []
        return pick, sorted(words & sig(pick))

    def _rank(self, qv, pool):
        texts = [s for x in pool for s in x["texts"]]
        V = self.vectors(texts)
        sims = np.einsum("nd,d->n", V, qv)
        out, i = [], 0
        for x in pool:
            n = len(x["texts"])
            out.append({"target": x, "score": round(float(sims[i:i + n].max()), 4)})
            i += n
        return sorted(out, key=lambda r: -r["score"])
