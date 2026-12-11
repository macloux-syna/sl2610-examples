# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Synaptics Incorporated.

"""Interpreter test set on a mock home. Usage: test_textcmd.py MODEL_DIR CACHE.npz

Checks the decision (intent + target) of textcmd.Interpreter, plus which members
of a room the API would act on. No Homey needed.
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import textcmd  # noqa: E402


def cap(value=None, setable=True, **kw):
    return dict(value=value, setable=setable, **kw)


ZONES = {"z1": "Salon", "z2": "Cuisine", "z3": "Chambre de maître", "z4": "Salle de bain"}
LIGHT = {"onoff": cap(False), "dim": cap(0.5, min=0, max=1)}
DEVICES = [
    ("Test Switch", "home", True, dict(LIGHT)),
    ("Lampe", "z1", True, dict(LIGHT, light_hue=cap(0.1), light_saturation=cap(1), light_temperature=cap(0.5),
                               light_mode=cap("color"))),
    ("Plafonnier", "z2", True, dict(LIGHT)),
    ("Applique", "z3", True, dict(LIGHT)),
    ("Miroir", "z4", True, {"onoff": cap(False)}),
    ("Dummy Light", None, True, dict(LIGHT)),
    ("Coffee machine", "home", False, {"onoff": cap(False), "target_temperature": cap(16, min=12, max=32, units="°C")}),
    ("Thermostat", "z1", False, {"target_temperature": cap(20, min=4, max=35, units="°C"),
                                 "measure_temperature": cap(19.5, setable=False, units="°C"),
                                 "measure_humidity": cap(45, setable=False, units="%")}),
    ("Volet salon", "z1", False, {"windowcoverings_state": cap("idle"), "windowcoverings_set": cap(1.0)}),
    ("Store chambre", "z3", False, {"windowcoverings_set": cap(0.0)}),
    ("Enceinte", "z1", False, {"volume_set": cap(0.3), "volume_mute": cap(False), "speaker_playing": cap(False),
                               "speaker_next": cap(None), "speaker_prev": cap(None)}),
    ("Porte d'entrée", "home", False, {"locked": cap(True)}),
    ("Aspirateur", "home", False, {"vacuumcleaner_state": cap("docked")}),
    ("Alarme", "home", False, {"homealarm_state": cap("disarmed")}),
    ("Frigo", "z2", False, {"onoff": cap(True), "measure_power": cap(80, setable=False, units="W")}),
    ("Heater", "z2", False, {"onoff": cap(False), "target_temperature": cap(18, min=5, max=30, units="°C"),
                             "measure_temperature": cap(17, setable=False, units="°C")}),
]
CLASSES = {"Test Switch": "light", "Lampe": "light", "Plafonnier": "light", "Applique": "light", "Miroir": "light",
           "Dummy Light": "light", "Coffee machine": "coffeemachine", "Thermostat": "thermostat", "Volet salon": "blinds",
           "Store chambre": "blinds", "Enceinte": "speaker", "Porte d'entrée": "lock", "Aspirateur": "vacuumcleaner",
           "Alarme": "homealarm", "Frigo": "fridge", "Heater": "radiator"}
ALIASES = {"Plafonnier": ["ceiling light"], "Chambre de maître": ["bedroom"], "Salon": ["living room"]}


def build():
    T, devs = [], []
    per_class = {}
    for name in CLASSES.values():
        per_class[name] = per_class.get(name, 0) + 1
    for i, (name, z, light, caps) in enumerate(DEVICES):
        zn = ZONES.get(z)
        names = [name] + ALIASES.get(name, [])
        cw = textcmd.class_words(CLASSES.get(name))
        texts = names + (["%s %s" % (name, zn)] if zn else []) + cw
        d = {"kind": "device", "id": "d%d" % i, "name": name, "names": names, "zone_id": z, "caps": caps,
             "class_names": cw if per_class.get(CLASSES.get(name)) == 1 else [],
             "light": light, "texts": texts}
        T.append(d)
        devs.append(d)
    for z, n in ZONES.items():
        names = [n] + ALIASES.get(n, [])
        T.append({"kind": "zone", "id": z, "name": n, "names": names, "texts": names + ["lumière %s" % n],
                  "members": [d for d in devs if d["zone_id"] == z]})
    T.append({"kind": "all", "id": "all", "name": "all", "names": [], "texts": [], "members": devs})
    for f in ["Bonne nuit", "Film"]:
        T.append({"kind": "flow", "id": f, "name": f, "names": [f], "texts": [f, "scénario %s" % f]})
    return T


# (text, action, target name or None for "rejected", optional dict of intent fields to check)
CASES = [
    # lights (the original set)
    ("allume la lampe du salon", "on", "Lampe"), ("éteins la lampe du salon", "off", "Lampe"),
    ("switch the kitchen light off", "off", "Cuisine"), ("Allume le plafonnier", "on", "Plafonnier"),
    ("éteins le test switch", "off", "Test Switch"), ("turn on test switch", "on", "Test Switch"),
    ("lumière de la chambre à 30 %", "dim", "Chambre de maître", {"level": 30}),
    ("baisse la lumière de la cuisine", "dim", "Cuisine", {"relative": "down"}),
    ("j'ai besoin de lumière dans la cuisine", "on", "Cuisine"),
    ("coupe la lumière de la chambre", "off", "Chambre de maître"), ("ferme la lumière du salon", "off", "Salon"),
    ("ouvre la lumière de la cuisine", "on", "Cuisine"), ("turn the dummy light on", "on", "Dummy Light"),
    ("lights off in the bedroom", "off", "Chambre de maître"), ("il fait noir dans la cuisine", "on", "Cuisine"),
    ("on y voit rien au salon", "on", "Salon"), ("bon, éteins-moi l'applique", "off", "Applique"),
    ("could you switch off the test switch please", "off", "Test Switch"),
    ("mets la lumière du salon plus fort", "dim", "Salon", {"relative": "up"}),
    ("turn off the light in the master bedroom", "off", "Chambre de maître"),
    ("éteins tout", "off", "all"), ("turn off all the lights", "off", "all"),
    ("lance le scénario bonne nuit", "flow", "Bonne nuit"), ("start the movie scene", "flow", "Film"),
    ("mets le salon à cinquante pour cent", "dim", "Salon", {"level": 50}),
    ("allume le miroir de la salle de bain", "on", "Miroir"), ("bascule la lampe", "toggle", "Lampe"),
    ("living room lamp off", "off", "Salon"), ("the ceiling light on please", "on", "Plafonnier"),
    ("lights off in the master bedroom", "off", "Chambre de maître"),
    ("la lumière de la chambre à fond", "dim", "Chambre de maître", {"level": 100}),
    ("turn on the lights in the bathroom", "on", "Salle de bain"),
    ("turn off the light", None, None), ("éteins la lumière", None, None),
    ("quelle heure est-il", None, None), ("raconte-moi une blague", None, None), ("euh", None, None),
    ("what's the weather tomorrow", None, None), ("allume la télé", None, None), ("ok merci", None, None),
    ("shut down the coffee machine", "off", "Coffee machine"),
    ("neutered turn on the coffee mission", "on", "Coffee machine"),
    # temperature
    ("set the coffee machine to 30 degrees", "temperature", "Coffee machine", {"value": 30}),
    ("mets la machine à café à vingt-cinq degrés", "temperature", "Coffee machine", {"value": 25}),
    ("règle le thermostat du salon à 21,5", "temperature", "Thermostat", {"value": 21.5}),
    ("mets le chauffage à 19 degrés dans le salon", "temperature", "Salon", {"value": 19}),
    ("plus chaud dans le salon", "temperature", "Salon", {"relative": "up"}),
    ("make it cooler in the living room", "temperature", "Salon", {"relative": "down"}),
    ("put the coffee machine to fifty degrees", "temperature", "Coffee machine", {"value": 50}),
    # questions
    ("quelle est la température du salon", "query", "Salon", {"what": "temperature"}),
    ("what is the temperature of the coffee machine", "query", "Coffee machine", {"what": "temperature"}),
    ("est-ce que le test switch est allumé", "query", "Test Switch", {"what": "state"}),
    ("is the front door locked", "query", "Porte d'entrée", {"what": "state"}),
    ("est-ce que la porte d'entrée est verrouillée", "query", "Porte d'entrée", {"what": "state"}),
    ("quelle est l'humidité dans le salon", "query", "Salon", {"what": "humidity"}),
    ("combien consomme le frigo", "query", "Frigo", {"what": "power"}),
    ("est-ce que tu peux allumer la lampe", "on", "Lampe"),
    # window coverings
    ("ouvre les volets du salon", "open", "Salon"), ("ferme les volets", "close", "all"),
    ("baisse le store de la chambre", "close", "Store chambre"), ("mets le volet du salon à 40 %", "position", "Volet salon", {"level": 40}),
    ("stop the blinds", "stop", "Volet salon"), ("close the blinds in the living room", "close", "Salon"),
    ("ferme tous les volets", "close", "all"), ("stop the music", "stop", "Enceinte"),
    # locks
    ("verrouille la porte d'entrée", "lock", "Porte d'entrée"), ("unlock the front door", "unlock", "Porte d'entrée"),
    ("déverrouille la porte", "unlock", "Porte d'entrée"),
    # media
    ("monte le son de l'enceinte", "volume_up", "Enceinte"), ("mets le volume à 30", "volume", "Enceinte", {"level": 30}),
    ("coupe le son", "mute", "Enceinte"), ("remets le son", "unmute", "Enceinte"),
    ("mets de la musique dans le salon", "play", "Enceinte"), ("pause the music", "pause", "Enceinte"),
    ("chanson suivante", "next", "Enceinte"), ("louder in the living room", "volume_up", "Enceinte"),
    # colour
    ("mets la lampe du salon en rouge", "color", "Lampe", {"value": 0.0}),
    ("turn the lamp blue", "color", "Lampe", {"value": 0.64}),
    ("lumière blanc chaud dans le salon", "white", "Salon", {"value": 1.0}),
    # device classes as names (2026-12-11: "turn on the radiator" for a device named Heater)
    ("turn on the radiator", "on", "Heater"), ("allume le radiateur", "on", "Heater"),
    ("mets le chauffage à 20 degrés", "temperature", "Heater", {"value": 20}),
    ("quelle est la température du radiateur", "query", "Heater", {"what": "temperature"}),
    ("turn off the heater in the kitchen", "off", "Heater"),
    # speech-to-text noise (2026-12-11 tests from the decoder)
    ("pause [unk] degrees", None, None), ("[unk] degrees", None, None), ("[unk]", None, None),
    ("turn on [unk]", None, None), ("put the heater at [unk] twenty degrees", "temperature", "Heater", {"value": 20}),
    ("pause the coffee machine at twenty degrees", "temperature", "Coffee machine", {"value": 20}),
    ("turn on the <unk> radiator", "on", "Heater"),
    # other device kinds through on/off
    ("lance l'aspirateur", "on", "Aspirateur"), ("active l'alarme", "on", "Alarme"),
    ("désactive l'alarme", "off", "Alarme"),
]


def main():
    enc = textcmd.Encoder(sys.argv[1])
    t0 = time.time()
    I = textcmd.Interpreter(enc, sys.argv[2])
    print("init %.1fs" % (time.time() - t0))
    T = build()
    ok = 0
    for case in CASES:
        q, action, target = case[:3]
        want = case[3] if len(case) > 3 else {}
        r = I.interpret(q, T, default=None)
        if r["ok"]:
            it = r["intent"]
            sup = textcmd.supports(r["target"], it)
            mem = [m["name"] for m in textcmd.members_for(r["target"], it)] if r["target"]["kind"] in ("zone", "all") else []
            same = r["target"]["name"] == target or (mem and mem == [target])   # a room whose only match is that device
            good = it["action"] == action and bool(same) and all(it.get(k) == v for k, v in want.items())
            info = "%s/%s %s [%s,%s]%s%s" % (it["action"], r["target"]["name"],
                                             {k: it[k] for k in ("level", "relative", "value", "what") if it.get(k) is not None},
                                             r["how"]["action"], r["how"]["target"], " members=%s" % mem if mem else "",
                                             "" if sup else " UNSUPPORTED")
            if it.get("category") == "cover" and any(m in mem for m in ("Enceinte", "Frigo", "Lampe")):
                good, info = False, info + " NOT A COVER!"
            if r["target"]["kind"] in ("zone", "all") and it["action"] in textcmd.LIGHT_ONLY and "Frigo" in mem:
                good, info = False, info + " FRIDGE!"
        else:
            good = target is None
            info = "REJECT %s %s" % (r["reason"], " ".join("%s:%.3f" % (c["name"], c["score"]) for c in r.get("candidates", [])[:2]))
        ok += good
        print("%s %-48s %s" % ("OK " if good else "BAD", q, info))
    print(ok, "/", len(CASES))
    return ok == len(CASES)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
