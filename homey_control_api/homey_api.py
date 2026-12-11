#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Synaptics Incorporated.
"""Homey Control API: a small REST layer over the Homey Self-Hosted Server API.

Python standard library only (numpy for text commands). Configuration is read
from config.json next to this file (override with HOMEY_API_CONFIG):

    {
      "homey_url":   "http://127.0.0.1:4859",
      "homey_token": "<Homey API key>",
      "listen":      "0.0.0.0",
      "port":        8090,
      "api_token":   "<token clients must send>"   (optional, empty = no auth)
    }

Text commands (POST /api/text) are configured with the text_* keys below.
"""

import hmac
import json
import logging
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VERSION = "1.3.0"
LOG = logging.getLogger("homey-api")

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.environ.get("HOMEY_API_CONFIG", os.path.join(HERE, "config.json"))


def _default_model():
    """model/ next to this file, else the examples repository's shared models folder."""
    local = os.path.join(HERE, "model")
    if os.path.isdir(local):
        return local
    models = os.environ.get("MODELS") or os.path.join(os.path.dirname(HERE), "models")
    return os.path.join(models, "multilingual-e5-small-numpy")


DEFAULTS = {
    "homey_url": "http://127.0.0.1:4859",
    "homey_token": "",
    "listen": "0.0.0.0",
    "port": 8090,
    "api_token": "",
    "virtual_devices": True,
    "state_file": os.path.join(HERE, "virtual-state.json"),
    "text_enabled": True,
    "text_model": _default_model(),
    "text_cache": os.path.join(HERE, "text-cache.npz"),
    "text_threads": 2,
    "text_min_score": 0.89,
    "text_dim_step": 20,
    "text_temp_step": 1,
    "text_default_target": "",
    "text_aliases": {},
}


ENV_KEYS = set()      # settings given by HOMEY_API_* variables


def load_config():
    cfg = dict(DEFAULTS)
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH) as f:
            cfg.update(json.load(f))
    for key in DEFAULTS:
        env = os.environ.get("HOMEY_API_" + key.upper())
        if env:
            if key in ("port", "text_threads", "text_dim_step"):
                env = int(env)
            elif key in ("text_temp_step", "text_min_score"):
                env = float(env)
            elif key == "text_aliases":
                env = json.loads(env)
            elif key in ("virtual_devices", "text_enabled"):
                env = env.lower() in ("1", "true", "yes", "on")
            cfg[key] = env
            ENV_KEYS.add(key)
    cfg["homey_url"] = cfg["homey_url"].rstrip("/")
    return cfg


CFG = load_config()
CFG_LOCK = threading.Lock()


def save_config(updates):
    """Write settings into config.json (owner-only, atomic) and apply them now."""
    with CFG_LOCK:
        try:
            with open(CONFIG_PATH) as f:
                saved = json.load(f)
        except FileNotFoundError:
            saved = {}
        except ValueError as e:
            raise ApiError(500, "config_unreadable", "%s is not valid JSON: %s" % (CONFIG_PATH, e)) from None
        for k, v in updates.items():
            if v is None:
                saved.pop(k, None)
            else:
                saved[k] = v
        tmp = CONFIG_PATH + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(saved, f, indent=2)
            f.write("\n")
        os.replace(tmp, CONFIG_PATH)
        for k, v in updates.items():
            CFG[k] = DEFAULTS[k] if v is None else v


class ApiError(Exception):
    def __init__(self, status, code, message, details=None):
        super().__init__(message)
        self.status, self.code, self.message, self.details = status, code, message, details


# --------------------------------------------------------------------------
# Homey client
# --------------------------------------------------------------------------

def homey(method, path, body=None, timeout=15, token=None, url=None):
    token, url = token or CFG["homey_token"], url or CFG["homey_url"]
    if not token:
        raise ApiError(503, "homey_not_configured",
                       "No Homey API key configured (PUT /api/config/homey, or homey_token in config.json)")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url + path, data=data, method=method)
    req.add_header("Authorization", "Bearer " + token)
    req.add_header("Accept", "application/json")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:
        try:
            info = json.loads(e.read())
            msg = info.get("error_description") or info.get("error") or str(e)
        except Exception:
            msg = str(e)
        if e.code in (401, 403):
            raise ApiError(502, "homey_unauthorized",
                           "Homey rejected the API key: " + msg) from None
        if e.code == 404:
            raise ApiError(404, "not_found", msg) from None
        raise ApiError(502, "homey_error", msg, {"homey_status": e.code}) from None
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise ApiError(502, "homey_unreachable", "Cannot reach Homey: %s" % e) from None


# --------------------------------------------------------------------------
# Virtual (dummy) devices: live inside this service, for testing without Homey
# --------------------------------------------------------------------------

VIRTUAL_PREFIX = "virtual-"
VIRTUAL_ZONE = {"id": "virtual-zone", "name": "Virtual"}


def _vcap(value, typ, title, **extra):
    return dict(value=value, type=typ, title=title, setable=True, getable=True, **extra)


VIRTUAL_DEFAULTS = {
    "virtual-light": {
        "id": "virtual-light", "name": "Dummy Light", "class": "light",
        "zone": VIRTUAL_ZONE["id"], "available": True, "driverId": "virtual:light",
        "capabilitiesObj": {
            "onoff": _vcap(False, "boolean", "Turned on"),
            "dim": _vcap(1.0, "number", "Dim level", min=0, max=1),
        },
    },
}
VLOCK = threading.Lock()
VSTATE = {}


def virtual_load():
    VSTATE.clear()
    if not CFG["virtual_devices"]:
        return
    VSTATE.update(json.loads(json.dumps(VIRTUAL_DEFAULTS)))
    try:
        with open(CFG["state_file"]) as f:
            saved = json.load(f)
        for did, caps in saved.items():
            for cid, val in caps.items():
                if did in VSTATE and cid in VSTATE[did]["capabilitiesObj"]:
                    VSTATE[did]["capabilitiesObj"][cid]["value"] = val
    except (OSError, ValueError):
        pass


def virtual_set(dev_id, cap_id, value):
    with VLOCK:
        VSTATE[dev_id]["capabilitiesObj"][cap_id]["value"] = value
        data = {d: {c: v["value"] for c, v in dev["capabilitiesObj"].items()}
                for d, dev in VSTATE.items()}
        try:
            tmp = CFG["state_file"] + ".tmp"
            with open(tmp, "w") as f:
                json.dump(data, f)
            os.replace(tmp, CFG["state_file"])
        except OSError as e:
            LOG.warning("cannot save virtual state: %s", e)
    LOG.info("virtual device %s: %s = %s", dev_id, cap_id, value)


# --------------------------------------------------------------------------
# Domain helpers
# --------------------------------------------------------------------------

def zones_map():
    zones = homey("GET", "/api/manager/zones/zone/") or {}
    return {zid: z.get("name") for zid, z in zones.items()}


def simplify(dev, zones=None):
    caps = {}
    for cid, c in (dev.get("capabilitiesObj") or {}).items():
        caps[cid] = {
            "value": c.get("value"),
            "type": c.get("type"),
            "title": c.get("title"),
            "units": c.get("units"),
            "setable": c.get("setable", False),
            "getable": c.get("getable", True),
            "min": c.get("min"),
            "max": c.get("max"),
        }
        caps[cid] = {k: v for k, v in caps[cid].items() if v is not None}
    zone_id = dev.get("zone")
    out = {
        "id": dev.get("id"),
        "name": dev.get("name"),
        "class": dev.get("virtualClass") or dev.get("class"),
        "zone": {"id": zone_id, "name": (zones or {}).get(zone_id)},
        "available": dev.get("available", True),
        "driver": dev.get("driverId") or dev.get("driverUri"),
        "capabilities": caps,
    }
    if "onoff" in caps:
        out["on"] = caps["onoff"].get("value")
    return out


def all_devices():
    """Virtual devices plus Homey's. Without a Homey key, only virtual ones."""
    out = [simplify(d, {VIRTUAL_ZONE["id"]: VIRTUAL_ZONE["name"]}) for d in VSTATE.values()]
    if not CFG["homey_token"] and out:
        return out
    devs = homey("GET", "/api/manager/devices/device/") or {}
    zones = zones_map()
    return out + [simplify(d, zones) for d in devs.values()]


def is_light(d):
    return d["class"] == "light" or "light_hue" in d["capabilities"] or (
        "dim" in d["capabilities"] and d["class"] in ("light", "socket", "other"))


def find_device(ref):
    """Resolve a device by id, or by name (case-insensitive, exact then unique prefix)."""
    devs = all_devices()
    for d in devs:
        if d["id"] == ref:
            return d
    low = ref.lower()
    exact = [d for d in devs if (d["name"] or "").lower() == low]
    if len(exact) == 1:
        return exact[0]
    partial = exact or [d for d in devs if low in (d["name"] or "").lower()]
    if len(partial) == 1:
        return partial[0]
    if not partial:
        raise ApiError(404, "device_not_found", "No device matches '%s'" % ref)
    raise ApiError(409, "ambiguous_device", "Several devices match '%s'" % ref,
                   {"matches": [{"id": d["id"], "name": d["name"]} for d in partial]})


def coerce(cap, value):
    t = cap.get("type")
    if t == "boolean":
        if isinstance(value, str):
            v = value.strip().lower()
            if v in ("true", "on", "1", "yes"):
                return True
            if v in ("false", "off", "0", "no"):
                return False
            raise ApiError(400, "invalid_value", "Expected a boolean")
        return bool(value)
    if t == "number":
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ApiError(400, "invalid_value", "Expected a number") from None
        if "min" in cap and value < cap["min"] or "max" in cap and value > cap["max"]:
            raise ApiError(400, "out_of_range", "Value must be between %s and %s"
                           % (cap.get("min"), cap.get("max")))
        return int(value) if value.is_integer() and cap.get("decimals", 0) == 0 else value
    return value


def set_capability(dev, cap_id, value):
    cap = dev["capabilities"].get(cap_id)
    if cap is None:
        raise ApiError(400, "unsupported_capability",
                       "Device '%s' has no capability '%s'" % (dev["name"], cap_id),
                       {"capabilities": sorted(dev["capabilities"])})
    if not cap.get("setable"):
        raise ApiError(400, "read_only_capability", "Capability '%s' is read-only" % cap_id)
    value = coerce(cap, value)
    if dev["id"].startswith(VIRTUAL_PREFIX):
        virtual_set(dev["id"], cap_id, value)
    else:
        homey("PUT", "/api/manager/devices/device/%s/capability/%s"
              % (urllib.parse.quote(dev["id"]), urllib.parse.quote(cap_id)), {"value": value})
    return {"device": {"id": dev["id"], "name": dev["name"]},
            "capability": cap_id, "value": value, "previous": cap.get("value")}


def power(dev, action):
    if "onoff" not in dev["capabilities"]:
        raise ApiError(400, "unsupported_capability",
                       "Device '%s' cannot be switched on/off" % dev["name"])
    if action == "toggle":
        target = not bool(dev["capabilities"]["onoff"].get("value"))
    else:
        target = action == "on"
    res = set_capability(dev, "onoff", target)
    res["on"] = target
    return res


# --------------------------------------------------------------------------
# HTTP layer
# --------------------------------------------------------------------------

ROUTES = []


def route(method, pattern):
    def deco(fn):
        ROUTES.append((method, re.compile("^" + pattern + "$"), fn))
        return fn
    return deco


def body_value(body, query):
    if isinstance(body, dict) and "value" in body:
        return body["value"]
    if "value" in query:
        return query["value"]
    raise ApiError(400, "missing_value", "Send {\"value\": ...} in the JSON body")


@route("GET", "/api/health")
def r_health(q, b):
    out = {"status": "ok", "version": VERSION, "homey_url": CFG["homey_url"],
           "homey_configured": bool(CFG["homey_token"]),
           "virtual_devices": sorted(VSTATE), "text_commands": TEXT["state"]}
    try:
        homey("GET", "/api/manager/devices/device/", timeout=5)
        out["homey"] = "connected"
    except ApiError as e:
        out["homey"] = e.code
        out["status"] = "degraded"
    return out


@route("GET", "/api/zones")
def r_zones(q, b):
    out = [dict(VIRTUAL_ZONE, parent=None)] if VSTATE else []
    if CFG["homey_token"] or not out:
        zones = homey("GET", "/api/manager/zones/zone/") or {}
        out += [{"id": z["id"], "name": z.get("name"), "parent": z.get("parent")}
                for z in zones.values()]
    return out


@route("GET", "/api/devices")
def r_devices(q, b):
    devs = all_devices()
    if q.get("class"):
        devs = [d for d in devs if d["class"] == q["class"]]
    if q.get("zone"):
        z = q["zone"].lower()
        devs = [d for d in devs if d["zone"]["id"] == q["zone"] or (d["zone"]["name"] or "").lower() == z]
    if q.get("capability"):
        devs = [d for d in devs if q["capability"] in d["capabilities"]]
    if q.get("q"):
        s = q["q"].lower()
        devs = [d for d in devs if s in (d["name"] or "").lower()]
    return sorted(devs, key=lambda d: (d["zone"]["name"] or "", d["name"] or ""))


@route("GET", "/api/lights")
def r_lights(q, b):
    return [d for d in r_devices(q, b) if is_light(d)]


@route("POST", "/api/lights/(on|off)")
def r_lights_all(q, b, action):
    lights = [d for d in r_lights(q, b) if "onoff" in d["capabilities"] and d["available"]]
    results = []
    for d in lights:
        try:
            results.append(power(d, action))
        except ApiError as e:
            results.append({"device": {"id": d["id"], "name": d["name"]},
                            "error": {"code": e.code, "message": e.message}})
    return {"action": action, "count": len(results), "results": results}


@route("GET", "/api/devices/([^/]+)")
def r_device(q, b, ref):
    return find_device(ref)


@route("POST", "/api/devices/([^/]+)/(on|off|toggle)")
def r_power(q, b, ref, action):
    return power(find_device(ref), action)


@route("GET", "/api/devices/([^/]+)/capabilities/([^/]+)")
def r_cap_get(q, b, ref, cap):
    d = find_device(ref)
    if cap not in d["capabilities"]:
        raise ApiError(404, "unsupported_capability", "No capability '%s'" % cap,
                       {"capabilities": sorted(d["capabilities"])})
    return {"device": {"id": d["id"], "name": d["name"]}, "capability": cap,
            **d["capabilities"][cap]}


@route("PUT", "/api/devices/([^/]+)/capabilities/([^/]+)")
def r_cap_set(q, b, ref, cap):
    return set_capability(find_device(ref), cap, body_value(b, q))


@route("POST", "/api/devices/([^/]+)/dim")
def r_dim(q, b, ref):
    """Brightness in percent (0-100) -> Homey dim (0-1)."""
    d = find_device(ref)
    pct = body_value(b, q)
    try:
        pct = float(pct)
    except (TypeError, ValueError):
        raise ApiError(400, "invalid_value", "Brightness must be a number 0-100") from None
    if not 0 <= pct <= 100:
        raise ApiError(400, "out_of_range", "Brightness must be between 0 and 100")
    res = set_capability(d, "dim", round(pct / 100, 2))
    res["brightness"] = pct
    return res


@route("GET", "/api/flows")
def r_flows(q, b):
    out = []
    for kind, path in (("flow", "/api/manager/flow/flow/"),
                       ("advanced", "/api/manager/flow/advancedflow/")):
        try:
            flows = homey("GET", path) or {}
        except ApiError as e:
            if e.code == "not_found":
                continue
            raise
        for f in flows.values():
            out.append({"id": f["id"], "name": f.get("name"), "type": kind,
                        "enabled": f.get("enabled", True),
                        "triggerable": f.get("triggerable", False)})
    return sorted(out, key=lambda f: f["name"] or "")


@route("POST", "/api/flows/([^/]+)/trigger")
def r_flow_trigger(q, b, ref):
    flows = r_flows(q, b)
    match = [f for f in flows if f["id"] == ref] or \
            [f for f in flows if (f["name"] or "").lower() == ref.lower()]
    if not match:
        raise ApiError(404, "flow_not_found", "No flow matches '%s'" % ref)
    f = match[0]
    path = "advancedflow" if f["type"] == "advanced" else "flow"
    homey("POST", "/api/manager/flow/%s/%s/trigger" % (path, urllib.parse.quote(f["id"])), {})
    return {"flow": {"id": f["id"], "name": f["name"]}, "triggered": True}


# --------------------------------------------------------------------------
# Homey connection settings: change the Homey API key without a restart
# --------------------------------------------------------------------------

def _masked(key):
    return ("…" + key[-4:]) if key and len(key) > 12 else ("set" if key else None)


def _config_guard():
    if not CFG.get("api_token"):
        raise ApiError(403, "config_locked", "Set api_token first: without a client token anyone on the "
                       "network could change the Homey key")


def _homey_status(token=None, url=None):
    try:
        devs = homey("GET", "/api/manager/devices/device/", timeout=8, token=token, url=url) or {}
        return "connected", len(devs)
    except ApiError as e:
        return e.code, None


@route("GET", "/api/config/homey")
def r_config_get(q, b):
    _config_guard()
    status, n = _homey_status() if CFG["homey_token"] else ("homey_not_configured", None)
    out = {"url": CFG["homey_url"], "configured": bool(CFG["homey_token"]), "key": _masked(CFG["homey_token"]),
           "status": status}
    if n is not None:
        out["devices"] = n
    if ENV_KEYS & {"homey_token", "homey_url"}:
        out["from_environment"] = sorted(ENV_KEYS & {"homey_token", "homey_url"})
    return out


@route("PUT", "/api/config/homey")
def r_config_set(q, b):
    """{"key": "...", "url": optional, "verify": true}: try the key on Homey, then save and use it."""
    _config_guard()
    if not isinstance(b, dict):
        raise ApiError(400, "missing_value", "Send {\"key\": \"<Homey API key>\"} and optionally \"url\"")
    key = b.get("key", b.get("token"))
    url = b.get("url")
    if key is not None and (not isinstance(key, str) or not key.strip()):
        raise ApiError(400, "invalid_value", "key must be a non-empty string")
    if url is not None:
        if not isinstance(url, str) or not re.match(r"^https?://[^\s/]+", url):
            raise ApiError(400, "invalid_value", "url must look like http://host:port")
        url = url.rstrip("/")
    if key is None and url is None:
        raise ApiError(400, "missing_value", "Send key, url, or both")
    key = key.strip() if key else None
    new_key, new_url = key or CFG["homey_token"], url or CFG["homey_url"]
    status, n = "not_checked", None
    if b.get("verify", True) is not False:
        if not new_key:
            raise ApiError(400, "missing_value", "No Homey key to check: send key too")
        status, n = _homey_status(new_key, new_url)
        if status == "homey_unauthorized":
            raise ApiError(400, "homey_key_rejected", "Homey refused this key; nothing was saved")
        if status != "connected":
            raise ApiError(502, status, "Could not check the key on %s (%s); nothing was saved. "
                           "Send \"verify\": false to save it anyway" % (new_url, status))
    updates = {}
    if key:
        updates["homey_token"] = key
    if url:
        updates["homey_url"] = url
    save_config(updates)
    LOG.info("homey connection changed: url %s, key %s (%s)", CFG["homey_url"], _masked(CFG["homey_token"]), status)
    out = {"saved": sorted(updates), "url": CFG["homey_url"], "key": _masked(CFG["homey_token"]), "status": status}
    if n is not None:
        out["devices"] = n
    if ENV_KEYS & set(updates):
        out["warning"] = ("%s also set by environment variables, which win at the next restart"
                          % ", ".join(sorted(ENV_KEYS & set(updates))))
    return out


@route("DELETE", "/api/config/homey")
def r_config_clear(q, b):
    """Forget the Homey key: only the virtual devices keep working."""
    _config_guard()
    save_config({"homey_token": None})
    LOG.info("homey key removed")
    return {"saved": ["homey_token"], "configured": False}


# --------------------------------------------------------------------------
# Text commands: speech-to-text output -> action (textcmd.py, on-board embeddings)
# --------------------------------------------------------------------------

TEXT = {"state": "disabled", "error": None, "interp": None}


def text_load():
    """Load the embedding model in the background: other endpoints work meanwhile."""
    if not CFG["text_enabled"]:
        return
    TEXT["state"] = "loading"

    def run():
        try:
            t = time.time()
            textcmd = textcmd_mod()
            enc = textcmd.Encoder(CFG["text_model"], threads=CFG["text_threads"])
            TEXT["interp"] = textcmd.Interpreter(enc, CFG["text_cache"], min_score=float(CFG["text_min_score"]))
            TEXT["state"] = "ready"
            LOG.info("text commands ready in %.1fs (model %s)", time.time() - t, enc.cfg.get("source"))
            try:
                text_targets(warm=True)
            except ApiError as e:
                LOG.warning("text targets not warmed: %s", e.message)
        except Exception as e:  # missing model, numpy, ...
            TEXT["state"], TEXT["error"] = "error", str(e)
            LOG.exception("text commands unavailable")
    threading.Thread(target=run, name="text-load", daemon=True).start()


def _aliases(*keys):
    al = CFG.get("text_aliases") or {}
    out = []
    for k in keys:
        if k and k in al:
            v = al[k]
            out += [v] if isinstance(v, str) else list(v)
    return out


def text_targets(warm=False):
    """Everything a command can act on: devices, rooms, all devices, flows."""
    devs = [d for d in all_devices() if d["available"]]
    zones = {z["id"]: z for z in r_zones({}, None)}
    targets = []
    tc = textcmd_mod()
    per_class = {}
    for d in devs:
        per_class[d["class"]] = per_class.get(d["class"], 0) + 1
    for d in devs:
        d["caps"] = d["capabilities"]
        d["light"] = is_light(d)
        names = [d["name"]] + _aliases(d["id"], d["name"])
        z = zones.get(d["zone"]["id"])
        texts = list(names) + (["%s %s" % (d["name"], z["name"])] if z and z.get("parent") else [])
        # the device's Homey class, said in English or French: "the radiator" -> Heater.
        # A class only one device has works like a name; otherwise it only helps the embedding.
        cw = tc.class_words(d["class"])
        texts += cw
        cnames = cw if per_class[d["class"]] == 1 else []
        targets.append({"kind": "device", "id": d["id"], "name": d["name"], "names": names,
                        "class_names": cnames, "zone_id": d["zone"]["id"], "texts": texts, "caps": d["caps"], "dev": d})

    def inside(zid, root):
        while zid:
            if zid == root:
                return True
            zid = (zones.get(zid) or {}).get("parent")
        return False
    for z in zones.values():
        if not z.get("parent"):          # a root zone ("Home") is the whole house: "all" covers it
            continue
        members = [d for d in devs if inside(d["zone"]["id"], z["id"])]
        if members:
            names = [z["name"]] + _aliases(z["id"], z["name"])
            targets.append({"kind": "zone", "id": z["id"], "name": z["name"], "names": names,
                            "texts": names + ["lumière %s" % z["name"]], "members": members})
    targets.append({"kind": "all", "id": "all", "name": "all", "names": [], "texts": [], "members": devs})
    if CFG["homey_token"]:
        try:
            for f in r_flows({}, None):
                if f["enabled"]:
                    names = [f["name"]] + _aliases(f["id"], f["name"])
                    targets.append({"kind": "flow", "id": f["id"], "name": f["name"], "names": names,
                                    "texts": names + ["scénario %s" % f["name"]], "flow": f})
        except ApiError as e:
            LOG.warning("flows unavailable for text commands: %s", e.message)
    if warm and TEXT["interp"]:
        TEXT["interp"].vectors([t for x in targets for t in x["texts"]])
        TEXT["interp"].save()
    return targets


# Spoken confirmations and answers, in the language of the command.
SAY = {
    "fr": {"on": "allumé", "off": "éteint", "toggle": "basculé", "open": "ouverture", "close": "fermeture",
           "stop": "arrêt", "lock": "verrouillé", "unlock": "déverrouillé", "mute": "son coupé", "unmute": "son rétabli",
           "play": "lecture", "pause": "pause", "next": "suivant", "previous": "précédent", "flow": "scénario lancé",
           "dim": "luminosité %s %%", "position": "position %s %%", "volume": "volume %s %%", "volume_up": "volume %s %%",
           "volume_down": "volume %s %%", "temperature": "consigne %s °C", "color": "couleur %s", "white": "%s",
           "true": "oui", "false": "non", "none": "inconnu", "nothing": "rien à lire"},
    "en": {"on": "on", "off": "off", "toggle": "toggled", "open": "opening", "close": "closing", "stop": "stopped",
           "lock": "locked", "unlock": "unlocked", "mute": "muted", "unmute": "unmuted", "play": "playing",
           "pause": "paused", "next": "next", "previous": "previous", "flow": "flow started",
           "dim": "brightness %s %%", "position": "position %s %%", "volume": "volume %s %%", "volume_up": "volume %s %%",
           "volume_down": "volume %s %%", "temperature": "set to %s °C", "color": "colour %s", "white": "%s",
           "true": "yes", "false": "no", "none": "unknown", "nothing": "nothing to read"},
}
CAP_WORDS = {
    "fr": {"onoff": ("allumé", "éteint"), "locked": ("verrouillé", "déverrouillé"),
           "windowcoverings_closed": ("fermé", "ouvert"), "garagedoor_closed": ("fermé", "ouvert"),
           "speaker_playing": ("en lecture", "à l'arrêt"), "volume_mute": ("muet", "avec le son")},
    "en": {"onoff": ("on", "off"), "locked": ("locked", "unlocked"), "windowcoverings_closed": ("closed", "open"),
           "garagedoor_closed": ("closed", "open"), "speaker_playing": ("playing", "stopped"),
           "volume_mute": ("muted", "not muted")},
}
CAP_TITLES = {"fr": {"measure_temperature": "température", "target_temperature": "consigne", "measure_humidity": "humidité",
                     "measure_power": "puissance", "meter_power": "énergie", "measure_battery": "batterie",
                     "dim": "luminosité", "volume_set": "volume", "windowcoverings_set": "position",
                     "fan_speed": "ventilation"},
              "en": {"measure_temperature": "temperature", "target_temperature": "target", "measure_humidity": "humidity",
                     "measure_power": "power", "meter_power": "energy", "measure_battery": "battery",
                     "dim": "brightness", "volume_set": "volume", "windowcoverings_set": "position",
                     "fan_speed": "fan speed"}}


def _fmt(cap_id, cap, lang):
    v = cap.get("value")
    if v is None:
        return SAY[lang]["none"]
    if cap_id in CAP_WORDS[lang] and isinstance(v, bool):
        return CAP_WORDS[lang][cap_id][0 if v else 1]
    if isinstance(v, bool):
        return SAY[lang]["true" if v else "false"]
    title = CAP_TITLES[lang].get(cap_id) or cap.get("title") or cap_id
    if isinstance(v, (int, float)):
        if cap_id in textcmd_mod().PCT_CAPS:
            return "%s %d %%" % (title, round(v * 100))
        num = ("%g" % round(v, 1)).replace(".", "," if lang == "fr" else ".")
        units = cap.get("units") or ""
        return "%s %s%s" % (title, num, (" " + units) if units else "")
    return "%s %s" % (title, v)


def textcmd_mod():
    import textcmd
    return textcmd


def _apply_intent(dev, intent):
    """Carry out one intent on one device through the capability table."""
    tc = textcmd_mod()
    action = intent["action"]
    caps = dev["capabilities"]
    pick = tc.capability_for(action, caps)
    if pick is None:
        can = tc.abilities(caps)
        raise ApiError(422, "unsupported", "%s cannot do '%s'" % (dev["name"], action),
                       {"device": dev["name"], "can": can})
    cap_id, spec = pick
    cap = caps[cap_id]
    if spec == "toggle":
        return power(dev, "toggle")
    if spec == "level":
        level = intent.get("level")
        if level is None:
            cur = cap.get("value")
            cur = 50.0 if cur is None else float(cur) * 100
            step = CFG["text_dim_step"] if intent.get("relative") == "up" else -CFG["text_dim_step"]
            level = max(0 if action.startswith("volume") else 1, min(100, round(cur + step)))
        res = set_capability(dev, cap_id, round(float(level) / 100, 2))
        res["percent"] = level
        return res
    if spec == "temp":
        lo, hi = cap.get("min"), cap.get("max")
        if intent.get("value") is not None:
            v = float(intent["value"])
        else:
            cur = cap.get("value")
            if cur is None:
                raise ApiError(422, "unknown_current_value", "%s has no current temperature to change" % dev["name"])
            v = float(cur) + (CFG["text_temp_step"] if intent.get("relative") == "up" else -CFG["text_temp_step"])
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            raise ApiError(422, "out_of_range", "%s accepts %s to %s °C, not %g °C" % (dev["name"], lo, hi, v),
                           {"min": lo, "max": hi, "asked": v})
        res = set_capability(dev, cap_id, v)
        res["celsius"] = v
        return res
    if spec in ("color", "white"):
        mode = caps.get("light_mode")
        if spec == "color":
            res = set_capability(dev, "light_hue", intent["value"])
            if caps.get("light_saturation", {}).get("setable"):
                set_capability(dev, "light_saturation", 1.0)
            if mode and mode.get("setable"):
                set_capability(dev, "light_mode", "color")
        else:
            res = set_capability(dev, "light_temperature", intent["value"])
            if mode and mode.get("setable"):
                set_capability(dev, "light_mode", "temperature")
        if caps.get("onoff", {}).get("setable") and not caps["onoff"].get("value"):
            power(dev, "on")
        return res
    return set_capability(dev, cap_id, spec)


def _read(dev, intent, lang):
    tc = textcmd_mod()
    caps = dev["capabilities"]
    ids = tc.readable(intent.get("what"), caps)
    if intent.get("what") == "state":
        known = [c for c in ids if caps[c].get("value") is not None]
        ids = (known or ids)[:2]
    values = {c: caps[c].get("value") for c in ids}
    text = ", ".join(_fmt(c, caps[c], lang) for c in ids) or SAY[lang]["nothing"]
    return {"device": {"id": dev["id"], "name": dev["name"]}, "values": values, "say": "%s : %s" % (dev["name"], text)
            if lang == "fr" else "%s: %s" % (dev["name"], text)}


ENUM_SAY = {"fr": {"armed": "alarme activée", "disarmed": "alarme désactivée", "partially_armed": "alarme partielle",
                   "cleaning": "nettoyage lancé", "docked": "retour à la base", "up": "ouverture", "down": "fermeture",
                   "idle": "arrêt"},
            "en": {"armed": "armed", "disarmed": "disarmed", "partially_armed": "partially armed",
                   "cleaning": "cleaning", "docked": "going back to its dock", "up": "opening", "down": "closing",
                   "idle": "stopped"}}


def _confirm(name, intent, res, lang):
    action = intent["action"]
    word = SAY[lang].get(action, action)
    v = (res or {}).get("value")
    if isinstance(v, str) and v in ENUM_SAY[lang]:
        word = ENUM_SAY[lang][v]
    if "%s" in word:
        arg = (res or {}).get("percent", intent.get("level"))
        if action == "temperature":
            arg = (res or {}).get("celsius", intent.get("value"))
            arg = ("%g" % arg).replace(".", "," if lang == "fr" else ".")
        if action in ("color", "white"):
            arg = intent.get("color")
        word = word % arg
    return ("%s : %s" if lang == "fr" else "%s: %s") % (name, word)


@route("POST", "/api/text")
def r_text(q, b):
    t0 = time.time()
    if isinstance(b, str):
        text, dry = b, False
    elif isinstance(b, dict):
        text, dry = b.get("text"), bool(b.get("dry_run"))
    else:
        text, dry = q.get("text"), False
    dry = dry or q.get("dry_run", "").lower() in ("1", "true", "yes")
    if not isinstance(text, str) or not text.strip():
        raise ApiError(400, "missing_text", "Send {\"text\": \"...\"} or a text/plain body")
    if TEXT["state"] != "ready":
        raise ApiError(503, "text_" + TEXT["state"], {"loading": "The language model is still loading, retry in a few seconds",
                                                     "disabled": "Text commands are disabled (text_enabled)",
                                                     "error": "Text commands are unavailable: %s" % TEXT["error"]}[TEXT["state"]])
    tc = textcmd_mod()
    targets = text_targets()
    r = TEXT["interp"].interpret(text, targets, default=CFG["text_default_target"] or None)
    ms = round((time.time() - t0) * 1000)
    if not r["ok"]:
        LOG.info("text %r -> not understood (%s) %dms", text, r["reason"], ms)
        details = {k: v for k, v in r.items() if k not in ("ok", "target")}
        msg = {"empty_text": "The text is empty, or holds only words the speech-to-text could not recognise ([unk])",
               "action_not_understood": "No action recognised in the text",
               "level_not_understood": "A change without a level or a direction",
               "no_targets": "Nothing to act on",
               "no_target_named": "The text names no device, room or flow, and no single device can do this "
                                  "(text_default_target can name one)",
               "target_not_understood": "No device, room or flow matches the text closely enough",
               "target_not_recognised": "The speech-to-text did not recognise a word ([unk]) and no target was named: "
                                        "no default is used"}[r["reason"]]
        details["timing_ms"] = ms
        raise ApiError(422, "not_understood", msg, details)
    tg, intent, lang = r["target"], r["intent"], r["lang"]
    action = intent["action"]
    if not tc.supports(tg, intent):
        if tg["kind"] == "device":
            can = tc.abilities(tg["caps"])
            raise ApiError(422, "unsupported", "%s cannot do '%s'" % (tg["name"], action),
                           {"device": tg["name"], "can": can, "timing_ms": ms})
        raise ApiError(422, "unsupported", "Nothing in '%s' can do '%s'" % (tg["name"], action),
                       {"target": tg["name"], "timing_ms": ms})
    understood = {"action": action, "target": {"kind": tg["kind"], "id": tg["id"], "name": tg["name"]}}
    for k in ("level", "relative", "value", "what", "color"):
        if intent.get(k) is not None:
            understood[k] = intent[k]
    out = {"text": text, "understood": understood, "how": r["how"], "executed": not dry and action != "query"}
    if r.get("candidates"):
        out["candidates"] = r["candidates"]
    devices = [tg["dev"]] if tg["kind"] == "device" else tc.members_for(tg, intent) if tg["kind"] != "flow" else []
    says = []
    if action == "query":
        out["answers"] = [_read(d, intent, lang) for d in devices]
        says = [a["say"] for a in out["answers"]]
    elif not dry:
        if tg["kind"] == "flow":
            out["result"] = r_flow_trigger({}, None, tg["id"])
            says = [_confirm(tg["name"], intent, None, lang)]
        else:
            results = []
            for d in devices:
                try:
                    res = _apply_intent(d, intent)
                    says.append(_confirm(d["name"], intent, res, lang))
                    results.append(res)
                except ApiError as e:
                    if tg["kind"] == "device":
                        raise
                    results.append({"device": {"id": d["id"], "name": d["name"]},
                                    "error": {"code": e.code, "message": e.message}})
            if tg["kind"] == "device":
                out["result"] = results[0]
            else:
                out["results"] = results
    else:
        out["would_change"] = [d["name"] for d in devices] or [tg["name"]]
    out["say"] = ". ".join(says)
    out["timing_ms"] = round((time.time() - t0) * 1000)
    LOG.info("text %r -> %s %s %s%s | %s %dms", text, action, tg["kind"], tg["name"],
             " (dry run)" if dry else "", out["say"], out["timing_ms"])
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "HomeyControlAPI/" + VERSION
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        LOG.info("%s %s", self.address_string(), fmt % args)

    def send_json(self, status, payload):
        data = json.dumps(payload, indent=2).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def authorized(self):
        token = CFG.get("api_token")
        if not token:
            return True
        given = self.headers.get("X-API-Key") or ""
        auth = self.headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            given = auth[7:].strip()
        return hmac.compare_digest(given.encode(), token.encode())

    def dispatch(self, method):
        url = urllib.parse.urlsplit(self.path)
        query = {k: v[-1] for k, v in urllib.parse.parse_qs(url.query).items()}
        path = url.path.rstrip("/") or "/"
        try:
            if path in ("/", "/docs"):
                return self.serve_docs()
            if path != "/api/health" and not self.authorized():
                raise ApiError(401, "unauthorized", "Missing or invalid API token")
            body = None
            try:
                length = max(0, int(self.headers.get("Content-Length") or 0))
            except ValueError:
                raise ApiError(400, "invalid_length", "Bad Content-Length header") from None
            if length:
                raw = self.rfile.read(length)
                ctype = (self.headers.get("Content-Type") or "").lower()
                if ctype.startswith("text/plain"):
                    try:
                        body = raw.decode("utf-8")
                    except UnicodeDecodeError:
                        body = raw.decode("latin-1")
                else:
                    try:
                        body = json.loads(raw)
                    except ValueError:
                        raise ApiError(400, "invalid_json", "Body is not valid JSON") from None
            allowed = []
            for m, rx, fn in ROUTES:
                match = rx.match(path)
                if match:
                    if m != method:
                        allowed.append(m)
                        continue
                    args = [urllib.parse.unquote(a) for a in match.groups()]
                    return self.send_json(200, fn(query, body, *args))
            if allowed:
                raise ApiError(405, "method_not_allowed", "Use " + ", ".join(allowed))
            raise ApiError(404, "not_found", "Unknown endpoint " + path)
        except ApiError as e:
            err = {"code": e.code, "message": e.message}
            if e.details:
                err["details"] = e.details
            self.send_json(e.status, {"error": err})
        except Exception as e:  # pragma: no cover
            LOG.exception("unhandled error")
            self.send_json(500, {"error": {"code": "internal_error", "message": str(e)}})

    def serve_docs(self):
        doc = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs.html")
        if not os.path.exists(doc):
            return self.send_json(200, {"service": "Homey Control API", "version": VERSION})
        with open(doc, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.dispatch("GET")

    def do_POST(self):
        self.dispatch("POST")

    def do_PUT(self):
        self.dispatch("PUT")

    def do_DELETE(self):
        self.dispatch("DELETE")

    def do_PATCH(self):
        self.dispatch("PATCH")


def main():
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")
    virtual_load()
    text_load()
    srv = ThreadingHTTPServer((CFG["listen"], int(CFG["port"])), Handler)
    LOG.info("Homey Control API %s on %s:%s -> %s (auth %s)", VERSION, CFG["listen"],
             CFG["port"], CFG["homey_url"], "on" if CFG["api_token"] else "off")
    srv.serve_forever()


if __name__ == "__main__":
    main()
