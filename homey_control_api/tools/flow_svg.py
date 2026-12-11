# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Synaptics Incorporated.

"""Generate the /api/text decision-flow SVG used in docs.html (between FLOW markers)."""
import html, re, sys

SX, SW = 104, 280          # spine
OX, OW = 430, 190          # outcome column
BUS = 650
CX = SX + SW // 2
out = []
E = html.escape


def box(x, y, w, h, title, sub="", kind="step"):
    st = {"step": 'fill="var(--bg)" stroke="currentColor" stroke-opacity=".45"',
          "ask": 'fill="var(--bg)" stroke="currentColor" stroke-opacity=".45" stroke-dasharray="4 3"',
          "emb": 'fill="var(--soft)" stroke="var(--blue)" stroke-width="1.6"',
          "stop": 'fill="var(--bg)" stroke="var(--red)" stroke-width="1.4"',
          "ok": 'fill="var(--bg)" stroke="var(--ok)" stroke-width="1.4"',
          "res": 'fill="var(--soft)" stroke="none"',
          "homey": 'fill="var(--soft)" stroke="var(--blue)" stroke-width="2"'}[kind]
    rx = 20 if kind == "ask" else 7
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" {st}/>')
    col = {"stop": "var(--red)", "ok": "var(--ok)", "emb": "var(--blue)"}.get(kind, "currentColor")
    if sub:
        out.append(f'<text x="{x + w / 2}" y="{y + h / 2 - 3}" text-anchor="middle" font-size="13" font-weight="600" fill="{col}">{E(title)}</text>')
        out.append(f'<text x="{x + w / 2}" y="{y + h / 2 + 13}" text-anchor="middle" font-size="11.5" fill="var(--mute)">{E(sub)}</text>')
    else:
        out.append(f'<text x="{x + w / 2}" y="{y + h / 2 + 4.5}" text-anchor="middle" font-size="13" font-weight="600" fill="{col}">{E(title)}</text>')


def arrow(x1, y1, x2, y2, label="", lx=None, ly=None, anchor="start"):
    out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="currentColor" stroke-opacity=".55" stroke-width="1.4" marker-end="url(#fa)"/>')
    if label:
        out.append(f'<text x="{lx}" y="{ly}" text-anchor="{anchor}" font-size="11.5" fill="var(--mute)">{E(label)}</text>')


def line(pts):
    out.append('<polyline points="%s" fill="none" stroke="currentColor" stroke-opacity=".55" stroke-width="1.4"/>' % " ".join("%s,%s" % p for p in pts))


def lane(y, name):
    out.append(f'<text x="16" y="{y}" font-size="13" font-weight="600" fill="var(--mute)">{E(name)}</text>')


H = 40
# --- input
box(SX, 16, SW, 44, "Raw text from the decoder", "POST /api/text · text/plain or JSON")
box(OX, 16, OW, 44, "503 text_loading", "model still loading (35 s)", "stop")
arrow(SX + SW + 2, 38, OX - 4, 38)
arrow(CX, 60, CX, 82)
box(SX, 84, SW, H, "Read targets from Homey", "devices, zones, flows · every request")
arrow(CX, 124, CX, 144)
box(SX, 146, SW, H, "Normalise", "lower case, accents removed")
# legend
lg = 92
out.append(f'<rect x="{OX}" y="{lg}" width="16" height="12" rx="3" fill="var(--soft)" stroke="var(--blue)" stroke-width="1.6"/>')
out.append(f'<text x="{OX + 24}" y="{lg + 10}" font-size="11.5" fill="var(--mute)">runs the embedding model, ~0.4 s</text>')
out.append(f'<rect x="{OX}" y="{lg + 22}" width="16" height="12" rx="3" fill="var(--bg)" stroke="var(--red)" stroke-width="1.4"/>')
out.append(f'<text x="{OX + 24}" y="{lg + 32}" font-size="11.5" fill="var(--mute)">stops with 422, nothing switched</text>')
out.append(f'<rect x="{OX}" y="{lg + 44}" width="16" height="12" rx="6" fill="var(--bg)" stroke="currentColor" stroke-opacity=".45" stroke-dasharray="4 3"/>')
out.append(f'<text x="{OX + 24}" y="{lg + 54}" font-size="11.5" fill="var(--mute)">question: yes goes right, no goes down</text>')


def ladder(y0, rows, lane_name):
    """rows: (title, sub, kind, outcome_title, outcome_sub, outcome_kind, to_bus)"""
    lane(y0 + 25, lane_name)
    y = y0
    tops = []
    for i, (t, s, k, ot, os_, ok, bus) in enumerate(rows):
        h = 52 if k == "emb" else H
        box(SX, y, SW, h, t, s, k)
        box(OX, y + (h - 40) / 2, OW, 40, ot, os_, ok)
        arrow(SX + SW + 2, y + h / 2, OX - 4, y + h / 2, "yes", SX + SW + 14, y + h / 2 - 6)
        if bus:
            line([(OX + OW, y + h / 2), (BUS, y + h / 2)])
            tops.append(y + h / 2)
        if i < len(rows) - 1:
            arrow(CX, y + h, CX, y + h + 14, "no", CX + 8, y + h + 11)
        y += h + 16
    return y, tops


# --- action
arrow(CX, 186, CX, 212)
y, tops = ladder(214, [
    ("A question?", "quelle est…, est-ce que…, is…, what…", "ask", "query", "read values, change nothing", "res", True),
    ("Flow word, or a flow's name?", "scénario, scene, routine…", "ask", "flow", "", "res", True),
    ("Lock, blind, media word?", "verrouille, volets, son, pause, next…", "ask", "lock · open · close · volume…", "", "res", True),
    ("Temperature or colour word?", "degrés, chauffage, rouge, blanc chaud…", "ask", "temperature · colour", "°C, hue", "res", True),
    ("Level, toggle, on or off word?", "40 %, plus fort, bascule, allume, off…", "ask", "dim · toggle · on · off", "", "res", True),
    ("Classify the whole text", "classifier on its embedding · confident?", "emb", "on · off · dim · toggle", "p ≥ 0.6, not “other”", "res", True),
], "Action")
e1_bottom = y - 16
arrow(CX, e1_bottom, CX, e1_bottom + 24, "no", CX + 8, e1_bottom + 17)
r1 = e1_bottom + 26
box(SX, r1, SW, H, "422 action_not_understood", "not a command it knows", "stop")
mid = r1 + H + 22
line([(BUS, tops[0]), (BUS, mid), (CX, mid)])
arrow(CX, mid, CX, mid + 18)

# --- target
y, tops2 = ladder(mid + 20, [
    ("A full name or alias in the text?", "a device in the named room wins", "ask", "that device, room or flow", "", "res", True),
    ("tout, all, everything?", "", "ask", "everything able to", "on/off: lights only", "res", True),
    ("A specific word of one name?", "chambre → Chambre de maître", "ask", "that device or room", "“light” never counts", "res", True),
    ("Nothing specific named?", "only light, volets, music…", "ask", "default target", "or the only device able to", "res", True),
    ("Embed the target words", "cosine ≥ 0.89 and 0.015 ahead?", "emb", "closest name", "", "res", True),
], "Target")
e2_bottom = y - 16
arrow(CX, e2_bottom, CX, e2_bottom + 24, "no", CX + 8, e2_bottom + 17)
r2 = e2_bottom + 26
box(SX, r2, SW, H, "422 target_not_understood", "too far, or two names too close", "stop")
mid2 = r2 + H + 22
line([(BUS, tops2[0]), (BUS, mid2), (CX, mid2)])
arrow(CX, mid2, CX, mid2 + 18)

# --- execute
x1 = mid2 + 20
lane(x1 + 25, "Run")
box(SX, x1, SW, H, "dry_run?", "", "ask")
box(OX, x1, OW, H, "200, nothing switched", "what it understood", "ok")
arrow(SX + SW + 2, x1 + 20, OX - 4, x1 + 20, "yes", SX + SW + 14, x1 + 14)
arrow(CX, x1 + H, CX, x1 + H + 14, "no", CX + 8, x1 + H + 11)
hy = x1 + H + 16
hw = OX + OW - SX
out.append(f'<rect x="{SX}" y="{hy}" width="{hw}" height="104" rx="7" fill="var(--soft)" stroke="var(--blue)" stroke-width="2"/>')
out.append(f'<text x="{SX + 16}" y="{hy + 22}" font-size="13" font-weight="600" fill="var(--blue)">Homey Web API, localhost:4859, Bearer key</text>')
rows = [("device", "PUT …/devices/device/{id}/capability/{capability}   {value}"),
        ("capability", "the first one the device has for the intent"),
        ("flow", "POST …/flow/flow/{id}/trigger"),
        ("room · all", "every member able to; on/off only switches lights")]
for i, (a, b) in enumerate(rows):
    yy = hy + 42 + i * 18
    out.append(f'<text x="{SX + 16}" y="{yy}" font-size="12" font-weight="600" fill="currentColor">{E(a)}</text>')
    cls = '' if a in ("room · all", "capability") else ' class="mono"'
    out.append(f'<text x="{SX + 130}" y="{yy}" font-size="12"{cls} fill="currentColor">{E(b)}</text>')
arrow(CX, hy + 104, CX, hy + 124)
box(SX, hy + 126, SW, H, "200 with the result", "understood, result, say, timing_ms", "ok")
Htot = hy + 126 + H + 12

svg = (f'<svg viewBox="0 0 680 {Htot}" role="img" aria-label="Decision flow of POST /api/text: read targets, normalise, '
       'decide the action with keywords then the embedding classifier, decide the target by name, word, then embedding, '
       'then call the Homey Web API or stop with 422.">'
       '<defs><marker id="fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
       '<path d="M0 0L10 5L0 10z" fill="currentColor" fill-opacity=".7"/></marker></defs>'
       + "".join(out) + '</svg>')
fig = ('<figure class="flow">' + svg + '<figcaption class="cap">Every request takes one path from top to bottom. '
       'Keywords and names come first and cost about 50 ms; the blue steps run the embedding model and add about 0.4 s each, '
       'and only run when the words alone are not enough. A dim command with neither a level nor a direction stops with '
       '<code>422 level_not_understood</code>; an intent the target cannot carry out stops with <code>422 unsupported</code>.</figcaption></figure>')

if len(sys.argv) > 1:
    p = sys.argv[1]
    s = open(p, encoding="utf-8").read()
    s, n = re.subn(r"<!-- FLOW -->.*?<!-- /FLOW -->", lambda m: "<!-- FLOW -->" + fig + "<!-- /FLOW -->", s, flags=re.S)
    assert n == 1, "markers not found"
    open(p, "w", encoding="utf-8").write(s)
else:
    print(fig)
