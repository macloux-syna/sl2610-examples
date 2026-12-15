# Homey Control API on SL2610

A network service for boards that already run Homey Self-Hosted Server, such as the SL2619
Homey image. It adds a REST API in front of Homey and a text-command endpoint: send the text a
speech-to-text engine produced, in English or French, and the board works out the action and
the device, then calls Homey.

```
curl -H "X-API-Key: $TOKEN" -d '{"text": "allume la lampe du salon à 40 %"}' http://<board-ip>:8090/api/text
→ { "understood": { "action": "dim", "target": { "name": "Lampe" }, "level": 40 }, "say": "Lampe : luminosité 40 %" }
```

It complements [homey_voice](../homey_voice/README.md), which listens to the microphone itself:
this service is called over HTTP by any client, such as a speech-to-text pipeline on the board,
a script or a dashboard.

## Install on the SL2619 Homey image

The image already provides what the service needs: Homey in the `homey-shs` container (started
by the `homey-shs` systemd service), Python 3.12 with numpy, git and curl. Nothing else is
installed. Run these steps on the board as root, with Homey onboarded and its devices added.

### 1. Get the example

Only this folder is needed, so a shallow, sparse clone keeps the download small:

```bash
cd /home/root
git clone --depth 1 --filter=blob:none --sparse https://github.com/synaptics-astra-demos/sl2610-examples.git
cd sl2610-examples
git sparse-checkout set homey_control_api
```

### 2. Download the language model

```bash
python3 homey_control_api/setup_demo.py
```

This fetches [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
(about 470 MB) from Hugging Face, converts it to plain numpy files in
`/home/root/sl2610-examples/models/multilingual-e5-small-numpy` (about 290 MB), then embeds the
sentences the service needs at start-up (`text-cache.npz`). It takes about 5 minutes on the board,
once.

### 3. Configure

```bash
cp homey_control_api/config.example.json homey_control_api/config.json
python3 -c "import secrets; print(secrets.token_urlsafe(24))"     # a client token
```

Put that token in `api_token` in `config.json`. Clients send it in an `X-API-Key` header. The other
settings can stay as they are: `homey_url` already points at Homey on the same board
(`http://127.0.0.1:4859`).

### 4. Start the service at boot

```bash
cp homey_control_api/homey_control_api.service.example /etc/systemd/system/homey_control_api.service
systemctl daemon-reload
systemctl enable --now homey_control_api
journalctl -u homey_control_api -f      # one log line per request and per text command
```

The REST endpoints answer at once. Text commands are ready about 35 s later, while the model
loads: `curl http://127.0.0.1:8090/api/health` then shows `"text_commands": "ready"`.

### 5. Give it a Homey API key

In the Homey web app (`http://<board-ip>:4859`), open **Settings → API Keys → New API Key**,
select the scopes `homey.device.readonly`, `homey.device.control`, `homey.zone.readonly`,
`homey.flow.readonly` and `homey.flow.start`, and copy the key. Then send it to the service,
which checks it on Homey, saves it in `config.json` and uses it at once, with no restart:

```bash
TOKEN=<api_token from config.json>
curl -X PUT -H "X-API-Key: $TOKEN" -d '{"key": "<homey-api-key>"}' http://127.0.0.1:8090/api/config/homey
```

A wrong key is refused and nothing is saved. Send a new key the same way to replace it later.

### 6. Try it

```bash
API=http://127.0.0.1:8090
curl -H "X-API-Key: $TOKEN" $API/api/devices
curl -H "X-API-Key: $TOKEN" -d '{"text": "turn on the kitchen light", "dry_run": true}' $API/api/text
curl -H "X-API-Key: $TOKEN" -d '{"text": "turn on the kitchen light"}' $API/api/text
```

`dry_run` shows what a command would do without doing it. The full reference, with every endpoint,
text command and error, is served by the board at `http://<board-ip>:8090/docs`.

To update later: `git pull` in `/home/root/sl2610-examples`, then `systemctl restart homey_control_api`.

## Architecture

```
STT engine, script, app ──HTTP :8090──▶ homey_control_api ──HTTP :4859──▶ Homey SHS ──▶ Zigbee, Matter,
          (X-API-Key)                    (systemd, python3)    (Bearer key)   (homey-shs     Thread, Wi-Fi
                                          homey_api.py                         container)     devices
                                          textcmd.py + model
```

Everything runs on the board. `homey_api.py` is a Python standard-library HTTP server (one thread
per request) that translates each call into Homey Web API requests. `textcmd.py` runs the e5-small
sentence-embedding model on the CPU in plain numpy (a sentencepiece tokenizer in Python, the
transformer with `np.einsum`), so no ML runtime is needed. A text command takes about 0.1 to 0.4 s,
plus Homey's own time to switch the device.

## From raw text to a Homey call

1. **Clean.** Speech-to-text markers such as `[unk]` are dropped; the text is lower-cased and
   stripped of accents.
2. **Named target.** Device, room and flow names from Homey are looked for in the text, along with
   aliases and the device's Homey class ("the radiator" for a device of class `radiator`). A name
   that is found is removed before reading the action, so "Test Switch" cannot read as a verb.
3. **Action, by keyword rules,** most specific first: question, flow, temperature
   ("degrees" decides whatever verb was heard), lock, blinds, media, colour, brightness, toggle,
   then on/off. Embeddings cannot tell "turn on" from "turn off" (cosine 0.99), so polarity always
   comes from keywords. Values come from digits or number words ("vingt et un", "fifty percent").
   With no keyword, a small classifier on the sentence embedding, trained at start-up, decides,
   and only if it is confident (p ≥ 0.6).
4. **Target, if none was named.** The words left after removing verbs and numbers are embedded and
   compared with every device and room. The best match must score at least 0.89 (cosine) and lead
   the next one clearly. Otherwise the configured default target, all devices for a plural
   ("the lights"), or the only device able to do the action is used. If a word was unrecognised
   (`[unk]`), there is no fallback.
5. **Capability.** The action maps to the first Homey capability the device has: `onoff`, `dim`,
   `target_temperature`, `windowcoverings_state`, `volume_set` and so on. A room or "all" acts on
   its members that can do it (only lights for on/off).
6. **Homey call.** `PUT /api/manager/devices/device/{id}/capability/{capability}` (or a flow
   trigger). The reply carries what was understood, the result, and a short sentence to speak
   back, in the language of the command.

Anything unclear stops at the step where it fails with `422 not_understood` and a reason, so
nothing is switched on a guess.

## Files

| File | |
|---|---|
| `homey_api.py` | The service: HTTP server, Homey client, routes |
| `textcmd.py` | Text commands: tokenizer, numpy transformer, keyword rules, classifier, target matching |
| `docs.html` | Full API reference, served at `/docs` |
| `setup_demo.py` | Downloads and converts the model (system Python and numpy are enough) |
| `config.example.json` | Settings; every key is optional |
| `homey_control_api.service.example` | systemd unit for the paths above |
| `tools/export_model.py` | The conversion used by `setup_demo.py` |
| `tools/test_textcmd.py` | Offline test set for text commands: `python3 tools/test_textcmd.py <model-dir> <cache.npz>` |
| `tools/flow_svg.py` | Regenerates the decision diagram in `docs.html` |

Requests travel over plain HTTP on the local network: keep port 8090 off the internet.
