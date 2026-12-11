# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Synaptics Incorporated.

"""Download intfloat/multilingual-e5-small and convert it to the numpy files textcmd.py loads.

Needs only Python 3 and numpy, as on the SL2619 Homey image. Inside the examples
repository virtual environment it also checks requirements like the other examples.

    python3 setup_demo.py [--out DIR] [--force]
"""
import argparse
import logging
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "tools"))

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_FILES = ("config.json", "tokenizer.json", "model.safetensors")
OUT_FILES = ("config.json", "vocab.json", "weights.npz", "word_emb.npy")
log = logging.getLogger("homey_control_api.setup")


def default_out():
    """Where homey_api.py looks by default: $MODELS, else models/ at the repository root."""
    return Path(os.environ.get("MODELS") or HERE.parent / "models") / "multilingual-e5-small-numpy"


def fetch(name, dest):
    """One file of the model from the Hugging Face hub, with huggingface_hub if installed."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        url = "https://huggingface.co/%s/resolve/main/%s" % (MODEL_ID, name)
        with urllib.request.urlopen(url, timeout=60) as r, open(os.path.join(dest, name), "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
    else:
        hf_hub_download(MODEL_ID, name, local_dir=dest)


def download_and_export(out, force=False):
    out = Path(out)
    if not force and all((out / f).is_file() for f in OUT_FILES):
        log.info("Model already converted in %s", out)
    else:
        export(out)
    warm_cache(out, force)


def warm_cache(model_dir, force=False):
    """Embed the sentences the service needs at start-up once, here, instead of at its first start."""
    cache = HERE / "text-cache.npz"
    if cache.is_file() and not force:
        log.info("Text-command cache already in %s", cache)
        return
    sys.path.insert(0, str(HERE))
    import textcmd
    log.info("Preparing text commands (about 3 minutes on the board)")
    if force and cache.is_file():
        cache.unlink()
    textcmd.Interpreter(textcmd.Encoder(str(model_dir)), str(cache))
    log.info("Saved %s: the service is ready about 35 s after it starts", cache)


def export(out):
    import export_model
    with tempfile.TemporaryDirectory(dir=out.parent if out.parent.exists() else None) as tmp:
        for name in MODEL_FILES:
            log.info("Downloading %s/%s", MODEL_ID, name)
            fetch(name, tmp)
        log.info("Converting to numpy files in %s", out)
        export_model.main(tmp, str(out))
    log.info("Model ready. homey_api.py finds it there by default (config key text_model).")


def main():
    parser = argparse.ArgumentParser(description="Download and convert the text-command model.")
    parser.add_argument("--out", default=None, help="output folder (default: %s)" % default_out())
    parser.add_argument("--force", action="store_true", help="download and convert again")
    try:
        from app_utils.demo_utils import run_demo_setup_cli
        from app_utils.log import add_logging_args, configure_logging
    except ImportError:            # standalone, e.g. system Python on the SL2619 Homey image
        args = parser.parse_args()
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        out = Path(args.out) if args.out else default_out()
        out.parent.mkdir(parents=True, exist_ok=True)
        download_and_export(out, args.force)
        return
    add_logging_args(parser)
    args = parser.parse_args()
    configure_logging(args.logging, args.log_file)
    out = Path(args.out) if args.out else default_out()
    out.parent.mkdir(parents=True, exist_ok=True)
    run_demo_setup_cli(lambda: download_and_export(out, args.force),
                       HERE / "requirements.txt", log, demo_name="homey_control_api")


if __name__ == "__main__":
    main()
