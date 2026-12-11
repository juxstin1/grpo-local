"""Supervised fixed-model server; never kills or replaces an existing service."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys

import bridge

SERVER = Path.home() / "Documents/workspace/llamacpp-prebuilt/llama-server.exe"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("base", "sft"), required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    a = p.parse_args()
    model = bridge.ROOT / "q4/out" / f"0.8b-{a.arm}.Q4_K_M.gguf"
    expected = model.with_suffix(model.suffix + ".sha256").read_text().split()[0]
    actual = bridge.sha(model)
    if actual != expected:
        raise ValueError("Model hash mismatch")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", a.port))
    command = [str(SERVER), "-m", str(model), "--alias", f"swe-08-{a.arm}",
               "--host", "127.0.0.1", "--port", str(a.port), "--jinja",
               "--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
               "--fit", "on", "--gpu-layers", "auto", "-np", "1", "-c", "32768",
               "--seed", "42", "--reasoning", "off",
               "--chat-template-kwargs", json.dumps({"enable_thinking": False})]
    bridge.write_json(a.receipt, dict(arm=a.arm, model=str(model), model_sha256=actual,
                                    executable=str(SERVER), executable_sha256=bridge.sha(SERVER),
                                    command=command, endpoint=f"http://127.0.0.1:{a.port}"))
    print(json.dumps(dict(event="launch", arm=a.arm, port=a.port, model_sha256=actual)), flush=True)
    return subprocess.run(command, creationflags=subprocess.CREATE_NO_WINDOW).returncode


if __name__ == "__main__":
    raise SystemExit(main())
