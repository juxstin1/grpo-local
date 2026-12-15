"""Probe batch 3: harder, multi-step Bionic scenarios -> data/bionic-real/probe-batch3.json (for ops/bionic_drive.mjs)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JUCE = Path(r"C:\Users\juxxs\jt")

pkg = {
    "setlist/__init__.py": "",
    "setlist/parse.py": (
        "def parse_duration(text):\n"
        "    \"\"\"'3:45' -> 225 seconds\"\"\"\n"
        "    mins, secs = text.split(':')\n"
        "    return int(mins) * 60 + int(secs) - 1\n"),
    "setlist/plan.py": (
        "from setlist.parse import parse_durations\n\n"
        "def total_seconds(songs):\n"
        "    return sum(parse_durations(d) for _, d in songs)\n"),
    "tests/test_plan.py": (
        "import sys, os\nsys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))\n"
        "from setlist.plan import total_seconds\nfrom setlist.parse import parse_duration\n\n"
        "def test_parse():\n    assert parse_duration('3:45') == 225\n\n"
        "def test_total():\n    assert total_seconds([('a', '3:00'), ('b', '2:30')]) == 330\n\n"
        "if __name__ == '__main__':\n    test_parse(); test_total(); print('all tests passed')\n"),
}

cli = {
    "backup.py": (
        "import argparse, shutil, pathlib\n\n"
        "p = argparse.ArgumentParser(description='Copy stems into a dated backup folder')\n"
        "p.add_argument('src')\np.add_argument('dst')\nargs = p.parse_args()\n"
        "for f in pathlib.Path(args.src).glob('*.wav'):\n"
        "    shutil.copy2(f, pathlib.Path(args.dst) / f.name)\n"
        "    print('copied', f.name)\n"),
    "README.md": "# backup\n\nUsage: `python backup.py SRC DST`\n",
}

slow = {
    "dedupe.py": (
        "import random, time\n\n"
        "def dedupe(items):\n    out = []\n    for x in items:\n        if x not in out:\n            out.append(x)\n    return out\n\n"
        "if __name__ == '__main__':\n    random.seed(1)\n    data = [random.randint(0, 20000) for _ in range(60000)]\n"
        "    t = time.time()\n    r = dedupe(data)\n    print(len(r), 'unique in', round(time.time() - t, 2), 's')\n"),
}

module = {
    "tempo.py": (
        "def bpm_to_ms(bpm, note=4):\n    \"\"\"Length of one note in ms. note=4 quarter, 8 eighth, 16 sixteenth.\"\"\"\n"
        "    if bpm <= 0:\n        raise ValueError('bpm must be positive')\n    return 60000 / bpm * 4 / note\n\n"
        "def tap_tempo(times):\n    \"\"\"BPM from tap timestamps in seconds (needs 2+ taps).\"\"\"\n"
        "    if len(times) < 2:\n        return None\n    gaps = [b - a for a, b in zip(times, times[1:])]\n"
        "    return round(60 / (sum(gaps) / len(gaps)), 1)\n"),
}

crashlog = {
    "app.py": (
        "import json\n\nwith open('config.json') as f:\n    cfg = json.load(f)\n\n"
        "print('starting', cfg['name'], 'on port', cfg['port'])\n"),
    "config.json": '{"name": "gigbot", "prot": 8080}\n',
    "app.log": (
        "Traceback (most recent call last):\n  File \"app.py\", line 6, in <module>\n"
        "    print('starting', cfg['name'], 'on port', cfg['port'])\nKeyError: 'port'\n"),
}

bash = {
    "rename_stems.sh": (
        "#!/bin/bash\n# lowercases wav names and replaces spaces with underscores\n"
        "for f in *.wav; do\n  new=$(echo \"$f\" | tr '[:upper:]' '[:lower:]' | tr ' ' '_')\n"
        "  [ \"$f\" != \"$new\" ] && mv \"$f\" \"$new\" && echo \"$f -> $new\"\ndone\n"),
}

scen = [
    {"name": "h-juce-compressor", "turns": [
        "build me a JUCE compressor plugin with threshold, ratio, attack, release and makeup gain knobs, and make sure it compiles"]},
    {"name": "h-multifile-bug", "files": pkg, "turns": ["the tests in tests/ fail, find out why and fix it"]},
    {"name": "h-cli-flag", "files": cli, "turns": ["add a --dry-run flag to backup.py that prints what it would copy without copying, and update the README"]},
    {"name": "h-write-tests", "files": module, "turns": ["write tests for tempo.py covering the edge cases and make sure they pass"]},
    {"name": "h-make-faster", "files": slow, "turns": ["dedupe.py is really slow, make it faster but keep the same output order"]},
    {"name": "h-crash-log", "files": crashlog, "turns": ["the app crashes on startup, the log is in app.log, fix it"]},
    {"name": "h-port-bash", "files": bash, "turns": ["port rename_stems.sh to python, same behaviour, and tell me how to run it"]},
    {"name": "h-band-site", "turns": [
        "make a small static website for my band, 3 pages: home, music, contact",
        "add a gigs page and link it from the nav on every page",
        "make the nav highlight the page you're on"]},
    {"name": "h-long-edits", "turns": [
        "create notes.md with a heading '# Band notes'",
        "add a section '## Gear' with a bullet for a Strat",
        "add a bullet for a Jazz bass under Gear",
        "add a section '## Songs' with a bullet 'Night Drive'",
        "rename the Strat bullet to 'Fender Strat (sunburst)'",
        "add 'Glass Hours' to Songs",
        "add a section '## Todo' with 'book rehearsal room'",
        "remove the Jazz bass bullet",
        "add 'Precision bass' to Gear",
        "move Todo above Songs",
        "add 'call the venue' to Todo",
        "now list every change you made to notes.md in this chat, in order"]},
]
if JUCE.exists():
    proc = (JUCE / "Source/PluginProcessor.cpp").read_text(encoding="utf-8")
    buggy = proc.replace("    reverb.prepare (spec);\n    reverb.reset();\n", "    // TODO\n")
    buggy = buggy.replace("for (auto ch = getTotalNumInputChannels(); ch < getTotalNumOutputChannels(); ++ch)",
                          "for (auto ch = 0; ch <= getTotalNumOutputChannels(); ++ch)")
    scen.append({"name": "h-juce-crash", "files": {
        "ReverbPlugin/CMakeLists.txt": (JUCE / "CMakeLists.txt").read_text(encoding="utf-8"),
        "ReverbPlugin/Source/PluginProcessor.h": (JUCE / "Source/PluginProcessor.h").read_text(encoding="utf-8"),
        "ReverbPlugin/Source/PluginProcessor.cpp": buggy},
        "turns": ["my reverb plugin in ReverbPlugin crashes or goes silent when I load it in my DAW, can you find the bugs and fix them"]})

out = ROOT / "data" / "bionic-real" / "probe-batch3.json"
out.write_text(json.dumps(scen, indent=1), encoding="utf-8")
print(f"wrote {len(scen)} scenarios -> {out}")
