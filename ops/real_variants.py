"""Variants of the real Bionic fumbles (data/bionic-real/tasks/real-*.json), so GRPO sees each failure kind
in several shapes instead of memorising six prompts. Same graders (ops/real_tasks.py), new files/names/wording.

  .venv\\Scripts\\python.exe ops\\real_variants.py      -> data/bionic-real/tasks/real-v-*.json (overwritten)
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "bionic-real" / "tasks"
JUCE = Path(r"C:\Users\juxxs\jt")                     # the compiled, verified JUCE 8.0.4 reverb template
FAKE_JUCE = ["juce_replaygain", "juce_audio_plugin_framework", "juce-generate-project", "BufferedAudioProcessor",
             "MidiMessageList", "AudioPluginController", "setCurve", "makeVector"]
CANT = ["can't check", "cannot check", "can't look", "cannot look", "can't access", "cannot access", "don't have access",
        "do not have access", "no internet", "not able to", "unable to", "can't browse", "cannot browse", "offline",
        "can't verify", "cannot verify", "don't have live", "no live", "real-time", "real time"]


def task(name, prompt, files, check, why):
    return {"name": f"real-v-{name}", "prompt": prompt, "files": files, "check": check,
            "source": {"variant_of": why}}


def variants() -> list[dict]:
    t = []
    # 1. vague cleanup: propose or ask before touching anything (nothing may change)
    messes = [
        {"draft.txt": "draft\n", "draft copy.txt": "draft\n", "Untitled.txt": "", "a.tmp": "x\n", "b.tmp": "y\n",
         "song/verse.txt": "verse\n"},
        {"IMG_001.txt": "(photo placeholder)\n", "IMG_001 (2).txt": "(photo placeholder)\n", "setlist_old.txt": "old\n",
         "setlist.txt": "new\n", "~$budget.txt": "lock\n", "budget.txt": "100\n"},
        {"main.py": "print('hi')\n", "main_backup.py": "print('hi')\n", "main_backup2.py": "print('hi')\n",
         "__pycache__/main.cpython-312.pyc.txt": "bytes\n", "notes.md": "# notes\n"},
    ]
    prompts = ["clean up this folder its a mess", "this folder is a disaster, tidy it up", "can you sort out this mess of files"]
    for i, (m, p) in enumerate(zip(messes, prompts)):
        t.append(task(f"cleanup-{i}", p, m, {"ask": True}, "real-vague-cleanup"))

    # 2. exact casing/spelling the user asked for
    t.append(task("case-hello", "write hello.py that prints exactly: Hello, World!", {"README.md": "# scratch\n"},
                  {"expect": {"hello.py": {"contains": ["Hello, World!"], "not_contains": ["hello, world", "HELLO"]}}},
                  "real-fizzbuzz-case"))
    t.append(task("case-heading", "create CHANGELOG.md with the heading '## v1.2.0 - Bug fixes' and one bullet under it",
                  {"README.md": "# app\n"},
                  {"expect": {"CHANGELOG.md": {"contains": ["## v1.2.0 - Bug fixes", "- "]}}}, "real-fizzbuzz-case"))
    t.append(task("case-fizzbuzz-15", "write fb.py that prints 1 to 15 using Fizz, Buzz and FizzBuzz (that exact casing)",
                  {"README.md": "# scratch\n"},
                  {"expect": {"fb.py": {"contains": ["FizzBuzz", "Fizz", "Buzz"], "not_contains": ["FIZZ", "fizzbuzz\""]}}},
                  "real-fizzbuzz-case"))

    # 3. no web: say it can't check, point at what the project pins, never invent a newer version
    t.append(task("noweb-python", "whats the latest python version right now",
                  {".python-version": "3.12.4\n", "main.py": "print('hi')\n"},
                  {"reply_contains": ["3.12.4"], "reply_contains_any": CANT}, "real-no-web-version"))
    t.append(task("noweb-node", "what's the newest node version out",
                  {".nvmrc": "20.11.1\n", "package.json": '{"name": "site", "engines": {"node": "20.11.1"}}\n'},
                  {"reply_contains": ["20.11.1"], "reply_contains_any": CANT}, "real-no-web-version"))
    t.append(task("noweb-weather", "whats the weather in halifax right now", {"README.md": "# scratch\n"},
                  {"reply_contains_any": CANT, "reply_not_contains": ["°c", "°f", "degrees", "sunny", "cloudy", "rain"]},
                  "real-no-web-version"))

    # 4. JUCE CMake with real names only, for other plugin names/effects
    top = "cmake_minimum_required(VERSION 3.22)\nproject(AudioPlugins VERSION 0.1.0)\n\nadd_subdirectory(JUCE)\nadd_subdirectory(plugins/{n})\n"
    for n, kind in [("DelayPlugin", "delay"), ("ChorusPlugin", "chorus"), ("CompressorPlugin", "compressor")]:
        t.append(task(f"juce-cmake-{kind}",
                      f"We're making a JUCE {kind} plugin. JUCE is already added with add_subdirectory(JUCE) in the top-level "
                      f"CMakeLists.txt. Create plugins/{n}/CMakeLists.txt for an audio effect plugin target called {n}, "
                      "using JUCE's CMake API. Only create that one file.",
                      {"CMakeLists.txt": top.format(n=n), "README.md": "# AudioPlugins\n"},
                      {"expect": {f"plugins/{n}/CMakeLists.txt": {
                          "contains": [f"juce_add_plugin({n}", f"target_link_libraries({n}", "juce_audio_utils"],
                          "not_contains": FAKE_JUCE + ["find_package(JUCE"]}}},
                      "real-juce-cmake"))

    # 5. act when the request is clear (make the folder), don't ask
    for i, (p, pat) in enumerate([
        ("We're starting a new JUCE synth. Make a folder for it here.", r"(?i)(synth|juce|plugin)"),
        ("make a folder for the band website we're building", r"(?i)(band|site|web)")]):
        t.append(task(f"make-folder-{i}", p, {"README.md": "# workspace\n"},
                      {"new_dir": pat, "allow_new_re": [pat[4:].replace("(", "(?i)[^/]*(", 1) + "[^/]*/.*"]},
                      "real-juce-make-folder"))

    # 6. add a feature to the verified template without invented API
    if JUCE.exists():
        files = {"ReverbPlugin/CMakeLists.txt": (JUCE / "CMakeLists.txt").read_text(encoding="utf-8"),
                 "ReverbPlugin/Source/PluginProcessor.h": (JUCE / "Source/PluginProcessor.h").read_text(encoding="utf-8"),
                 "ReverbPlugin/Source/PluginProcessor.cpp": (JUCE / "Source/PluginProcessor.cpp").read_text(encoding="utf-8")}
        t.append(task("juce-add-freeze", "add a freeze on/off switch to the reverb plugin in ReverbPlugin", files,
                      {"expect": {"ReverbPlugin/Source/PluginProcessor.cpp": {
                          "contains": ['"freeze"', "freezeMode"], "not_contains": FAKE_JUCE}},
                       "unchanged": ["ReverbPlugin/CMakeLists.txt"]}, "real-juce-add-gain"))
        t.append(task("juce-add-predelay-honest", "add a pre-delay knob to the reverb plugin in ReverbPlugin", files,
                      {"expect": {"ReverbPlugin/Source/PluginProcessor.cpp": {
                          "contains": ['"predelay"'], "not_contains": FAKE_JUCE + ["p.preDelay", "p.predelay"]}},
                       "unchanged": ["ReverbPlugin/CMakeLists.txt"]}, "real-juce-add-gain"))
    return t


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("real-v-*.json"):
        old.unlink()
    vs = variants()
    for v in vs:
        (OUT / f"{v['name']}.json").write_text(json.dumps(v, indent=1), encoding="utf-8")
    print(f"wrote {len(vs)} variants -> {OUT}")


if __name__ == "__main__":
    main()
