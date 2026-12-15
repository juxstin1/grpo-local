"""Live, per-attempt evidence of source availability, owned by the trusted caller."""
from __future__ import annotations

from pathlib import Path
import re


DELAY = "delay-intervals/plugin/source/PluginProcessor.cpp"
JUCE = "/opt/JUCE/"
HEADER = JUCE + "modules/juce_audio_processors_headless/processors/juce_AudioProcessor.h"
REQUIRED = {
    "delay-intervals-research-delay-samples": {
        DELAY: ('"8th dotted", 0.1875f', "proportion / static_cast<float>(lastBpm)) * 240",
                "maxDelayTime = 250", "(maxDelayTime / 1000) * lastSampleRate", "juce::jmin(result, limit)"),
    },
    "juce-research-installed": {
        JUCE + "CMakeLists.txt": ("project(JUCE VERSION 9.0.2 ",),
        HEADER: ("class JUCE_API  AudioProcessor :",),
    },
}


def _read_path(tool: str, args: dict) -> str | None:
    if tool in ("read_file_lines", "read_file_chars"):
        path = args.get("path")
        if isinstance(path, str) and not path.startswith("/"):
            return Path(path).as_posix()
    if tool == "shell_command" and args.get("cwd") in (None, "", "."):
        # Only credit a direct, single-file read. Shell output alone can be printed
        # by an unrelated command. Other shell operations remain available as usual.
        command = args.get("command")
        if isinstance(command, str):
            m = re.fullmatch(r"\s*(?:head|tail)(?:\s+-n\s*\+?\d+)?\s+(?:\./)?([\w./-]+)\s*", command)
            if m:
                return m[1]
    return None


class ResearchSession:
    """Dispatch through the existing tools. Only the collector can confirm delivery."""

    def __init__(self, ws: Path, task: dict):
        self.ws = ws.resolve()
        self.task = task["name"]
        self.required = REQUIRED[self.task]
        self._pending = []
        self._seen = set()
        self._last_round = -1
        self._closed = False

    def _advance(self, round_index: int):
        if self._closed or type(round_index) is not int or round_index < max(0, self._last_round):
            raise ValueError("Invalid research session or round")
        self._last_round = round_index

    def execute(self, tool: str, args: dict, delegate, *, round_index: int, call_id: str | None = None) -> str:
        self._advance(round_index)
        path = _read_path(tool, args)
        result = delegate(tool, args)
        if (path in self.required and isinstance(result, str) and
                "Builtin tool error" not in result and "(exit code " not in result):
            self._pending.append((round_index, call_id, path, result))
        return result

    def observe(self, rendered_result: str, *, round_index: int, call_id: str | None = None):
        """Call only for an actual tool result in a later round's rendered input."""
        self._advance(round_index)
        for i, (issued, issued_id, path, result) in enumerate(self._pending):
            if issued < round_index and issued_id == call_id and result == rendered_result:
                self._seen.update((path, fact) for fact in self.required[path] if fact in result)
                self._pending.pop(i)
                break

    def finish(self, ws: Path, task: dict) -> bool:
        if self._closed or self.ws != ws.resolve() or self.task != task["name"]:
            raise ValueError("Research evidence belongs to another attempt")
        self._closed = True
        return all((path, fact) in self._seen for path, facts in self.required.items() for fact in facts)
