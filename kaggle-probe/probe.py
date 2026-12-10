#!/usr/bin/env python3
"""Inspect the Common Voice FR TTS dataset layout on Kaggle."""
import json
import os
from pathlib import Path

INPUT = Path("/kaggle/input")
print("--- top dirs ---")
for entry in sorted(INPUT.iterdir()):
    print(entry)
root = next(p for p in INPUT.rglob("manifest.jsonl"))
print("manifest", root)
with root.open("r", encoding="utf-8") as handle:
    for i, line in enumerate(handle):
        if i >= 3:
            break
        data = json.loads(line)
        print("keys", sorted(data.keys()))
        print(json.dumps(data, ensure_ascii=False)[:600])
print("clips dir", (root.parent / "clips").is_dir())
clips = list((root.parent / "clips").glob("*.mp3"))
print("clips", len(clips), "sample", [p.name for p in clips[:5]])
speakers = root.parent / "speakers.json"
if speakers.is_file():
    data = json.loads(speakers.read_text())
    print("speakers type", type(data), "len", len(data))
    first = data[0] if isinstance(data, list) else next(iter(data.items()))
    print("speaker sample", json.dumps(first, ensure_ascii=False)[:500])
# durations
