"""Merge two reviewed overrides files without touching provider credentials."""

import argparse
from pathlib import Path

import yaml


def merge(voice, editor, approved):
    """Only import scripts reviewed for these trials. Fail on divergent settings."""
    enabled, disabled = set(), set()
    scripts = {"domains": {}, "actions": {}}
    result = {"scripts": scripts}
    for source in (voice, editor):
        if not isinstance(source, dict) or set(source) - {"scripts", "names", "alias_verifications"}:
            raise ValueError("Unexpected override section")
        for key in ("names", "alias_verifications"):
            if key in source:
                if not isinstance(source[key], dict) or result.setdefault(key, source[key]) != source[key]:
                    raise ValueError("Conflicting aliases or verification records")
        rules = source.get("scripts")
        if not isinstance(rules, dict) or set(rules) - {"enabled", "disabled", "domains", "actions"}:
            raise ValueError("Unexpected script rules")
        for field, pool in (("enabled", enabled), ("disabled", disabled)):
            ids = rules.get(field, [])
            if not isinstance(ids, list) or not all(isinstance(s, str) and s.strip() for s in ids):
                raise ValueError("Invalid script list")
            pool.update(ids)
        if set(rules.get("enabled", [])).intersection(rules.get("disabled", [])):
            raise ValueError("Conflicting script activation in a single profile")
        for field in ("domains", "actions"):
            for name, value in rules.get(field, {}).items():
                if name not in rules.get("enabled", []) or scripts[field].setdefault(name, value) != value:
                    raise ValueError("Conflicting or unexpected script capability")
    if not approved or enabled != set(approved):
        raise ValueError("Review the precise union of both enabled script lists")
    scripts.update(enabled=sorted(enabled), disabled=sorted(disabled - enabled))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("voice", type=Path)
    parser.add_argument("editor", type=Path)
    parser.add_argument("--allow", action="append", required=True)
    args = parser.parse_args()
    print(yaml.safe_dump(merge(yaml.safe_load(args.voice.read_text(encoding="utf-8")),
                               yaml.safe_load(args.editor.read_text(encoding="utf-8")),
                               args.allow), allow_unicode=True), end="")
