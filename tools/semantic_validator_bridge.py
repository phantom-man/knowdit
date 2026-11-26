"""Subprocess bridge to the certified semantic_validator (G47/G50: all paths config-driven).

Protocol: one JSON object on stdin -> one JSON object on stdout.
  stdin:  {"item": {...}, "source": {"path": "text", ...},
           "judge_command": ["<cmd>", ...] | null,
           "judge_families": ["family-a", ...] | null,
           "config_path": "<path>" | null,
           "validator_module_dir": "<dir>" | null}
  stdout: the validator's real verdict dict, unmodified.

The emitting model is never part of the request, and the validator never forwards
model/emitter/seat to any judge (blindness law). With no judge_command the real
verdict is QUESTIONABLE with evidence insufficient_judges - never a fabricated VERIFIED.
"""
import json
import os
import subprocess
import sys


def _judge_from_command(command):
    def judge(payload):
        proc = subprocess.run(command, input=json.dumps(payload), text=True,
                              capture_output=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError("judge command failed: %s" % proc.stderr[:400])
        return json.loads(proc.stdout)
    return judge


def _judge_commands_from_request(req):
    """Resolve one judge callable PER configured family command.

    Legacy single judge_command remains supported for honest degradation. Each
    command is a separate argv list; no command is fanned out or duplicated.
    """
    families = list(req.get("judge_families") or [])
    commands = req.get("judge_commands") or []
    if commands:
        return [(families[i] if i < len(families) else "undeclared", cmd)
                for i, cmd in enumerate(commands)]
    command = req.get("judge_command")
    return [((families[0] if families else "undeclared"), command)] if command else []


def main():
    req = json.load(sys.stdin)
    module_dir = req.get("validator_module_dir")
    if module_dir:
        sys.path.insert(0, module_dir)
    import semantic_validator
    resolved = _judge_commands_from_request(req)
    judges = [_judge_from_command(command) for _, command in resolved]
    families = [family for family, _ in resolved]
    result = semantic_validator.validate(
        req["item"], req["source"], judges=judges,
        config_path=req.get("config_path"),
        judge_families=families,
    )
    json.dump(result, sys.stdout)


if __name__ == "__main__":
    main()
