"""RED-first proof: bridge must create 3 distinct judge callables for 3 family commands."""
import importlib.util, json, os, sys
from pathlib import Path
BRIDGE = Path(__file__).resolve().with_name("semantic_validator_bridge.py")
spec = importlib.util.spec_from_file_location("semantic_validator_bridge", BRIDGE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

def test_three_family_commands_produce_three_callables():
    req = {
        "judge_families": ["family-a", "family-b", "family-c"],
        "judge_commands": [["python", "a.py"], ["python", "b.py"], ["python", "c.py"]],
    }
    resolved = mod._judge_commands_from_request(req)
    assert len(resolved) == 3
    assert [fam for fam, _ in resolved] == ["family-a", "family-b", "family-c"]
    assert [cmd[1] for _, cmd in resolved] == ["a.py", "b.py", "c.py"]
    judges = [mod._judge_from_command(cmd) for _, cmd in resolved]
    assert len({id(j) for j in judges}) == 3

def test_legacy_single_command_still_degrades_honestly():
    req = {"judge_command": ["python", "one.py"]}
    resolved = mod._judge_commands_from_request(req)
    assert len(resolved) == 1
    assert resolved[0][0] == "undeclared"

if __name__ == "__main__":
    test_three_family_commands_produce_three_callables()
    test_legacy_single_command_still_degrades_honestly()
    print("BRIDGE_MULTIJUDGE_OK")
