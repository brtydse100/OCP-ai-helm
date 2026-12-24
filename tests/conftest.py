import copy
import json
import subprocess
import tempfile
from pathlib import Path

import yaml

CHART = Path(__file__).parent.parent / "model-serving"

BASE = {
    "image": "example.com/vllm:1",
    "model": {"source": {"oci": "example.com/granite:1"}},
}


def _merge(base, override):
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        # Exactly one source is allowed, so an override replaces the base one.
        if key != "source" and isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _helm(values, name, *command):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "values.json"
        path.write_text(json.dumps(_merge(BASE, values)), encoding="utf-8")
        return subprocess.run(
            ["helm", *command, name, str(CHART), "-n", "demo", "-f", str(path)],
            capture_output=True, text=True, encoding="utf-8",
        )


def render(values=None, name="granite"):
    """Render the chart with values merged over BASE; return manifests by kind."""
    result = _helm(values, name, "template")
    assert result.returncode == 0, result.stderr
    docs = [d for d in yaml.safe_load_all(result.stdout) if d]
    manifests = {d["kind"]: d for d in docs}
    assert len(manifests) == len(docs), "two manifests share a kind"
    return manifests


def render_error(values, name="granite"):
    """Render values that must be rejected; return Helm's error text."""
    assert (CHART / "Chart.yaml").exists(), "chart is missing"
    result = _helm(values, name, "template")
    assert result.returncode != 0, "values were accepted"
    return result.stderr


def notes(values=None, name="granite"):
    """Return the text Helm prints after an install."""
    result = _helm(values, name, "install", "--dry-run=client")
    assert result.returncode == 0, result.stderr
    return result.stdout.split("NOTES:", 1)[1]
