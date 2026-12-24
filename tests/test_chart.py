import functools
import json
import subprocess
from pathlib import Path

import jsonschema
import pytest
import yaml

from conftest import CHART, render, render_error


def isvc(v=None, **k): return render(v, **k)["InferenceService"]
def model(v=None): return isvc(v)["spec"]["predictor"]["model"]
def container(v=None): return render(v)["ServingRuntime"]["spec"]["containers"][0]
def src(**s): return {"model": {"source": s}}


# --- Core ---------------------------------------------------------------

def test_names_and_dashboard_labels():
    m = render()
    for kind in ("ServingRuntime", "InferenceService"):
        assert m[kind]["metadata"]["name"] == "granite"
        assert m[kind]["metadata"]["labels"]["opendatahub.io/dashboard"] == "true"
    assert model()["runtime"] == "granite"
    assert model()["modelFormat"]["name"] == "vLLM"
    assert isvc()["metadata"]["annotations"]["serving.kserve.io/deploymentMode"] == "RawDeployment"


def test_display_name():
    key = "openshift.io/display-name"
    assert isvc()["metadata"]["annotations"][key] == "granite"
    assert isvc({"displayName": "Granite 8B"})["metadata"]["annotations"][key] == "Granite 8B"


def test_sources():
    assert model()["storageUri"] == "oci://example.com/granite:1"
    assert model(src(pvc={"name": "models", "path": "/llama"}))["storageUri"] == "pvc://models/llama"
    s3 = model(src(s3={"secretName": "conn", "path": "/llama"}))
    assert s3["storage"] == {"key": "conn", "path": "llama"} and "storageUri" not in s3


def test_default_args():
    assert container()["args"] == ["--port=8080", "--model=/mnt/models", "--served-model-name=granite"]


def test_multi_gpu_and_extra_args():
    args = container({"gpu": {"count": 2}, "extraArgs": ["--max-model-len=4096"]})["args"]
    assert args[-2:] == ["--tensor-parallel-size=2", "--max-model-len=4096"]


def test_resources_and_rollout():
    r = model()["resources"]
    for k in ("requests", "limits"):
        assert r[k]["nvidia.com/gpu"] == "1" and r[k]["memory"] == "24Gi"
    p = isvc()["spec"]["predictor"]
    assert p["minReplicas"] == p["maxReplicas"] == 1
    assert p["deploymentStrategy"]["rollingUpdate"] == {"maxSurge": 0, "maxUnavailable": 1}


def test_pod_settings_pass_through():
    tolerations = [{"key": "nvidia.com/gpu", "operator": "Exists"}]
    p = isvc({"imagePullSecrets": ["pull"], "tolerations": tolerations,
              "nodeSelector": {"zone": "a"}})["spec"]["predictor"]
    assert p["imagePullSecrets"] == [{"name": "pull"}]
    assert p["tolerations"] == tolerations
    assert p["nodeSelector"] == {"zone": "a"}
    env = {"name": "VLLM_LOGGING_LEVEL", "value": "DEBUG"}
    assert env in container({"extraEnv": [env]})["env"]


@pytest.mark.parametrize("values, mentions", [
    (src(), "source"),
    (src(oci="a/b:1", pvc={"name": "m", "path": "x"}), "source"),
    ({"image": ""}, "image"),
    ({"gpu": {"count": 0}}, "count"),
    (src(oci="oci://a/b:1"), "oci"),
    ({"typo": 1}, "typo"),
])
def test_bad_values_rejected(values, mentions):
    assert mentions in render_error(values)


@pytest.mark.parametrize("args", [["--port=9000"], ["--port", "9000"]])
def test_managed_flag_rejected(args):
    assert "--port" in render_error({"extraArgs": args})


def test_dotted_release_name_rejected():
    assert "dot" in render_error({}, name="granite.v1")


# --- GPU type -----------------------------------------------------------

def gpu_rule(gpu):
    a = isvc({"gpu": gpu})["spec"]["predictor"]["affinity"]["nodeAffinity"]
    terms = a["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
    assert len(terms) == 1
    return terms[0]["matchExpressions"]


def test_no_affinity_by_default():
    assert "affinity" not in isvc()["spec"]["predictor"]


def test_any_listed_type_matches():
    types = ["NVIDIA-H100-80GB-HBM3", "NVIDIA-L40S"]
    assert gpu_rule({"products": types}) == [{"key": "nvidia.com/gpu.product", "operator": "In", "values": types}]


def test_accelerator_annotation():
    notes = render()["ServingRuntime"]["metadata"]["annotations"]
    assert notes["opendatahub.io/recommended-accelerators"] == '["nvidia.com/gpu"]'


def test_overrides():
    gpu = {"resourceName": "nvidia.com/mig-3g.40gb", "productLabel": "example.com/gpu", "products": ["X"]}
    assert "nvidia.com/mig-3g.40gb" in model({"gpu": gpu})["resources"]["limits"]
    assert gpu_rule(gpu)[0]["key"] == "example.com/gpu"


# --- LMCache ------------------------------------------------------------

def kv_args(v):
    return [a for a in container(v)["args"] if a.startswith("--kv-transfer-config=")]


def test_lmcache_off_by_default():
    assert kv_args({}) == []


def test_lmcache_config():
    [arg] = kv_args({"lmcache": {"enabled": True, "cpuSizeGiB": 30}})
    assert json.loads(arg.split("=", 1)[1]) == {
        "kv_connector": "LMCacheConnectorV1", "kv_role": "kv_both",
        "kv_connector_extra_config": {"lmcache.local_cpu": True, "lmcache.max_local_cpu_size": 30}}


def test_lmcache_memory_scales_with_gpus():
    v = {"gpu": {"count": 2}, "lmcache": {"enabled": True, "cpuSizeGiB": 30}}
    assert model(v)["resources"]["limits"]["memory"] == "84Gi"


def test_lmcache_size_rejected():
    assert "cpuSizeGiB" in render_error({"lmcache": {"enabled": True, "cpuSizeGiB": 0}})


# --- Authentication and route -------------------------------------------

AUTH, VIS = "security.opendatahub.io/enable-auth", "networking.kserve.io/visibility"


def test_secure_defaults():
    m = render()
    assert m["InferenceService"]["metadata"]["annotations"][AUTH] == "true"
    assert VIS not in m["InferenceService"]["metadata"]["labels"]
    assert m["ServiceAccount"]["metadata"]["name"] == "granite-client"
    assert m["Role"]["rules"] == [{"apiGroups": ["serving.kserve.io"], "resources": ["inferenceservices"],
                                   "resourceNames": ["granite"], "verbs": ["get"]}]
    assert m["RoleBinding"]["roleRef"]["name"] == m["Role"]["metadata"]["name"]
    assert m["RoleBinding"]["subjects"][0]["name"] == "granite-client"


def test_route():
    assert isvc({"route": {"enabled": True}})["metadata"]["labels"][VIS] == "exposed"


def test_route_timeout_allows_long_answers():
    key = "haproxy.router.openshift.io/timeout"
    assert key not in isvc()["metadata"]["annotations"]
    assert isvc({"route": {"enabled": True}})["metadata"]["annotations"][key] == "300s"
    longer = {"route": {"enabled": True, "timeoutSeconds": 900}}
    assert isvc(longer)["metadata"]["annotations"][key] == "900s"


@pytest.mark.parametrize("auth", [{"enabled": False}, {"createClient": False}])
def test_no_client(auth):
    assert not {"ServiceAccount", "Role", "RoleBinding"} & render({"auth": auth}).keys()


def test_auth_off():
    assert isvc({"auth": {"enabled": False}})["metadata"]["annotations"][AUTH] == "false"


# --- CRD conformance ----------------------------------------------------

@functools.lru_cache
def crd_schema(kind, version):
    plural = kind.lower() + "s"
    path = Path(__file__).parent / "crds" / f"serving.kserve.io_{plural}.yaml"
    crd = yaml.load(path.read_text(encoding="utf-8"), getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    [match] = [v for v in crd["spec"]["versions"] if v["name"] == version]
    schema = match["schema"]["openAPIV3Schema"]
    jsonschema.Draft202012Validator.check_schema(schema)
    return schema


def unknown_fields(value, schema, path="spec"):
    """Fields the API server would silently drop."""
    if schema.get("x-kubernetes-preserve-unknown-fields"):
        return []
    if isinstance(value, list):
        return [u for i, v in enumerate(value) for u in unknown_fields(v, schema.get("items", {}), f"{path}[{i}]")]
    if not isinstance(value, dict):
        return []
    found = []
    for key, child in value.items():
        if key in schema.get("properties", {}):
            found += unknown_fields(child, schema["properties"][key], f"{path}.{key}")
        elif isinstance(schema.get("additionalProperties"), dict):
            found += unknown_fields(child, schema["additionalProperties"], f"{path}.{key}")
        else:
            found.append(f"{path}.{key}")
    return found


@pytest.mark.parametrize("values", [
    src(oci="example.com/granite:1"),
    src(s3={"secretName": "conn", "path": "llama"}),
    src(pvc={"name": "models", "path": "llama"}),
    {"gpu": {"products": ["NVIDIA-L40S"]}},
    {"lmcache": {"enabled": True}},
], ids=["oci", "s3", "pvc", "gpu-type", "lmcache"])
def test_matches_crds(values):
    manifests = render(values)
    for kind in ("ServingRuntime", "InferenceService"):
        schema = crd_schema(kind, manifests[kind]["apiVersion"].split("/")[1])
        jsonschema.Draft202012Validator(schema).validate(manifests[kind])
        assert unknown_fields(manifests[kind]["spec"], schema["properties"]["spec"]) == []


# --- Examples -----------------------------------------------------------

@pytest.mark.parametrize("name", ["oci", "s3", "pvc", "lmcache-h100"])
def test_example_lints(name):
    values = CHART / "examples" / f"{name}.yaml"
    r = subprocess.run(["helm", "lint", "--strict", CHART, "-f", values], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
