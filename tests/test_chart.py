import functools
import json
import re
import subprocess
from pathlib import Path

import jsonschema
import pytest
import yaml

from conftest import CHART, notes, render, render_error


def isvc(v=None, **k): return render(v, **k)["InferenceService"]
def model(v=None): return isvc(v)["spec"]["predictor"]["model"]
def container(v=None): return render(v)["ServingRuntime"]["spec"]["containers"][0]
def src(**s): return {"model": {"source": s}}


HF = src(uri="hf://ibm/granite")
CACHE = {**HF, "modelCache": {"enabled": True, "size": "20Gi", "nodeGroup": "gpus"}, "auth": {"enabled": False}}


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


def test_args_reach_vllm_exactly_as_written():
    args = ["--max-model-len", 1000000, "--gpu-memory-utilization", 0.9, "--port=9000", "-tp", "2",
            "--new_flag.x=a b", '--json={"a":{"b":1}}', "$(KEY)"]
    assert model({"args": args})["args"] == [str(a) for a in args]
    assert "args" not in model()


def test_kserve_templating_does_not_change_args_or_env():
    """KServe runs the container through a Go template."""
    m = model({"args": ["--chat-template={{ x }}"], "env": [{"name": "T", "value": "{{ y }}"}]})
    assert m["args"] == ["--chat-template={{`{{`}} x }}"]
    assert m["env"] == [{"name": "T", "value": "{{`{{`}} y }}"}]


def test_requests_and_limits():
    r = model({"resources": {"requests": {"cpu": 2}, "limits": {"memory": "64Gi"}}})["resources"]
    assert r["requests"] == {"cpu": 2, "memory": "24Gi", "nvidia.com/gpu": "1"}
    assert r["limits"] == {"cpu": 8, "memory": "64Gi", "nvidia.com/gpu": "1"}


def test_gpu_resource():
    m = render({"gpu": {"resource": "amd.com/gpu", "count": 4}})
    r = m["InferenceService"]["spec"]["predictor"]["model"]["resources"]
    for k in ("requests", "limits"):
        assert r[k]["amd.com/gpu"] == "4" and "nvidia.com/gpu" not in r[k]
    notes = m["ServingRuntime"]["metadata"]["annotations"]
    assert notes["opendatahub.io/recommended-accelerators"] == '["amd.com/gpu"]'


def test_rollout():
    p = isvc({"replicas": 3})["spec"]["predictor"]
    assert p["minReplicas"] == p["maxReplicas"] == 3
    assert p["deploymentStrategy"]["rollingUpdate"] == {"maxSurge": 0, "maxUnavailable": 1}


def test_pod_settings_pass_through():
    tolerations = [{"key": "nvidia.com/gpu", "operator": "Exists"}]
    affinity = {"nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {"nodeSelectorTerms": [
        {"matchExpressions": [{"key": "nvidia.com/gpu.product", "operator": "In", "values": ["A", "B"]}]}]}}}
    env = [{"name": "VLLM_API_KEY", "valueFrom": {"secretKeyRef": {"name": "k", "key": "k"}}}]
    p = isvc({"imagePullSecrets": ["pull"], "tolerations": tolerations, "affinity": affinity,
              "nodeSelector": {"zone": "a"}, "env": env})["spec"]["predictor"]
    assert p["imagePullSecrets"] == [{"name": "pull"}]
    assert p["tolerations"] == tolerations and p["affinity"] == affinity
    assert p["nodeSelector"] == {"zone": "a"} and p["model"]["env"] == env


def names(m): return {k: d["metadata"]["name"] for k, d in m.items()}


@pytest.mark.parametrize("values, expected", [
    ({"nameOverride": "chat"}, "granite-chat"),
    ({"fullnameOverride": "my-llm", "nameOverride": "x"}, "my-llm"),
])
def test_name_overrides(values, expected):
    m = render({**values, "route": {"enabled": True}})
    assert all(n.startswith(expected) for n in names(m).values()), names(m)
    assert m["InferenceService"]["spec"]["predictor"]["model"]["runtime"] == expected
    assert f"--served-model-name={expected}" in m["ServingRuntime"]["spec"]["containers"][0]["args"]
    assert m["Role"]["rules"][0]["resourceNames"] == [expected]
    assert m["Route"]["spec"]["to"]["name"] == f"{expected}-predictor"


@pytest.mark.parametrize("values, expected", [({}, "demo"), ({"namespaceOverride": "team-a"}, "team-a")])
def test_namespace(values, expected):
    m = render({**values, "route": {"enabled": True}, **CACHE})
    assert {d["metadata"]["namespace"] for d in m.values()} == {expected}
    assert m["RoleBinding"]["subjects"][0]["namespace"] == expected
    assert f"-n {expected}" in notes(values)


@pytest.mark.parametrize("values, mentions", [
    (src(), "source"),
    (src(oci="a/b:1", pvc={"name": "m", "path": "x"}), "source"),
    ({"image": ""}, "image"),
    ({"gpu": {"count": 0}}, "count"),
    (src(oci="oci://a/b:1"), "oci"),
    (src(uri="org/model"), "uri"),
    ({"typo": 1}, "typo"),
    ({"extraArgs": ["--x"]}, "extraArgs"),
    ({"env": [{"name": "A", "value": 5}]}, "/env/0/value"),
    ({"fullnameOverride": "a" * 54}, "53"),
    ({"fullnameOverride": "My_LLM"}, "My_LLM"),
])
def test_bad_values_rejected(values, mentions):
    assert mentions in render_error(values)


@pytest.mark.parametrize("name", ["granite.v1", "7b-chat"])
def test_bad_release_name_rejected(name):
    error = render_error({}, name=name)
    assert name in error and "starts with a letter" in error and "dot" in error


@pytest.mark.parametrize("path", [
    "auth.enabled", "gpu.count", "gpu.resource", "resources.requests", "resources.limits", "shmSize",
    "lmcache.enabled", "lmcache.size", "modelCache.enabled", "route.enabled", "timeoutSeconds", "replicas",
    "auth", "gpu", "resources", "lmcache", "modelCache", "route",
])
def test_blank_value_rejected(path):
    """Helm drops blank keys, defaults included, so the schema must require them."""
    *parents, last = path.split(".")
    values = {last: None}
    for parent in parents:
        values = {parent: values}
    assert f"missing property '{last}'" in render_error(values)


def test_runtime_settings():
    runtime = render({"image": "example.com/other:2", "shmSize": "5Gi"})["ServingRuntime"]["spec"]
    assert runtime["containers"][0]["image"] == "example.com/other:2"
    assert runtime["volumes"][0]["emptyDir"]["sizeLimit"] == "5Gi"


def test_runtime_change_restarts_the_model():
    """Older KServe versions do not watch the ServingRuntime."""
    def pod_annotations(v=None): return isvc(v)["spec"]["predictor"]["annotations"]
    base = pod_annotations()
    for change in ({"image": "example.com/vllm:2"}, {"shmSize": "9Gi"}, {"lmcache": {"enabled": True}}):
        assert pod_annotations(change) != base, change
    assert pod_annotations({"displayName": "New name"}) == base


# --- LMCache ------------------------------------------------------------

def kv_args(v):
    return [a for a in container(v)["args"] if a.startswith("--kv-transfer-config=")]


def test_lmcache_off_by_default():
    assert kv_args({}) == []


def test_lmcache_runs_in_the_pod():
    v = {"lmcache": {"enabled": True, "size": 30}}
    [arg] = kv_args(v)
    config = json.loads(arg.split("=", 1)[1])
    extra = config.pop("kv_connector_extra_config")
    assert config == {"kv_connector": "LMCacheMPConnector", "kv_role": "kv_both",
                      "kv_connector_module_path": "lmcache.integration.vllm.lmcache_mp_connector"}
    assert extra["lmcache.mp.autostart"] is True
    server = extra["lmcache.mp.autostart.server_args"].split()
    assert server[server.index("--l1-size-gb") + 1] == "30"
    assert server[server.index("--http-port") + 1] not in ("8080", "8443")  # taken by vLLM and the auth proxy
    assert model(v)["resources"]["limits"]["memory"] == "24Gi"


def test_lmcache_size_rejected():
    assert "size" in render_error({"lmcache": {"enabled": True, "size": 0}})


# --- Model cache --------------------------------------------------------

def test_model_cache_off_by_default():
    m = render(HF)
    assert "LocalModelNamespaceCache" not in m and "initContainers" not in m["InferenceService"]["spec"]["predictor"]
    assert model(HF)["storageUri"] == "hf://ibm/granite"


def test_model_cache_exists_before_the_model():
    m = render(CACHE)
    cache = m["LocalModelNamespaceCache"]
    assert cache["spec"] == {"sourceModelUri": "hf://ibm/granite", "modelSize": "20Gi", "nodeGroups": ["gpus"]}
    notes = cache["metadata"]["annotations"]
    assert notes["helm.sh/hook"] == "pre-install,pre-upgrade"
    assert notes["helm.sh/hook-delete-policy"] == "hook-failed"  # the default would delete it on upgrade
    assert m["InferenceService"]["metadata"]["annotations"]["serving.kserve.io/nodegroup"] == "gpus"
    assert m["InferenceService"]["spec"]["predictor"]["model"]["storageUri"] == "hf://ibm/granite"


def test_cache_check_can_reach_the_api():
    """OpenShift AI withholds the pod's token unless the model asks for it."""
    assert isvc(CACHE)["spec"]["predictor"]["automountServiceAccountToken"] is True
    assert "automountServiceAccountToken" not in isvc()["spec"]["predictor"]


def test_cache_off_means_off():
    """KServe would otherwise use any cache of the same model, without the wait."""
    key = "serving.kserve.io/disable-localmodel"
    assert isvc(HF)["metadata"]["annotations"][key] == "true"
    assert key not in isvc(CACHE)["metadata"]["annotations"]


def test_cache_name_depends_only_on_the_model():
    def name(v, **k): return render(v, **k)["LocalModelNamespaceCache"]["metadata"]["name"]
    assert name(CACHE) == name(CACHE, name="other")
    assert name(CACHE) != name({**CACHE, **src(uri="hf://ibm/granite2")})
    long = name({**CACHE, **src(uri="hf://ibm/" + "Long_Name." * 20)})
    assert re.fullmatch("m-[a-z0-9-]*[a-z0-9]", long) and len(long) <= 40, long


def test_cache_credentials():
    v = {**CACHE, "modelCache": {**CACHE["modelCache"], "credentials": {"serviceAccountName": "hf"}}}
    assert render(v)["LocalModelNamespaceCache"]["spec"]["serviceAccountName"] == "hf"


def test_pod_waits_for_its_node():
    m = render(CACHE)
    p = m["InferenceService"]["spec"]["predictor"]
    [wait] = p["initContainers"]
    assert wait["image"] == "example.com/vllm:1" and "NodeDownloaded" in wait["command"][-1]
    compile(wait["command"][-1], "wait", "exec")
    assert p["serviceAccountName"] == m["ServiceAccount"]["metadata"]["name"]
    assert m["Role"]["rules"] == [{"apiGroups": ["serving.kserve.io"],
                                   "resources": ["localmodelnamespacecaches"], "verbs": ["get"]}]


@pytest.mark.parametrize("values, mentions", [
    (src(s3={"secretName": "c", "path": "a"}), "model.source.uri"),
    (src(pvc={"name": "c", "path": "a"}), "model.source.uri"),
    ({"modelCache": {"enabled": True, "size": "1Gi", "nodeGroup": ""}}, "nodeGroup"),
    ({"modelCache": {"enabled": True, "size": "", "nodeGroup": "gpus"}}, "size"),
])
def test_bad_model_cache_rejected(values, mentions):
    assert mentions in render_error({**CACHE, **values})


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
    assert not {"Route", "NetworkPolicy"} & render().keys()
    m = render({"route": {"enabled": True}})
    route = m["Route"]
    assert route["metadata"]["name"] == "granite-route"
    assert route["spec"]["to"] == {"kind": "Service", "name": "granite-predictor"}
    assert route["spec"]["port"]["targetPort"] == 8443 and route["spec"]["tls"]["termination"] == "reencrypt"
    assert "host" not in route["spec"]
    assert VIS not in m["InferenceService"]["metadata"]["labels"]  # would make a second route
    assert m["NetworkPolicy"]["spec"]["ingress"][0] == {"ports": [{"port": 8443, "protocol": "TCP"}]}


def test_route_without_auth():
    m = render({"route": {"enabled": True}, "auth": {"enabled": False}})
    assert m["Route"]["spec"]["port"]["targetPort"] == 8080 and m["Route"]["spec"]["tls"]["termination"] == "edge"
    assert m["NetworkPolicy"]["spec"]["ingress"][0] == {"ports": [{"port": 8080, "protocol": "TCP"}]}


def test_route_settings():
    key = "haproxy.router.openshift.io/timeout"
    r = render({"route": {"enabled": True, "name": "chat", "host": "chat.example.com",
                          "labels": {"shard": "public"}, "annotations": {"a": "b"}}})["Route"]
    assert r["metadata"]["name"] == "chat" and r["spec"]["host"] == "chat.example.com"
    assert r["metadata"]["labels"]["shard"] == "public"
    assert r["metadata"]["annotations"] == {"a": "b", key: "300s"}
    r = render({"route": {"enabled": True, "annotations": {key: "5s"}}})["Route"]
    assert r["metadata"]["annotations"] == {key: "5s"}


def test_route_may_not_share_the_models_name():
    """Some OpenShift AI versions delete an unexposed model's same-named route."""
    assert "route.name" in render_error({"route": {"enabled": True, "name": "granite"}})


def test_timeout_reaches_the_auth_proxy():
    assert isvc()["spec"]["predictor"]["timeout"] == 300
    assert isvc({"timeoutSeconds": 900})["spec"]["predictor"]["timeout"] == 900


def test_notes_work_from_the_users_machine():
    internal = notes()
    assert "oc port-forward deploy/granite-predictor 8443:8443" in internal
    assert "oc create token granite-client" in internal
    assert "https://localhost:8443/v1/models" in internal
    assert "8080:8080" in notes({"auth": {"enabled": False}})
    exposed = notes({"route": {"enabled": True}})
    assert "oc get route granite-route" in exposed and "port-forward" not in exposed


def test_no_client_without_auth():
    assert not {"ServiceAccount", "Role", "RoleBinding"} & render({"auth": {"enabled": False}}).keys()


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
    {"lmcache": {"enabled": True}, "args": ["--seed=1"], "env": [{"name": "A", "value": "b"}]},
    CACHE,
], ids=["oci", "s3", "pvc", "lmcache", "model-cache"])
def test_matches_crds(values):
    manifests = render(values)
    for kind in {"ServingRuntime", "InferenceService", "LocalModelNamespaceCache"} & manifests.keys():
        schema = crd_schema(kind, manifests[kind]["apiVersion"].split("/")[1])
        jsonschema.Draft202012Validator(schema).validate(manifests[kind])
        assert unknown_fields(manifests[kind]["spec"], schema["properties"]["spec"]) == []


# --- Examples -----------------------------------------------------------

@pytest.mark.parametrize("name", ["oci", "s3", "pvc", "lmcache-h100", "model-cache"])
def test_example_lints(name):
    values = CHART / "examples" / f"{name}.yaml"
    r = subprocess.run(["helm", "lint", "--strict", CHART, "-f", values], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
