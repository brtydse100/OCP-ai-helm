# Model-serving Helm Chart Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Helm chart that deploys one LLM per release on OpenShift AI, with optional LMCache and GPU type selection.

**Architecture:** Each release renders a ServingRuntime and an InferenceService sharing the release name, plus client RBAC when auth is on. A values schema rejects malformed input; template checks cover what a schema cannot. Tests render the chart with `helm template` and assert on the parsed YAML.

**Tech Stack:** Helm 4.3, Python 3.12 with pytest, PyYAML and jsonschema (all installed).

**Spec:** `docs/superpowers/specs/2026-12-24-model-serving-chart-design.md`

## Global Constraints

- Value names and defaults are exactly those in the spec's Values block.
- Chart `apiVersion: v2`, name `model-serving`, version `0.1.0`, in `model-serving/`.
- KServe APIs: `serving.kserve.io/v1alpha1` ServingRuntime, `serving.kserve.io/v1beta1` InferenceService.
- No credentials in values, examples or tests.
- The folder is not a git repository. Task 1 runs `git init`; commits stay local.
- Commit messages end with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.

## Review Focus

1. LMCache on a multi-GPU pod: memory grows by the cache size times the GPU count (Task 3).
2. `extraArgs` repeating a flag the chart sets, as `--port=9000` or `--port` alone: rejected with the flag's name (Task 1).
3. Several GPU types listed: a node with any one of them qualifies (Task 2).
4. A release name containing a dot: rejected with a clear message (Task 1).
5. Leading slash in an S3 or PVC path: removed, no `//` in the result (Task 1).

## Files

| File | Responsibility |
|---|---|
| `model-serving/Chart.yaml`, `values.yaml`, `values.schema.json` | Metadata, defaults, input validation |
| `model-serving/templates/_helpers.tpl` | Labels, vLLM args, memory total, GPU resource and label, checks |
| `model-serving/templates/servingruntime.yaml` | vLLM container |
| `model-serving/templates/inferenceservice.yaml` | Model source, resources, scheduling, exposure |
| `model-serving/templates/client-rbac.yaml` | `<release>-client` ServiceAccount, Role, RoleBinding |
| `model-serving/templates/NOTES.txt` | How to call the model; warnings |
| `model-serving/examples/{oci,s3,pvc,lmcache-h100}.yaml` | Working starting points |
| `tests/conftest.py`, `tests/test_chart.py`, `tests/crds/` | Rendering helper, tests, CRD copies |
| `README.md` | Prerequisites, usage, image and GPU label lookup |

---

### Task 1: Deploy a model from any of the three sources

**Files:** Create `.gitignore`, all chart files except `client-rbac.yaml`, `NOTES.txt` and the examples; `tests/conftest.py`, `tests/test_chart.py`, `tests/crds/`.

**Interfaces:**
- Produces, in `tests/conftest.py`: `BASE: dict` (`image: example.com/vllm:1`, `model.source.oci: example.com/granite:1`); `render(values: dict | None = None, name: str = "granite") -> dict[str, dict]`, which merges over `BASE`, replaces `model.source` whole, and returns manifests keyed by `kind`; `render_error(values, name="granite") -> str`, which asserts failure and returns stderr.
- Produces, in `_helpers.tpl`: `model-serving.args` (YAML list), `model-serving.memoryGiB` (integer), `model-serving.validate`.

- [ ] **Step 1:** Run `git init -b main`; ignore `__pycache__/`, `.pytest_cache/`, `*.tgz`. Commit `docs/`.
- [ ] **Step 2:** Download `config/crd/full/serving.kserve.io_{inferenceservices,servingruntimes}.yaml` from `opendatahub-io/kserve` into `tests/crds/`, recording the commit SHA in `tests/crds/SOURCE`.
- [ ] **Step 3: Write the failing tests**

```python
def isvc(v=None, **k): return render(v, **k)["InferenceService"]
def model(v=None): return isvc(v)["spec"]["predictor"]["model"]
def container(v=None): return render(v)["ServingRuntime"]["spec"]["containers"][0]
def src(**s): return {"model": {"source": s}}

def test_names_and_dashboard_labels():
    m = render()
    for kind in ("ServingRuntime", "InferenceService"):
        assert m[kind]["metadata"]["name"] == "granite"
        assert m[kind]["metadata"]["labels"]["opendatahub.io/dashboard"] == "true"
    assert model()["runtime"] == "granite"
    assert model()["modelFormat"]["name"] == "vLLM"
    assert isvc()["metadata"]["annotations"]["serving.kserve.io/deploymentMode"] == "RawDeployment"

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

@pytest.mark.parametrize("values", [
    src(), src(oci="a/b:1", pvc={"name": "m", "path": "x"}),
    {"image": ""}, {"gpu": {"count": 0}}, {"gpu": {"vendor": "intel"}}, {"typo": 1},
])
def test_bad_values_rejected(values): render_error(values)

@pytest.mark.parametrize("args", [["--port=9000"], ["--port", "9000"]])
def test_managed_flag_rejected(args): assert "--port" in render_error({"extraArgs": args})

def test_dotted_release_name_rejected(): assert "dot" in render_error({}, name="granite.v1")
```

Add `test_matches_crds`, parametrized over the three sources: validate both manifests with `jsonschema` against the matching version's `openAPIV3Schema`, and assert that every key under `spec`, recursively, exists in the CRD, because Kubernetes silently drops unknown fields.

- [ ] **Step 4:** Run `python -m pytest tests -q`. Expected: failures because the chart does not exist.
- [ ] **Step 5: Implement the chart files**
  - Container `kserve-container`, command `python -m vllm.entrypoints.openai.api_server`, port 8080, env `HF_HOME=/tmp/hf_home` followed by `extraEnv`, in-memory `shm` volume of `shmGiB` at `/dev/shm`.
  - ServingRuntime `spec.annotations`: `opendatahub.io/kserve-runtime: vllm`, `prometheus.io/port: "8080"`, `prometheus.io/path: /metrics`. Model format `vLLM`, `autoSelect: false`, `multiModel: false`.
  - CPU, memory and GPU go on the InferenceService, with requests equal to limits. Pull secrets, tolerations and `nodeSelector` go on the predictor.
  - Schema: `additionalProperties: false` at every level the chart owns, and `oneOf` for the model source.
  - Managed flags rejected in `extraArgs`: `--port`, `--model`, `--served-model-name`, `--tensor-parallel-size`, `--kv-transfer-config`, `--kv-offloading-backend`, `--kv-offloading-size`.
- [ ] **Step 6:** Run `python -m pytest tests -q`. Expected: all pass.
- [ ] **Step 7:** Commit: `feat: deploy an LLM on vLLM from OCI, S3 or PVC`.

### Task 2: Choose the GPU type

**Files:** Modify `_helpers.tpl`, `inferenceservice.yaml`, `servingruntime.yaml`, `tests/test_chart.py`.

**Interfaces:** Consumes the Task 1 test helpers. Produces helpers `model-serving.gpuResource` and `model-serving.gpuProductLabel`.

- [ ] **Step 1: Write the failing tests**

```python
def gpu_rule(gpu):
    a = isvc({"gpu": gpu})["spec"]["predictor"]["affinity"]["nodeAffinity"]
    terms = a["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
    assert len(terms) == 1
    return terms[0]["matchExpressions"]

def test_no_affinity_by_default(): assert "affinity" not in isvc()["spec"]["predictor"]

def test_any_listed_type_matches():
    types = ["NVIDIA-H100-80GB-HBM3", "NVIDIA-L40S"]
    assert gpu_rule({"products": types}) == [{"key": "nvidia.com/gpu.product", "operator": "In", "values": types}]

def test_amd():
    assert gpu_rule({"vendor": "amd", "products": ["X"]})[0]["key"] == "amd.com/gpu.product-name"
    v = {"gpu": {"vendor": "amd"}}
    assert model(v)["resources"]["limits"]["amd.com/gpu"] == "1"
    notes = render(v)["ServingRuntime"]["metadata"]["annotations"]
    assert notes["opendatahub.io/recommended-accelerators"] == '["amd.com/gpu"]'

def test_overrides():
    gpu = {"resourceName": "nvidia.com/mig-3g.40gb", "productLabel": "example.com/gpu", "products": ["X"]}
    assert "nvidia.com/mig-3g.40gb" in model({"gpu": gpu})["resources"]["limits"]
    assert gpu_rule(gpu)[0]["key"] == "example.com/gpu"
```

- [ ] **Step 2:** Run `python -m pytest tests -q`. Expected: the new tests fail, except the default case.
- [ ] **Step 3:** Implement the two helpers and the affinity. Add a case with `products` set to `test_matches_crds`.
- [ ] **Step 4:** Run the tests. Expected: all pass. Commit: `feat: select GPU type`.

### Task 3: LMCache

**Files:** Modify `_helpers.tpl`, `tests/test_chart.py`.

**Interfaces:** Extends `model-serving.args` and `model-serving.memoryGiB` from Task 1.

- [ ] **Step 1: Write the failing tests**

```python
def kv_args(v): return [a for a in container(v)["args"] if a.startswith("--kv-transfer-config=")]

def test_lmcache_off_by_default(): assert kv_args({}) == []

def test_lmcache_config():
    [arg] = kv_args({"lmcache": {"enabled": True, "cpuSizeGiB": 30}})
    assert json.loads(arg.split("=", 1)[1]) == {
        "kv_connector": "LMCacheConnectorV1", "kv_role": "kv_both",
        "kv_connector_extra_config": {"lmcache.local_cpu": True, "lmcache.max_local_cpu_size": 30}}

def test_lmcache_memory_scales_with_gpus():
    v = {"gpu": {"count": 2}, "lmcache": {"enabled": True, "cpuSizeGiB": 30}}
    assert model(v)["resources"]["limits"]["memory"] == "84Gi"

def test_lmcache_size_rejected(): render_error({"lmcache": {"enabled": True, "cpuSizeGiB": 0}})
```

- [ ] **Step 2:** Run the tests. Expected: the config and memory tests fail.
- [ ] **Step 3:** Implement. Place the argument before `extraArgs`.
- [ ] **Step 4:** Run the tests. Expected: all pass. Commit: `feat: optional LMCache CPU offloading`.

### Task 4: Authentication and external access

**Files:** Create `client-rbac.yaml`, `NOTES.txt`. Modify `inferenceservice.yaml`, `tests/test_chart.py`.

**Interfaces:** Consumes the Task 1 test helpers.

- [ ] **Step 1: Write the failing tests**

```python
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

def test_route(): assert isvc({"route": {"enabled": True}})["metadata"]["labels"][VIS] == "exposed"

@pytest.mark.parametrize("auth", [{"enabled": False}, {"createClient": False}])
def test_no_client(auth): assert not {"ServiceAccount", "Role", "RoleBinding"} & render({"auth": auth}).keys()

def test_auth_off():
    assert isvc({"auth": {"enabled": False}})["metadata"]["annotations"][AUTH] == "false"
```

- [ ] **Step 2:** Run the tests. Expected: the new tests fail.
- [ ] **Step 3:** Implement. NOTES shows how to read the URL from the InferenceService status, `oc create token <release>-client` when a client is created, and a `/v1/models` call. It warns when the route is on with auth off, and when LMCache is on (the image must contain it).
- [ ] **Step 4:** Run the tests. Expected: all pass. Commit: `feat: token auth and optional route`.

### Task 5: Examples and README

**Files:** Create the four examples and `README.md`. Modify `tests/test_chart.py`.

- [ ] **Step 1: Write the failing test**

```python
CHART = Path(__file__).parent.parent / "model-serving"

@pytest.mark.parametrize("name", ["oci", "s3", "pvc", "lmcache-h100"])
def test_example_lints(name):
    values = CHART / "examples" / f"{name}.yaml"
    r = subprocess.run(["helm", "lint", "--strict", CHART, "-f", values], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
```

- [ ] **Step 2:** Run the tests. Expected: four failures.
- [ ] **Step 3:** Write the examples, using obvious placeholders for registries and secret names. `lmcache-h100.yaml` combines LMCache with `products: [NVIDIA-H100-80GB-HBM3]`.
- [ ] **Step 4:** Write the README: prerequisites, install and upgrade, a values table, S3 secret labels, and these lookups:
  - vLLM image: `oc get templates -n redhat-ods-applications -o yaml | grep image:`
  - GPU types: `oc get nodes -L nvidia.com/gpu.product`
  - LMCache in the image: `podman run --rm --entrypoint python <image> -c "import lmcache"`

  State that the chart was tested by rendering and schema checks only.
- [ ] **Step 5:** Run `python -m pytest tests -q`. Expected: all pass. Commit: `docs: examples and README`.
