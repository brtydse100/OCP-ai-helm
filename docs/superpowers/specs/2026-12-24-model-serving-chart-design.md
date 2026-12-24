# Model-serving Helm chart: design

**Status:** core design approved 2026-12-24. The LMCache and GPU type sections were requested afterwards; their details await review.

## Intent

Deploy an LLM on OpenShift AI from a values file instead of dashboard clicks, so deployments are repeatable across models and environments. (The "why" is our reading, not something the user stated.)

## Goals

- One Helm release deploys one LLM on vLLM, on GPU, through KServe in standard (RawDeployment) mode.
- Model source is exactly one of: OCI image (ModelCar), S3, PVC.
- Token authentication on by default; external route off by default.
- LMCache can be switched on to offload KV cache to CPU memory.
- The GPU type can be chosen.
- The deployment carries the labels the OpenShift AI dashboard uses.
- Bad values fail at `helm install`, with a readable message.

## Non-goals

Predictive models, CPU-only serving, multi-node serving, llm-d, autoscaling, installing operators, creating the namespace, creating S3 credentials, shared or remote LMCache storage, OpenShift AI hardware profiles.

**Anti-goal:** credentials in a values file.

## Assumptions

OpenShift AI with KServe, the GPU operator (with its node labels) and the project namespace already exist. The OpenShift AI version is not known yet.

## Approaches

| Approach | Trade-off |
|---|---|
| **One release per model, chart owns its ServingRuntime (chosen)** | Independent upgrade and rollback; runtime settings are versioned with the model. Each release carries its own small runtime. |
| One release listing many models | One file for everything, but a bad change or rollback touches every model. |
| InferenceService only, using the cluster's runtime | Less YAML, but behaviour depends on what each cluster has installed. |

## Values

```yaml
displayName: ""            # dashboard name; defaults to the release name
image: ""                  # required: vLLM image
imagePullSecrets: []       # list of secret names
model:
  source: {}               # exactly one of:
                           #   oci: registry/repo:tag
                           #   s3:  {secretName: ..., path: ...}
                           #   pvc: {name: ..., path: ...}
replicas: 1
gpu:
  products: []             # allowed GPU types, as node label values
  count: 1                 # per replica
  resourceName: nvidia.com/gpu          # change for a MIG slice or another vendor
  productLabel: nvidia.com/gpu.product  # node label that holds the GPU type
resources:
  cpu: 4
  memoryGiB: 24            # excludes LMCache memory
  shmGiB: 2
lmcache:
  enabled: false
  cpuSizeGiB: 20           # per GPU
tolerations: []
nodeSelector: {}
extraArgs: []              # further vLLM arguments
extraEnv: []
auth:
  enabled: true
  createClient: true       # service account allowed to call the model
route:
  enabled: false
timeoutSeconds: 300        # longest request
```

`image` has no default. The right image depends on the OpenShift AI version, and LMCache depends on what the image contains. The README shows how to read the image from the cluster's own vLLM template.

## Behaviour

- **Names:** the ServingRuntime and InferenceService both use the release name. The model is served under that name too.
- **Mode:** `serving.kserve.io/deploymentMode: RawDeployment`. Newer KServe calls this `Standard` and still accepts the old value, so the old value covers more versions.
- **S3:** uses `storage.key` and `storage.path`. The secret must carry `opendatahub.io/managed: "true"` and `opendatahub.io/dashboard: "true"`, and the annotation `opendatahub.io/connection-type: s3`; the controller only picks up secrets with both labels.
- **Auth:** annotation `security.opendatahub.io/enable-auth`. The proxy checks that the caller can `get` this InferenceService, so the chart creates `<release>-client` with a Role for exactly that. No long-lived token is stored; callers use `oc create token`.
- **Route:** label `networking.kserve.io/visibility: exposed` on the InferenceService.
- **Timeout** (added during the build): the route and the auth proxy both stop at 30 seconds by default, which would cut off long answers. `timeoutSeconds` sets the predictor timeout and the route annotation.
- **Runtime changes:** a checksum of the runtime settings sits on the predictor, because older KServe versions do not watch the ServingRuntime.
- **Multi-GPU:** `gpu.count` above 1 sets `--tensor-parallel-size`.
- **Updates:** rolling update with `maxSurge: 0`, `maxUnavailable: 1`, so an upgrade never waits for a spare GPU. A single-replica model is briefly down during upgrades.

### GPU type

The user chose to select by product only, with no vendor setting. `gpu.products` becomes a required node affinity, so pods run only on nodes with one of the listed types, for example `NVIDIA-H100-80GB-HBM3`. An empty list means any GPU that provides `gpu.resourceName`. The defaults are for NVIDIA; `resourceName` and `productLabel` can be changed for MIG slices or other GPUs.

### LMCache

When enabled, the chart passes `--kv-transfer-config` with connector `LMCacheConnectorV1`, role `kv_both`, and extra config `lmcache.local_cpu: true` and `lmcache.max_local_cpu_size: <cpuSizeGiB>`.

- **Explicit connector, not vLLM's shorthand.** `--kv-offloading-backend lmcache` runs inside vLLM in v0.21.0, but on vLLM's main branch it needs a separate LMCache server. The explicit connector exists in the main branch as well.
- **Memory is added automatically.** The cache size is per GPU process, so the pod's memory becomes `memoryGiB + cpuSizeGiB x gpu.count`. Without this, the pod could be killed as the cache fills.
- **The image must contain LMCache.** Upstream vLLM makes it an optional build step, and we could not confirm that Red Hat's image includes it. If it is missing, vLLM should fail at startup. The README gives a check command and the install notes repeat the warning.

## Testing

`helm lint` with strict mode, pytest over `helm template` output, and validation of the rendered KServe resources against the OpenDataHub KServe CRD schemas. This proves the manifests are well formed. It does not prove that a model starts; that needs a cluster.

## Sources

Behaviour was read from the `opendatahub-io/odh-model-controller`, `opendatahub-io/kserve` and `vllm-project/vllm` sources. Red Hat's own documentation pages refused automated access, so differences in a specific OpenShift AI release are possible.

## Left to the builder

Template helper names, exact error wording, README layout.
