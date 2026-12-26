# model-serving

A Helm chart that deploys one LLM per release on Red Hat OpenShift AI, using vLLM and KServe.

> Tested by rendering the chart and checking it against the KServe schemas. It has not been run on a cluster yet.

## Before you start

You need OpenShift AI with KServe, the GPU operator, a project, and `helm` and `oc` logged in to the cluster.

**Find the vLLM image your cluster uses.** The chart has no default, because the right image depends on your OpenShift AI version:

```
oc get templates -n redhat-ods-applications -o yaml | grep image: | grep -i vllm
```

This can list several variants. For NVIDIA GPUs, pick the one with `cuda` in its name.

**Find your GPU types**, if you want to choose one:

```
oc get nodes -L nvidia.com/gpu.product
```

## Deploy

Copy a file from [`model-serving/examples`](model-serving/examples), fill in your image and model, then:

```
helm install granite ./model-serving -n my-project -f my-values.yaml
```

The release name becomes the model's name in API calls. After installing, Helm prints how to call the model. To use another name or namespace, set `fullnameOverride` or `namespaceOverride`. With `namespaceOverride`, Helm still keeps its own release record in the `-n` namespace.

To change a deployment, edit the values and run `helm upgrade` with the same arguments. The old pod stops before the new one starts, so no spare GPU is needed, but a model with one replica is briefly unavailable.

Two limits come from KServe itself:

- A new `timeoutSeconds` may not reach a running model that uses token authentication, because KServe can keep the existing auth proxy. Reinstall the release to be sure.
- Very old KServe versions (0.14) ignore the timeout in the auth proxy. After an upgrade they may also restart the model with its previous image or arguments, so check the new pod. If it is out of date, delete the InferenceService and run the upgrade again.

To remove a model, run `helm uninstall granite -n my-project`.

## vLLM arguments

Write them under `args`. They reach vLLM exactly as written, so any flag your vLLM version knows will work:

```yaml
args:
  - --max-model-len=8192
  - --tensor-parallel-size
  - "2"
```

Each line is one argument, so write `--flag=value` on one line or the flag and its value on two. The chart sets only `--port`, `--model` and `--served-model-name`, plus `--kv-transfer-config` when `lmcache.enabled` is on. You can override the last one; leave the other two alone, because the rest of the setup relies on them.

## Model sources

Set exactly one under `model.source`:

| Source | Example |
|---|---|
| OCI image | `oci: registry.example.com/models/granite:1.0` |
| Address | `uri: hf://ibm-granite/granite-3.3-8b-instruct` |
| S3 connection | `s3: {secretName: my-connection, path: models/granite}` |
| PVC | `pvc: {name: models, path: granite}` |

For S3, use a connection created in the OpenShift AI dashboard, or a secret with these labels and this annotation. OpenShift AI ignores secrets without both labels.

```yaml
metadata:
  labels:
    opendatahub.io/dashboard: "true"
    opendatahub.io/managed: "true"
  annotations:
    opendatahub.io/connection-type: s3
```

Its keys are `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_S3_ENDPOINT`, `AWS_S3_BUCKET` and `AWS_DEFAULT_REGION`.

## Choosing the GPU

`gpu.resource` says what to request, and `gpu.count` how many per replica:

```yaml
gpu:
  resource: nvidia.com/gpu   # or nvidia.com/mig-3g.40gb, amd.com/gpu, ...
  count: 1
```

An H100 and an L40S are both `nvidia.com/gpu`. To pick one, select its nodes by label:

```yaml
nodeSelector:
  nvidia.com/gpu.product: NVIDIA-H100-80GB-HBM3
```

To allow several types, use `affinity`. With more than one GPU, also add `--tensor-parallel-size` to `args`.

`resources` and `gpu` are per replica. Two replicas are two full copies of the model and use twice as much.

## LMCache

LMCache keeps KV cache in CPU memory, so repeated prompts can be answered faster. There are two ways to use it:

- **In the model's pod.** Set `lmcache.enabled: true`. vLLM then starts an LMCache server next to itself. `lmcache.size` is in GB per replica; raise the memory request and limit to make room for it.
- **Any other way,** such as a shared LMCache server. Leave `lmcache.enabled` off and pass vLLM's `--kv-transfer-config` in `args`.

**The vLLM image must contain LMCache**, and the first way needs version 0.5.8 or later. LMCache's documentation asks for vLLM 0.20 or later with this setup. Check first:

```
podman run --rm --entrypoint python <image> -c "from importlib.metadata import version; print(version('lmcache'), version('vllm'))"
```

If the first request fails because the GPU is out of memory, lower `--gpu-memory-utilization`: the LMCache server also uses some.

## Caching the model on the nodes

KServe can download a model to the nodes once, so that pods start from the local copy:

```yaml
model:
  source:
    uri: hf://ibm-granite/granite-3.3-8b-instruct
modelCache:
  enabled: true
  size: 20Gi
  nodeGroup: gpu-nodes
```

It needs `model.source.uri` or `oci`, and a cluster admin has to set it up once:

1. Turn on the model cache in OpenShift AI. It is a recent addition, so check that your version has it.
2. Let project admins use it. OpenShift AI's own roles do not appear to include this:

    ```yaml
    apiVersion: rbac.authorization.k8s.io/v1
    kind: ClusterRole
    metadata:
      name: model-cache-users
      labels:
        rbac.authorization.k8s.io/aggregate-to-admin: "true"
    rules:
      - apiGroups: ["serving.kserve.io"]
        resources: ["localmodelnamespacecaches"]
        verbs: ["get", "list", "watch", "create", "update", "patch", "delete"]
    ```

3. Tell users the `nodeGroup` name, from `oc get localmodelnodegroups`.

Without step 2, Helm stops with a "forbidden" error.

- **If the project already has this model cached** in that node group, the chart uses that copy and does not download it again.
- **The pod waits** until the node it runs on has the complete model.
- **For a private model,** set `modelCache.credentials` to a `serviceAccountName`, `storage` or `imagePullSecrets`, as in KServe's `LocalModelNamespaceCache`. The secret must be in the namespace where KServe runs its downloads, not in yours. Ask your admin for its name.
- **If the download fails,** the pod keeps waiting and its log says so. Correct the cache with `oc edit localmodelnamespacecache <name>`, then ask your admin to delete the failed download job so that KServe tries again. The chart does not change a cache that already exists.
- **With `modelCache.enabled: false`,** the model never uses a cache, even if one exists.
- **The downloaded model stays** after `helm uninstall`. To delete it, run `oc get localmodelnamespacecaches -n my-project`, then `oc delete localmodelnamespacecache <name> -n my-project`. KServe refuses while a model uses it.

Tools that render charts without a cluster, such as Argo CD, cannot check for an existing copy.

## Access

**Tokens.** With `auth.enabled`, callers need an OpenShift token. The chart creates the `<name>-client` service account, which may call the model.

To use vLLM's own key instead, turn `auth` off and read the key from a secret. The two cannot be combined, because both use the `Authorization` header:

```yaml
auth:
  enabled: false
env:
  - name: VLLM_API_KEY
    valueFrom:
      secretKeyRef: {name: my-key, key: key}
```

vLLM's documentation warns that its key protects only some paths. Others that run the model, such as `/invocations`, stay open.

**Route.** `route.enabled` exposes the model outside the cluster:

```yaml
route:
  enabled: true
  name: chat
  host: chat.apps.example.com
  labels: {team: search}
  annotations: {}
```

The chart makes this route itself, so the OpenShift AI dashboard may not show the address. Setting `host` can need extra permissions.

## Values

[`values.yaml`](model-serving/values.yaml) lists every setting with its default.

## Upgrading from 0.1.0

The values file changed. Helm rejects the old names, so rename them first:

| 0.1.0 | 0.2.0 |
|---|---|
| `extraArgs`, `extraEnv` | `args`, `env` |
| `gpu.resourceName` | `gpu.resource` |
| `gpu.products`, `gpu.productLabel` | `nodeSelector` or `affinity` |
| `resources.cpu`, `resources.memoryGiB` | `resources.requests`, `resources.limits` |
| `resources.shmGiB: 2` | `shmSize: 2Gi` |
| `lmcache.cpuSizeGiB` (per GPU) | `lmcache.size` (per replica) |
| `auth.createClient` | removed |

Two things used to be automatic: `--tensor-parallel-size` for several GPUs, and extra memory for LMCache. Set both yourself. The external address also changes, because the chart now makes the route.

## Development

```
python -m pytest tests -q
```

The tests need `helm`, `pytest`, `pyyaml` and `jsonschema`.

## License

[Apache 2.0](LICENSE)
