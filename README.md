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

The release name becomes the model's name, both in the dashboard and in API calls. After installing, Helm prints how to call the model.

To change a deployment, edit the values and run `helm upgrade` with the same arguments. The old pod stops before the new one starts, so no spare GPU is needed, but a model with one replica is briefly unavailable.

Two limits come from KServe itself:

- A new `timeoutSeconds` may not reach a running model that uses token authentication, because KServe can keep the existing auth proxy. Reinstall the release to be sure.
- Very old KServe versions (0.14) ignore the timeout in the auth proxy. After an upgrade they may also restart the model with its previous image or arguments, so check the new pod. If it is out of date, delete the InferenceService and run the upgrade again.

To remove a model, run `helm uninstall granite -n my-project`.

## Model sources

Set exactly one under `model.source`:

| Source | Example |
|---|---|
| OCI image | `oci: registry.example.com/models/granite:1.0` |
| S3 | `s3: {secretName: my-connection, path: models/granite}` |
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

## Choosing the GPU type

```yaml
gpu:
  products: [NVIDIA-H100-80GB-HBM3, NVIDIA-L40S]
  count: 1
```

The model runs only on nodes with one of the listed GPUs. If none is free, the pod stays pending. Leave the list empty to accept any GPU. For a MIG slice, set `gpu.resourceName`, for example `nvidia.com/mig-3g.40gb`.

## LMCache

LMCache moves KV cache from GPU memory to CPU memory, so repeated prompts can be answered faster.

```yaml
lmcache:
  enabled: true
  cpuSizeGiB: 20
```

`cpuSizeGiB` is per GPU. The chart adds it to the pod's memory, so a pod with 2 GPUs and the default 24 GiB asks for 24 + 2 x 20 = 64 GiB.

**The vLLM image must contain LMCache.** Not every image does. Check first:

```
podman run --rm --entrypoint python <image> -c "import lmcache"
```

If that prints an error, use an image that includes LMCache.

## Values

| Value | Default | Meaning |
|---|---|---|
| `image` | none, required | vLLM image |
| `model.source` | none, required | `oci`, `s3` or `pvc` |
| `displayName` | release name | Name in the dashboard |
| `imagePullSecrets` | `[]` | Names of existing pull secrets |
| `replicas` | `1` | Number of copies |
| `gpu.products` | `[]` | Allowed GPU types |
| `gpu.count` | `1` | GPUs per replica; above 1 the model is split across them |
| `gpu.resourceName` | `nvidia.com/gpu` | GPU resource to request |
| `gpu.productLabel` | `nvidia.com/gpu.product` | Node label that holds the GPU type |
| `resources.cpu` | `4` | CPU per replica |
| `resources.memoryGiB` | `24` | Memory per replica, without LMCache |
| `resources.shmGiB` | `2` | Shared memory, part of `memoryGiB` |
| `lmcache.enabled` | `false` | Offload KV cache to CPU memory |
| `lmcache.cpuSizeGiB` | `20` | Cache size per GPU |
| `auth.enabled` | `true` | Require a token |
| `auth.createClient` | `true` | Create the `<release>-client` service account, which may call the model |
| `route.enabled` | `false` | Expose the model outside the cluster |
| `timeoutSeconds` | `300` | Longest request, in seconds |
| `tolerations`, `nodeSelector` | empty | Extra scheduling rules |
| `extraArgs` | `[]` | More vLLM arguments, such as `--max-model-len=8192` |
| `extraEnv` | `[]` | More environment variables |

## Development

```
python -m pytest tests -q
```

The tests need `helm`, `pytest`, `pyyaml` and `jsonschema`.

## License

[Apache 2.0](LICENSE)
