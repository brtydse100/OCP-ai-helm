"""Wait until this pod's node has the whole model."""
import json
import os
import ssl
import sys
import time
import urllib.request

node, namespace, cache = (os.environ.get(k, "") for k in ("NODE", "NAMESPACE", "CACHE"))
if not cache:
    sys.exit("KServe did not use a cache for this model. Is the model cache turned on in this cluster?")

secrets = "/var/run/secrets/kubernetes.io/serviceaccount"
host, port = os.environ["KUBERNETES_SERVICE_HOST"], os.environ["KUBERNETES_SERVICE_PORT"]
host = f"[{host}]" if ":" in host else host
url = (f"https://{host}:{port}/apis/serving.kserve.io/v1alpha1"
       f"/namespaces/{namespace}/localmodelnamespacecaches/{cache}")
context = ssl.create_default_context(cafile=f"{secrets}/ca.crt")

last = None
while True:
    try:
        with open(f"{secrets}/token") as f:
            request = urllib.request.Request(url, headers={"Authorization": f"Bearer {f.read()}"})
        with urllib.request.urlopen(request, context=context, timeout=10) as response:
            found = json.load(response)
        if found["spec"].get("pvcRef"):
            print(f"Model cache {cache} is on a shared volume, not on the nodes.", flush=True)
            break  # KServe only uses these once they are complete.
        status = found.get("status", {}).get("nodeStatus", {}).get(node, "not started")
    except OSError as error:
        status = f"unknown ({error})"
    if status != last:
        print(f"Model cache {cache} on node {node}: {status}", flush=True)
        if status == "NodeDownloadError":
            print("The download failed. Check modelCache.credentials and the model's address; "
                  "the README explains how to retry.", flush=True)
        last = status
    if status == "NodeDownloaded":
        break
    time.sleep(10)
