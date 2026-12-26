{{- define "model-serving.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride -}}
{{- else if .Values.nameOverride -}}
{{- printf "%s-%s" .Release.Name .Values.nameOverride -}}
{{- else -}}
{{- .Release.Name -}}
{{- end -}}
{{- end }}

{{- define "model-serving.namespace" -}}
{{- .Values.namespaceOverride | default .Release.Namespace -}}
{{- end }}

{{- define "model-serving.routeName" -}}
{{- .Values.route.name | default (printf "%s-route" (include "model-serving.fullname" .)) -}}
{{- end }}

{{- define "model-serving.labels" -}}
app.kubernetes.io/name: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version }}
opendatahub.io/dashboard: "true"
{{- end }}

{{/* The port callers use: the auth proxy's, or vLLM's own. */}}
{{- define "model-serving.port" -}}
{{- ternary "8443" "8080" .Values.auth.enabled -}}
{{- end }}

{{/* The model's address, for the sources that have one. */}}
{{- define "model-serving.uri" -}}
{{- with .Values.model.source -}}
{{- if .uri -}}{{- .uri -}}{{- else if .oci -}}{{- printf "oci://%s" .oci -}}{{- end -}}
{{- end -}}
{{- end }}

{{/* Arguments the chart sets, as a YAML list. */}}
{{- define "model-serving.args" -}}
{{- $args := list "--port=8080" "--model=/mnt/models" (printf "--served-model-name=%s" (include "model-serving.fullname" .)) -}}
{{- if .Values.lmcache.enabled -}}
{{- /* LMCache's own HTTP port defaults to 8080, which vLLM uses. */ -}}
{{- $server := printf "--l1-size-gb %d --eviction-policy LRU --http-port 6556" (int .Values.lmcache.size) -}}
{{- $config := dict
      "kv_connector" "LMCacheMPConnector"
      "kv_connector_module_path" "lmcache.integration.vllm.lmcache_mp_connector"
      "kv_role" "kv_both"
      "kv_connector_extra_config" (dict "lmcache.mp.autostart" true "lmcache.mp.autostart.server_args" $server) -}}
{{- $args = append $args (printf "--kv-transfer-config=%s" (toJson $config)) -}}
{{- end -}}
{{- toYaml $args -}}
{{- end }}

{{/* The user's arguments, as a YAML list. Kubernetes only accepts text, so numbers are written out. */}}
{{- define "model-serving.userArgs" -}}
{{- $args := list -}}
{{- range .Values.args -}}
{{- if and (kindIs "float64" .) (eq (floor .) .) -}}
{{- $args = append $args (printf "%.0f" .) -}}
{{- else -}}
{{- $args = append $args (toString .) -}}
{{- end -}}
{{- end -}}
{{- toYaml $args -}}
{{- end }}

{{/* KServe runs the container through a Go template. Escape text so that it arrives unchanged. */}}
{{- define "model-serving.escape" -}}
{{- . | replace "{{" "{{`{{`}}" -}}
{{- end }}

{{/* Changes when the runtime does. Older KServe versions do not watch the
ServingRuntime, so the InferenceService has to change as well. */}}
{{- define "model-serving.runtimeChecksum" -}}
{{- list .Values.image (include "model-serving.args" .) .Values.shmSize | toJson | sha256sum -}}
{{- end }}

{{/* Checks that values.schema.json cannot express. */}}
{{- define "model-serving.validate" -}}
{{- $name := include "model-serving.fullname" . -}}
{{- if or (gt (len $name) 53) (not (regexMatch "^[a-z]([-a-z0-9]*[a-z0-9])?$" $name)) -}}
{{- fail (printf "name %q: KServe needs at most 53 lowercase letters, digits and dashes; it starts with a letter and has no dots" $name) -}}
{{- end -}}
{{- if and .Values.route.enabled (eq (include "model-serving.routeName" .) $name) -}}
{{- fail (printf "route.name: %q is the model's own name, which OpenShift AI reserves for its route; choose another" $name) -}}
{{- end -}}
{{- if and .Values.modelCache.enabled (not (include "model-serving.uri" .)) -}}
{{- fail "modelCache: needs model.source.uri or model.source.oci" -}}
{{- end -}}
{{- end }}
