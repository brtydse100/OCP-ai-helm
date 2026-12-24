{{- define "model-serving.labels" -}}
app.kubernetes.io/name: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version }}
opendatahub.io/dashboard: "true"
{{- end }}

{{/* vLLM arguments, as a YAML list. */}}
{{- define "model-serving.args" -}}
{{- $gpus := int .Values.gpu.count -}}
{{- $args := list "--port=8080" "--model=/mnt/models" (printf "--served-model-name=%s" .Release.Name) -}}
{{- if gt $gpus 1 -}}
{{- $args = append $args (printf "--tensor-parallel-size=%d" $gpus) -}}
{{- end -}}
{{- toYaml (concat $args .Values.extraArgs) -}}
{{- end }}

{{/* Memory for the vLLM container, in GiB. */}}
{{- define "model-serving.memoryGiB" -}}
{{- int .Values.resources.memoryGiB -}}
{{- end }}

{{/* Checks that values.schema.json cannot express. */}}
{{- define "model-serving.validate" -}}
{{- if contains "." .Release.Name -}}
{{- fail (printf "release name %q contains a dot; KServe needs a name without dots" .Release.Name) -}}
{{- end -}}
{{- $managed := list "--port" "--model" "--served-model-name" "--tensor-parallel-size" "--kv-transfer-config" "--kv-offloading-backend" "--kv-offloading-size" -}}
{{- range .Values.extraArgs -}}
{{- $flag := first (splitList "=" .) -}}
{{- if has $flag $managed -}}
{{- fail (printf "extraArgs: %s is set by the chart; remove it" $flag) -}}
{{- end -}}
{{- end -}}
{{- end }}
