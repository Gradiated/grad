{{- define "grad.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "grad.fullname" -}}
{{- printf "%s-%s" .Release.Name (include "grad.name" .) | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "grad.labels" -}}
app.kubernetes.io/name: {{ include "grad.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | quote }}
{{- end -}}

{{- define "grad.apiServiceAccount" -}}
{{- if .Values.serviceAccount.create -}}
{{- default (printf "%s-api" (include "grad.fullname" .)) .Values.serviceAccount.name -}}
{{- else -}}
{{- default "default" .Values.serviceAccount.name -}}
{{- end -}}
{{- end -}}

{{- define "grad.workerServiceAccount" -}}
{{- if .Values.workerServiceAccount.create -}}
{{- default (printf "%s-worker" (include "grad.fullname" .)) .Values.workerServiceAccount.name -}}
{{- else -}}
{{- default "default" .Values.workerServiceAccount.name -}}
{{- end -}}
{{- end -}}

{{/* GRAD_WORKER_AUTH: workers.auth, one mode or a list tried in order. */}}
{{- define "grad.workerAuthModes" -}}
{{- $auth := .Values.workers.auth | default "kubernetes" -}}
{{- if kindIs "string" $auth }}{{ $auth }}{{ else }}{{ join "," $auth }}{{ end -}}
{{- end -}}

{{/* How the chart's own pools authenticate: kubernetes (service-account tokens) when listed, else static (per-pool keys). */}}
{{- define "grad.workerAuth" -}}
{{- $modes := splitList "," (include "grad.workerAuthModes" .) -}}
{{- if has "kubernetes" $modes }}kubernetes{{ else if has "static" $modes }}static{{ else }}none{{ end -}}
{{- end -}}

{{/* A pool's ServiceAccount in workers.auth=kubernetes: (list ctx poolName) */}}
{{- define "grad.poolServiceAccount" -}}
{{- $ctx := index . 0 -}}
{{- printf "%s-%s-worker" $ctx.Release.Name (index . 1) | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{/* GRAD_WORKER_K8S_SERVICE_ACCOUNTS: each enabled pool's ServiceAccount -> its kinds. */}}
{{- define "grad.workerServiceAccountsJson" -}}
{{- $map := dict -}}
{{- range $name, $w := omit .Values.workers "auth" -}}
{{- if $w.enabled -}}
{{- $_ := set $map (printf "%s/%s" $.Release.Namespace (include "grad.poolServiceAccount" (list $ $name))) $w.kinds -}}
{{- end -}}
{{- end -}}
{{- toJson $map -}}
{{- end -}}

{{/* The PriorityClass of low-priority (training) pools. */}}
{{- define "grad.trainingPriorityClass" -}}
{{- .Values.trainingPriorityClass.name | default (printf "%s-training-low" .Release.Name) -}}
{{- end -}}

{{/* The Secret every pod reads: the chart's own (secrets.create) or secrets.existingSecret. */}}
{{- define "grad.secretName" -}}
{{- if .Values.secrets.create -}}
{{- include "grad.fullname" . -}}
{{- else -}}
{{- .Values.secrets.existingSecret -}}
{{- end -}}
{{- end -}}

{{/* The Secret key holding a worker pool's API key: (list ctx poolName pool) */}}
{{- define "grad.workerKeyName" -}}
{{- $ctx := index . 0 -}}
{{- $w := index . 2 -}}
{{- if $w.apiKeySecretKey -}}
{{- $w.apiKeySecretKey -}}
{{- else if $ctx.Values.secrets.create -}}
{{- printf "worker-%s-api-key" (index . 1) -}}
{{- else -}}
{{- $ctx.Values.workerDefaults.apiKeySecretKey -}}
{{- end -}}
{{- end -}}

{{/* An env var from the chart Secret: (list ctx NAME key optional) */}}
{{- define "grad.secretEnv" -}}
{{- $ctx := index . 0 -}}
- name: {{ index . 1 }}
  valueFrom:
    secretKeyRef:
      name: {{ include "grad.secretName" $ctx }}
      key: {{ index . 2 }}
      {{- if index . 3 }}
      optional: true
      {{- end }}
{{- end -}}

{{/* Pod security shared by every grad pod: (list uid) */}}
{{- define "grad.podSecurity" -}}
runAsNonRoot: true
runAsUser: {{ index . 0 }}
runAsGroup: {{ index . 0 }}
fsGroup: {{ index . 0 }}
seccompProfile:
  type: RuntimeDefault
{{- end -}}

{{- define "grad.containerSecurity" -}}
allowPrivilegeEscalation: false
readOnlyRootFilesystem: true
capabilities:
  drop: ["ALL"]
{{- end -}}

{{/* Fails the render on values that cannot work (values.schema.json checks keys and types). */}}
{{- define "grad.validate" -}}
{{- if and .Values.migrations.activeDeadlineSeconds (not .Values.migrations.enabled) -}}
{{- fail "migrations.activeDeadlineSeconds requires migrations.enabled=true" -}}
{{- end -}}
{{- if and .Values.migrations.databaseSecretName (not .Values.migrations.enabled) -}}
{{- fail "migrations.databaseSecretName requires migrations.enabled=true. With the hook disabled the API migrates at boot using its own database URL." -}}
{{- end -}}
{{- if and .Values.evals.workerImageTag (ne (default "" .Values.evals.workerImageTagChartVersion) .Chart.Version) -}}
{{- fail (printf "evals.workerImageTag requires evals.workerImageTagChartVersion to match chart %s. Clear both settings or review worker compatibility before renewing the pin." .Chart.Version) -}}
{{- end -}}
{{- if not .Values.storage.s3Bucket -}}
{{- fail "storage.s3Bucket is required: grad-server replicas and workers share artifacts through S3-compatible storage (set storage.s3Endpoint for SeaweedFS, MinIO or R2)." -}}
{{- end -}}
{{- if and (eq .Values.api.authMode "none") (or .Values.ingress.enabled (ne .Values.api.service.type "ClusterIP")) -}}
{{- fail "api.authMode=none cannot be used with ingress.enabled=true or a non-ClusterIP api.service.type; set api.authMode=api_key (or cloud)." -}}
{{- end -}}
{{- if and (not .Values.secrets.create) (not .Values.secrets.existingSecret) -}}
{{- fail "secrets.existingSecret is required with secrets.create=false: a Secret with at least a database-url key." -}}
{{- end -}}
{{- with .Values.database.caBundle -}}
{{- if and .pem .configMap.name -}}
{{- fail "database.caBundle: set configMap.name or pem, not both." -}}
{{- end -}}
{{- end -}}
{{- with .Values.redis -}}
{{- if and .url .existingSecret -}}
{{- fail "redis: set url or existingSecret, not both." -}}
{{- end -}}
{{- end -}}
{{- if .Values.keda.enabled -}}
{{- if not .Values.metrics.enabled -}}
{{- fail "keda.enabled needs metrics.enabled: KEDA reads the queue depth grad-server exports." -}}
{{- end -}}
{{- if and (eq .Values.keda.trigger "prometheus") (not .Values.keda.prometheus.serverAddress) -}}
{{- fail "keda.trigger=prometheus needs keda.prometheus.serverAddress (or set keda.trigger=metrics-api to poll grad-server directly)." -}}
{{- end -}}
{{- end -}}
{{- if and (or .Values.metrics.serviceMonitor.enabled .Values.metrics.prometheusRule.enabled) (not .Values.metrics.enabled) -}}
{{- fail "metrics.serviceMonitor and metrics.prometheusRule need metrics.enabled." -}}
{{- end -}}
{{- $modes := splitList "," (include "grad.workerAuthModes" .) -}}
{{- if and (has "lease" $modes) (eq (int .Values.api.internalPort) 0) -}}
{{- fail "workers.auth with lease needs api.internalPort: orchestrators mint lease tokens on the internal listener (Gradiated Cloud uses 8788)." -}}
{{- end -}}
{{- if and (has "lease" $modes) .Values.secrets.create (not .Values.secrets.orchestratorKeysJson) -}}
{{- fail "workers.auth with lease needs secrets.orchestratorKeysJson: who may mint lease tokens, e.g. [{\"label\": \"gpu-fleet\", \"sha256\": \"<hex>\", \"kinds\": [\"train\"]}]." -}}
{{- end -}}
{{- range $name, $w := omit .Values.workers "auth" -}}
{{- if $w.enabled -}}
{{- if eq (include "grad.workerAuth" $) "none" -}}
{{- fail (printf "workers.%s: the chart's pools authenticate with kubernetes or static; add one to workers.auth, or disable the pool (lease is for hosts outside the cluster)." $name) -}}
{{- end -}}
{{- if and (has "eval" $w.kinds) (gt (int $w.gpuCount) 0) -}}
{{- fail (printf "workers.%s: eval jobs run on CPU workers (they only call the inference endpoint); move kind eval to a pool with gpuCount 0, such as import." $name) -}}
{{- end -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{/* Import workers also claim dataset jobs. Syncs are imports with a separate queue label. */}}
{{- define "grad.poolMetricKinds" -}}
{{- $kinds := . -}}
{{- if has "import" . -}}
{{- $kinds = concat $kinds (list "sync" "dataset") -}}
{{- end -}}
{{- join "|" $kinds -}}
{{- end -}}

{{/* KEDA prometheus trigger: open (claimable or leased) jobs of a pool's kinds,
     (list ctx kinds). Every replica reports the same numbers, hence max over pods. */}}
{{- define "grad.openJobsPromQL" -}}
{{- $ctx := index . 0 -}}
max(sum by (pod) (grad_jobs_open{ {{- include "grad.metricsSelector" $ctx }}, kind=~"{{ include "grad.poolMetricKinds" (index . 1) }}"})) or vector(0)
{{- end -}}

{{/* PromQL label matchers for this release's grad-server series (as a ServiceMonitor scrapes them). */}}
{{- define "grad.metricsSelector" -}}
{{- .Values.keda.prometheus.selector | default (printf "namespace=%q, service=%q" .Release.Namespace (printf "%s-api" (include "grad.fullname" .))) -}}
{{- end -}}

{{/* KEDA metrics-api trigger: grad-server's queue depth for a pool's kinds, (list ctx kinds). */}}
{{- define "grad.queueDepthUrl" -}}
{{- $ctx := index . 0 -}}
http://{{ include "grad.fullname" $ctx }}-api.{{ $ctx.Release.Namespace }}.svc:{{ $ctx.Values.metrics.port }}/metrics/queue?kinds={{ join "," (index . 1) }}
{{- end -}}

{{/* The ConfigMap holding the Postgres CA bundle (database.caBundle), or "". */}}
{{- define "grad.postgresCa" -}}
{{- with .Values.database.caBundle -}}
{{- if .pem -}}
{{- printf "%s-postgres-ca" (include "grad.fullname" $) -}}
{{- else -}}
{{- .configMap.name -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{/* The ConfigMap key holding the bundle. */}}
{{- define "grad.postgresCaKey" -}}
{{- if .Values.database.caBundle.pem -}}
ca.pem
{{- else -}}
{{- .Values.database.caBundle.configMap.key | default "ca.pem" -}}
{{- end -}}
{{- end -}}

{{/* Omit explicit null port fields without changing the caller's values. */}}
{{- define "grad.egressRules" -}}
{{- $rules := deepCopy . -}}
{{- range $rule := $rules -}}
  {{- range $port := $rule.ports -}}
    {{- range $key, $value := $port -}}
      {{- if eq $value nil }}{{ $_ := unset $port $key }}{{ end -}}
    {{- end -}}
    {{- if and (hasKey $port "endPort") (lt (int $port.endPort) (int $port.port)) -}}
      {{- fail "networkPolicy egress endPort must be greater than or equal to port" -}}
    {{- end -}}
  {{- end -}}
{{- end -}}
{{- toYaml $rules -}}
{{- end -}}
