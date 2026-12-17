#!/usr/bin/env bash
# Install the grad chart on a throwaway kind cluster and exercise it:
# readiness, migration Job deadlines for a missing Secret and missing key,
# successful migrations, worker auth by service-account token
# (workers.auth=kubernetes), a run claimed by a `train` worker while both
# API pods are force-deleted, `helm upgrade` under traffic (no request may fail
# while the API pods roll) and `helm uninstall`.
#
#   scripts/install-k8s-tools bin && PATH=$PWD/bin:$PATH tests/helm/smoke.sh
#
# GRAD_KIND_CLUSTER (default grad-kind) names the cluster; its node is capped at
# GRAD_KIND_MEMORY (default 3g). GRAD_SERVER_IMAGE / GRAD_TRAINER_IMAGE reuse
# images that are already built (else server/api and the trainer's cpu target
# are built here). KEEP=1 leaves the cluster up.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
CLUSTER=${GRAD_KIND_CLUSTER:-grad-kind}
NODE_IMAGE=kindest/node:v1.37.0@sha256:a1ed56cfb0e7b93589bdf97c8cd566405a265939e3620fc4f5de89adff580ae5
NS=grad
RELEASE=grad
CHART="$ROOT/server/helm/grad"
export KUBECONFIG="${TMPDIR:-/tmp}/kubeconfig-$CLUSTER"

step() { printf '\n== %s\n' "$*"; }
cleanup() {
  status=$?
  if [ "$status" -ne 0 ]; then
    kubectl -n "$NS" get pods -o wide >&2 || true
    kubectl -n "$NS" logs -l app.kubernetes.io/instance=$RELEASE --all-containers --tail 50 --prefix >&2 || true
  fi
  if [ "${KEEP:-0}" != 1 ]; then
    kind delete cluster --name "$CLUSTER" >/dev/null 2>&1 || true
    rm -f "$KUBECONFIG"
  fi
  exit "$status"
}
trap cleanup EXIT

step "images"
if [ -n "${GRAD_SERVER_IMAGE:-}" ]; then docker tag "$GRAD_SERVER_IMAGE" grad-server:dev
else docker build -q -f "$ROOT/server/api/Dockerfile" -t grad-server:dev "$ROOT"; fi
if [ -n "${GRAD_TRAINER_IMAGE:-}" ]; then docker tag "$GRAD_TRAINER_IMAGE" grad-trainer:dev
else docker build -q --target cpu -t grad-trainer:dev "$ROOT/server/trainer"; fi

step "kind cluster $CLUSTER"
kind create cluster --name "$CLUSTER" --image "$NODE_IMAGE" --wait 120s
docker update --memory "${GRAD_KIND_MEMORY:-3g}" --memory-swap "${GRAD_KIND_MEMORY:-3g}" "$CLUSTER-control-plane" >/dev/null
kind load docker-image --name "$CLUSTER" grad-server:dev grad-trainer:dev

step "fixtures: Postgres (TLS only, a throwaway CA) and SeaweedFS with its bucket (no grad Secret: the chart creates it)"
kubectl create namespace "$NS"
TLS=$(mktemp -d)
ec=(-newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes)
openssl req -x509 "${ec[@]}" -days 1 -subj /CN=grad-kind-ca -addext basicConstraints=critical,CA:TRUE \
  -addext keyUsage=critical,keyCertSign,cRLSign -keyout "$TLS/ca.key" -out "$TLS/ca.pem" 2>/dev/null
openssl req "${ec[@]}" -subj /CN=postgres -keyout "$TLS/tls.key" -out "$TLS/tls.csr" 2>/dev/null
printf 'subjectAltName=DNS:postgres,DNS:postgres.%s.svc,DNS:postgres.%s.svc.cluster.local\n' "$NS" "$NS" > "$TLS/san.ext"
openssl x509 -req -in "$TLS/tls.csr" -CA "$TLS/ca.pem" -CAkey "$TLS/ca.key" -CAcreateserial -days 1 \
  -extfile "$TLS/san.ext" -out "$TLS/tls.crt" 2>/dev/null
kubectl -n "$NS" create secret tls postgres-tls --cert "$TLS/tls.crt" --key "$TLS/tls.key" >/dev/null
# database.caBundle.configMap in kind-values.yaml.
kubectl -n "$NS" create configmap postgres-ca --from-file=ca.pem="$TLS/ca.pem" >/dev/null
rm -rf "$TLS"
kubectl -n "$NS" apply -f "$ROOT/tests/helm/fixtures.yaml"
kubectl -n "$NS" rollout status deploy/postgres deploy/seaweedfs deploy/valkey --timeout 180s

step "migration deadline with a missing Secret or key"
kubectl -n "$NS" create secret generic missing-key
for fixture in missing-secret missing-key; do
  helm template "$fixture" "$CHART" -n "$NS" -f "$CHART/ci/kind-values.yaml" \
    --set "migrations.databaseSecretName=$fixture,migrations.activeDeadlineSeconds=90" \
    --show-only templates/migrations-job.yaml | kubectl -n "$NS" create -f -
  # Wait on the named Job until its controller has created an active Pod.
  # Observe this fixture before starting the next fixture's deadline.
  job="$fixture-grad-migrate"
  kubectl -n "$NS" wait --for=jsonpath='{.status.active}'=1 "job/$job" --timeout=25s
  pod=$(kubectl -n "$NS" get pods -l "job-name=$job" -o name)
  [[ $pod == pod/* && $pod != *$'\n'* ]] || { echo "FAIL: expected one Pod for $job, got '$pod'" >&2; exit 1; }
  kubectl -n "$NS" wait --for=jsonpath='{.status.containerStatuses[0].state.waiting.reason}'=CreateContainerConfigError \
    "$pod" --timeout=40s
done
for fixture in missing-secret missing-key; do
  job="$fixture-grad-migrate"
  kubectl -n "$NS" wait --for=condition=Failed "job/$job" --timeout=150s
  reason=$(kubectl -n "$NS" get "job/$job" -o jsonpath='{.status.conditions[?(@.type=="Failed")].reason}')
  [ "$reason" = DeadlineExceeded ] || { echo "FAIL: $job failed with '$reason'" >&2; exit 1; }
done
kubectl -n "$NS" delete job/missing-secret-grad-migrate job/missing-key-grad-migrate secret/missing-key --timeout=60s

step "helm install"
helm install "$RELEASE" "$CHART" -n "$NS" -f "$CHART/ci/kind-values.yaml" --wait --timeout 6m
SECRET="$RELEASE-grad"
secret_key() { kubectl -n "$NS" get secret "$SECRET" -o jsonpath="{.data.$1}" | base64 -d; }
ADMIN_KEY=$(secret_key admin-api-key)
[[ "$ADMIN_KEY" == grad_* ]] || { echo "FAIL: the chart did not generate an admin key" >&2; exit 1; }
[ "$(printf '%s' "$ADMIN_KEY" | sha256sum | cut -d' ' -f1)" = "$(secret_key admin-api-key-hash)" ]
[ "$(secret_key secrets-key | base64 -d | wc -c)" -eq 32 ] || { echo "FAIL: secrets-key is not 32 bytes" >&2; exit 1; }
# workers.auth=kubernetes (the default): no worker keys; each pool runs as its
# own ServiceAccount and grad-server may only create TokenReviews.
if kubectl -n "$NS" get secret "$SECRET" -o jsonpath='{.data}' | grep -q trainer-keys-json; then
  echo "FAIL: workers.auth=kubernetes generated static worker keys" >&2; exit 1
fi
API_SA="system:serviceaccount:$NS:$RELEASE-grad-api"
[ "$(kubectl auth can-i create tokenreviews.authentication.k8s.io --as "$API_SA")" = yes ]
for verb in "get secrets" "list pods" "create serviceaccounts/token" "create subjectaccessreviews.authorization.k8s.io"; do
  # shellcheck disable=SC2086
  [ "$(kubectl -n "$NS" auth can-i $verb --as "$API_SA" || true)" = no ] || { echo "FAIL: grad-server may $verb" >&2; exit 1; }
done
for pool in train import; do
  sa=$(kubectl -n "$NS" get deploy "$RELEASE-grad-worker-$pool" -o jsonpath='{.spec.template.spec.serviceAccountName}')
  [ "$sa" = "$RELEASE-$pool-worker" ] || { echo "FAIL: the $pool pool runs as '$sa'" >&2; exit 1; }
done
# Training runs below default priority and never preempts.
[ "$(kubectl -n "$NS" get deploy "$RELEASE-grad-worker-train" -o jsonpath='{.spec.template.spec.priorityClassName}')" = "$RELEASE-training-low" ]
[ -z "$(kubectl -n "$NS" get deploy "$RELEASE-grad-worker-import" -o jsonpath='{.spec.template.spec.priorityClassName}')" ]
[ "$(kubectl get priorityclass "$RELEASE-training-low" -o jsonpath='{.value} {.preemptionPolicy}')" = "-10 Never" ]
echo "ok: service accounts, TokenReview-only RBAC and the training PriorityClass"
# Postgres takes TLS only, so the migrations Job and the API pods above connected
# with verify-full against database.caBundle. Without the bundle, or under a name
# the certificate lacks, the same connection must fail.
DB_URL=$(secret_key database-url)
kubectl -n "$NS" exec deploy/"$RELEASE-grad-api" -- grad-server migrate >/dev/null
migrate_fails() {
  local out
  if out=$(kubectl -n "$NS" exec deploy/"$RELEASE-grad-api" -- env "$@" grad-server migrate 2>&1); then
    echo "FAIL: migrate accepted an untrusted connection" >&2; exit 1
  fi
  grep -q "PostgreSQL connection unavailable" <<<"$out" || { echo "FAIL: unexpected migration error" >&2; exit 1; }
}
migrate_fails -u PGSSLROOTCERT
migrate_fails DATABASE_URL="${DB_URL/@postgres:/@postgres-alias:}"
echo "ok: Postgres verify-full (database.caBundle): no bundle and a wrong hostname are refused"
# workers.auth=static still renders one key per pool, scoped to its kinds.
helm template "$RELEASE" "$CHART" -n "$NS" -f "$CHART/ci/kind-values.yaml" --set workers.auth=static \
  | grep -q 'name: TRAINER_KEYS_JSON' || { echo "FAIL: workers.auth=static renders no TRAINER_KEYS_JSON" >&2; exit 1; }
GENERATED=$(kubectl -n "$NS" get secret "$SECRET" -o jsonpath='{.data}')
# KEDA's metrics-api trigger (keda.trigger=metrics-api) reads each pool's queue
# depth from grad-server's metrics port; the prometheus trigger reads
# grad_jobs_open from /metrics. Both must answer from inside the cluster.
helm template "$RELEASE" "$CHART" -n "$NS" -f "$CHART/ci/kind-values.yaml" --set keda.enabled=true --set keda.trigger=metrics-api \
  | python3 -c 'import json,re,sys; [print(json.loads(u)) for u in re.findall(r"^ +url: (\".*\")$", sys.stdin.read(), re.M)]' \
  | while read -r url; do
      body=$(kubectl -n "$NS" exec deploy/"$RELEASE-grad-api" -- python3 -c 'import sys, urllib.request; print(urllib.request.urlopen(sys.argv[1], timeout=10).read().decode())' "$url")
      python3 -c 'import json,sys; d=json.loads(sys.argv[1]); assert isinstance(d["open"], int), d' "$body" \
        || { echo "FAIL: KEDA metrics-api $url answered '$body'" >&2; exit 1; }
      echo "ok: KEDA metrics-api $url -> $body"
    done
kubectl -n "$NS" exec deploy/"$RELEASE-grad-api" -- python3 -c \
  'import re, urllib.request; data = urllib.request.urlopen("http://127.0.0.1:9464/metrics", timeout=10).read(); assert re.search(rb"^grad_jobs_open\{kind=\"train\"\} \d+", data, re.M)' \
  || { echo "FAIL: /metrics has no grad_jobs_open series" >&2; exit 1; }
echo "ok: /metrics exports grad_jobs_open"
python3 "$ROOT/tests/helm/smoke.py" --namespace "$NS" --release "$RELEASE" --admin-key "$ADMIN_KEY"

step "helm upgrade under traffic: no request fails while the API pods roll"
# From the import worker (the NetworkPolicy lets workers in), no retries.
TRAFFIC=(kubectl -n "$NS" exec -i deploy/"$RELEASE-grad-worker-import" -c grad-trainer --)
"${TRAFFIC[@]}" rm -f /tmp/traffic-stop
"${TRAFFIC[@]}" python - "http://$RELEASE-grad-api:8787" "$ADMIN_KEY" /tmp/traffic-stop < "$ROOT/tests/helm/traffic.py" > "${TMPDIR:-/tmp}/grad-traffic.out" &
TRAFFIC_PID=$!
sleep 5
helm upgrade "$RELEASE" "$CHART" -n "$NS" -f "$CHART/ci/kind-values.yaml" \
  --set api.env.MAX_ATTEMPTS=5,migrations.activeDeadlineSeconds=300 --wait --timeout 6m
sleep 15  # the last old pod drains (5 s) and closes after --wait returns
"${TRAFFIC[@]}" touch /tmp/traffic-stop
wait "$TRAFFIC_PID" || { echo "FAIL: requests failed during the rolling upgrade: $(cat "${TMPDIR:-/tmp}/grad-traffic.out")" >&2; exit 1; }
echo "ok: rolling upgrade under traffic: $(cat "${TMPDIR:-/tmp}/grad-traffic.out")"
kubectl -n "$NS" get deploy "$RELEASE-grad-api" -o jsonpath='{.spec.template.spec.containers[0].env}' | grep -q MAX_ATTEMPTS
kubectl -n "$NS" rollout status deploy/"$RELEASE-grad-api" --timeout 180s
test "$(helm -n "$NS" history "$RELEASE" -o json | python3 -c 'import json,sys; print(json.load(sys.stdin)[-1]["status"])')" = deployed
[ "$(kubectl -n "$NS" get secret "$SECRET" -o jsonpath='{.data}')" = "$GENERATED" ] || { echo "FAIL: helm upgrade changed the generated keys" >&2; exit 1; }

step "helm uninstall"
helm uninstall "$RELEASE" -n "$NS" --wait --timeout 3m
# Workers drain on SIGTERM (terminationGracePeriodSeconds) before their pods go.
kubectl -n "$NS" wait --for=delete pod -l app.kubernetes.io/instance=$RELEASE --timeout 120s
left=$(kubectl -n "$NS" get all,serviceaccount,pdb,job,networkpolicy -l app.kubernetes.io/instance=$RELEASE -o name)
left+=$(kubectl get clusterrole,clusterrolebinding,priorityclass -l app.kubernetes.io/instance=$RELEASE -o name)
[ -z "$left" ] || { echo "FAIL: left behind: $left" >&2; exit 1; }
# The Secret outlives the release, so a reinstall keeps its keys and workspace secrets.
kubectl -n "$NS" get secret "$SECRET" >/dev/null
echo "helm smoke test passed"
