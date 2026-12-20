#!/usr/bin/env bash
set -euo pipefail
: "${NAMESPACE:?}" "${BACKEND_IMAGE:?}" "${FRONTEND_IMAGE:?}" "${SCORING_API_KEY:?}" "${SCORING_HOST:?}"
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
cp k8s/{app.yaml,kustomization.yaml} "$work/"
(cd "$work"; kustomize edit set image "scoring-backend=$BACKEND_IMAGE" "scoring-frontend=$FRONTEND_IMAGE"; sed -i "s/scoring.example.invalid/$SCORING_HOST/" app.yaml)
if [[ -n "${TLS_SECRET:-}" ]]; then
  cat > "$work/tls-patch.yaml" <<YAML
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata: {name: scoring}
spec:
  tls:
    - hosts: [$SCORING_HOST]
      secretName: $TLS_SECRET
YAML
  (cd "$work"; kustomize edit add patch --path tls-patch.yaml)
elif [[ "$NAMESPACE" == production ]]; then
  echo 'TLS_SECRET required for production' >&2; exit 1
fi
kubectl create namespace "$NAMESPACE" --dry-run=client -o yaml | kubectl apply -f -
kubectl -n "$NAMESPACE" create secret generic scoring-secret --from-literal=SCORING_API_KEY="$SCORING_API_KEY" --dry-run=client -o yaml | kubectl apply -f -
rollback(){ for d in backend frontend; do kubectl -n "$NAMESPACE" rollout undo deployment/$d || true; done; }
trap 'rollback' ERR
kubectl -n "$NAMESPACE" apply -k "$work"
for d in backend frontend; do kubectl -n "$NAMESPACE" rollout status deployment/$d --timeout=300s; done
kubectl -n "$NAMESPACE" port-forward svc/backend 18000:8000 > "$work/pf.log" 2>&1 & pf=$!
trap 'kill "$pf" 2>/dev/null || true; rm -rf "$work"' EXIT
curl --retry 8 --retry-connrefused --retry-delay 2 -fsS http://127.0.0.1:18000/health/ready
curl -fsS -H "X-API-Key: $SCORING_API_KEY" -H 'Content-Type: application/json' --data @client_example.json http://127.0.0.1:18000/predict
