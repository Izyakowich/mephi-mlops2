#!/usr/bin/env bash
set -euo pipefail
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts --force-update
helm repo add grafana https://grafana.github.io/helm-charts --force-update
helm repo update
helm upgrade --install monitoring prometheus-community/kube-prometheus-stack -n monitoring --create-namespace --version 65.8.1 -f monitoring/prometheus-values.yaml --wait --timeout 15m
helm upgrade --install pushgateway prometheus-community/prometheus-pushgateway -n monitoring --wait
helm upgrade --install loki grafana/loki -n monitoring --version 6.24.0 -f monitoring/loki-values.yaml --wait --timeout 10m
helm upgrade --install alloy grafana/alloy -n monitoring -f monitoring/alloy-values.yaml --wait
kubectl apply -f monitoring/service-monitor.yaml -f monitoring/log-alert.yaml
kubectl -n monitoring create configmap scoring-dashboard --from-file=monitoring/dashboard.json --dry-run=client -o yaml | kubectl label --local -f - grafana_dashboard=1 -o yaml | kubectl apply -f -
