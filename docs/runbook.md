# Runbook реагирования на инциденты

| Сигнал | Условие | Действия | Проверка восстановления |
|---|---|---|---|
| ScoringDown | scrape failed 2 min | `kubectl -n production get pods -o wide`, `describe pod`, проверить readiness и сеть | все реплики Ready, up=1 |
| HighErrorRate | 5xx >5% 5 min | Grafana/Loki: `{namespace="production",container="backend"} | json | status=500`; проверить версию, ресурсы, события | 5xx <1%, smoke test успешен |
| LatencyHigh | P95 >100ms 5 min | проверить HPA, CPU throttling, память, объём трафика; уменьшить AB_PERCENT при деградации B | P95 <100 ms, HPA стабилен |
| ScoringDrift | >=20% сдвинувшихся признаков или AUC ↓ >0.05 | проверить источник данных, задержку/качество меток; запустить DAG, изучить drift.html и retraining.json | кандидат прошёл gate; тест staging; ручное одобрение PR |
| Log errors | >5 ошибок 5xx за 5 min | изучить структурированные логи без PII, сравнить версии; rollback при связи с релизом | число ошибок упало, alert resolved |

## Rollback

```bash
kubectl -n production rollout history deployment/backend
kubectl -n production rollout undo deployment/backend
kubectl -n production rollout status deployment/backend --timeout=300s
# Если затронут frontend:
kubectl -n production rollout undo deployment/frontend
```

У CI есть автоматический rollback при неуспехе rollout или smoke test, если существует предыдущая ревизия. При первом деплое rollback может быть невозможен, требуется исправление конфигурации. Не пересоздавать state/bucket. Для отключения B: `kubectl -n production patch configmap scoring-config --type merge -p '{"data":{"AB_PERCENT":"0"}}'` и `kubectl -n production rollout restart deployment/backend`. Долговременное изменение фиксировать в Git, иначе следующий деплой восстановит settings. При утечке ключа немедленно ротировать Secret, перезапустить API, не публиковать payload или ключи.

Alertmanager по умолчанию регистрирует alerts в UI; для фактических уведомлений оператору настроить webhook/чат/почту через защищённые Helm values и провести тестовую тревогу. Grafana log alerts видны в UI, аналогично подключается contact point. Не хранить секреты в Git.
