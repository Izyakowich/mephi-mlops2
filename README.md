# Промышленное развёртывание кредитной скоринговой системы с полным MLOps-циклом

Учебный итоговый проект. MLP + ONNX + INT8 + FastAPI + Yandex Cloud Terraform + Docker/Kubernetes + GitHub Actions + Prometheus/Grafana/Loki + Evidently + Airflow. Реальные измерения на локальном CPU приложены, внешние развёртывания требуют собственных аккаунтов и доступа. **Не применять для реальных кредитных решений** — это учебная модель на историческом наборе UCI Default of Credit Card Clients.

## Быстрый запуск (Python 3.11 или 3.12)

Распакуйте архив, откройте терминал в `credit-scoring-mlops`:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-monitor.txt

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 dvc repro
python -m ml.validate
python -m ml.benchmark --threads 1 --out reports/benchmark-cpu-1.json
python -m ml.benchmark --threads 4 --out reports/benchmark-cpu-4.json
python -m pytest -q
python -m monitoring.drift
python -m monitoring.ab
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m ml.retrain
```

DVC можно заменить явным `python -m ml.data; python -m ml.train; python -m ml.train --out models/b --seed 43; python -m ml.validate`. В архив включены обученные модели, результаты и исходные обработанные CSV из предыдущего проекта. Стадия data создаёт новых 5 выборок из них. Raw CSV отсутствует, в старом репозитории есть только DVC pointer; он НЕ нужен для нового пайплайна. Seeds заданы, хэши pickle/метрики могут немного отличаться в иных окружениях. Не загружайте pickle неизвестного происхождения.

### API и нагрузка

В одном терминале:

```bash
export SCORING_API_KEY='local-demo-key'  # только для локального теста
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Swagger: http://127.0.0.1:8000/docs; GET `/health/ready`, `/health/live`, `/metrics`. POST `/predict` принимает прежний JSON (23 именованных поля; 4 демографических поля необязательны и не используются), плюс опциональный experiment_id. Возвращает `default_prediction`, `default_probability`, `variant`, `model_version`. Без experiment_id — базовая модель A:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'X-API-Key: local-demo-key' -H 'Content-Type: application/json' \
  --data @client_example.json
export SCORING_API_KEY='local-demo-key'
python scripts/load.py --workers 4 --requests 500 --out reports/load-4.json
python scripts/load.py --workers 16 --requests 1000 --out reports/load-16.json
```

Docker Compose: `export SCORING_API_KEY='local-demo-key'; docker compose up --build`; frontend http://localhost:8080, backend http://localhost:8000. DVC запускается в trainer stage; финальный образ копирует только ONNX + metadata. При желании используйте `docker compose down`.

## 2. Yandex Cloud / Terraform

Платные ресурсы: предварительно оцените бюджет, квоты и используемые зоны. Не применяйте настройки без `terraform plan`. Нужны yc CLI, Terraform >=1.10, kubectl, kustomize, Helm, OAuth/IAM credentials и S3 static key для backend; убедитесь, что у исполнителя разрешения IAM/VPC/K8s/Storage/KMS/Logging. Используйте отдельную service account для state, не передавайте её ключи в Git.

```bash
export YC_TOKEN="$(yc iam create-token)"
export AWS_ACCESS_KEY_ID='YOUR_STATE_ACCESS_KEY'
export AWS_SECRET_ACCESS_KEY='YOUR_STATE_SECRET_KEY'
terraform -chdir=infra/bootstrap init
terraform -chdir=infra/bootstrap plan -var='folder_id=YOUR_FOLDER' -var='state_bucket=UNIQUE_STATE_BUCKET'
# Только после проверки бюджета и плана:
terraform -chdir=infra/bootstrap apply -var='folder_id=YOUR_FOLDER' -var='state_bucket=UNIQUE_STATE_BUCKET'
```

Для `staging` и `production` отдельно:

```bash
cd infra/environments/staging
cp terraform.tfvars.example terraform.tfvars
# Заполнить folder_id, zone, admin_cidr (IP админа/CI runner), bucket и поддерживаемую версию Kubernetes.
terraform init -backend-config='bucket=UNIQUE_STATE_BUCKET'
terraform validate
terraform plan -out=tf.plan
terraform apply tf.plan
CLUSTER_ID=$(terraform output -raw cluster_id)
yc managed-kubernetes cluster get-credentials "$CLUSTER_ID" --external --force
kubectl get nodes
cd ../../..
```

Ключи state различаются между средами, S3 state bucket версионируется и защищён от случайного удаления. Backend включает lockfile Terraform 1.10+; проверьте поддержку условных операций S3 в своей конфигурации. Не запускайте apply параллельно при проблеме lock. Для production используйте отдельное окружение, региональный master, 3 зоны a/b/d, CPU nodes по одной группе в зоне. GPU `enable_gpu=true` лишь для benchmark; A100 требует квот, поддерживаемой зоны и NVIDIA device plugin. Проверьте доступность платформы/ресурсов, выставьте корректный `zone` и версию Kubernetes, не копируйте устаревшие 1.24 из примера. После GPU тестов `enable_gpu=false` и plan/apply. Рекомендуется ограниченный egress/NAT gateway вместо публичных адресов nodes в реальном банке, здесь nat=true для простоты учебного запуска, ingress закрыт кроме заданных правил.

### DVC remote (Object Storage артефактов)

После `dvc repro` с учётными данными только для artifact bucket:

```bash
dvc remote add -d yc s3://UNIQUE_ARTIFACT_BUCKET/dvc
dvc remote modify yc endpointurl https://storage.yandexcloud.net
dvc push
# сохранить конфигурацию remote и dvc.lock в Git (ключи только в ENV)
# На новом checkout: dvc pull; dvc repro
```

## 3. Kubernetes и CI/CD

В кластере установите поддерживаемый Ingress Nginx controller в namespace ingress-nginx, metrics-server (если не установлен), создайте DNS и TLS-секрет в namespace среды. Для учебного теста с закрытым доступом разрешён staging без TLS; production скрипт требует TLS. Если GHCR приватный, настройте imagePullSecret для default service account каждого namespace (раздельные минимальные credentials). Не помещайте реальный ключ в `k8s/secret.example.yaml`.

```bash
export NAMESPACE=staging
export BACKEND_IMAGE=ghcr.io/OWNER/REPO-backend:COMMIT_SHA
export FRONTEND_IMAGE=ghcr.io/OWNER/REPO-frontend:COMMIT_SHA
export SCORING_HOST=staging.example.org
export SCORING_API_KEY='REPLACE_WITH_STRONG_SECRET'
# export TLS_SECRET=scoring-tls
scripts/deploy.sh
```

Ingress обслуживает frontend и его `/api/predict` proxy к Service backend. NetworkPolicy пускает backend только от frontend/monitoring. Port-forward можно использовать для локального smoke test. HPA и PDB включены. В GitHub Actions pipeline: build (DVC, benchmarks, drift) → test (pytest, Terraform validate, Docker builds, Trivy) → staging deploy и status → production deploy и status. SHA tag вместо latest, rollback при сбое. Trivy блокирует HIGH/CRITICAL найденные уязвимости c исправлением; при новых CVE обновите зависимости, а не отключайте scan. Фактический CI в GitHub не запускался.

В GitHub создайте environments `staging`, `production`. Для каждого: secret `KUBECONFIG_B64` (read/write только в нужной namespace, namespace создать заранее или дать create namespace), `SCORING_API_KEY`; vars `SCORING_HOST`, `TLS_SECRET` (production обязательно), production required reviewers. Для доступа к защищённому API кластера зарегистрируйте self-hosted Linux runner с label `scoring-deploy`, разрешённым IP и зависимостями. В GitHub загрузите проект в собственный репозиторий: `git init`, `git add .`, `git commit -m 'MLOps project'`, настройте origin и push main. Не коммитьте `.env`, tfvars, credentials или новые необезличенные данные. Исходные обработанные CSV уже были в Git. При создании PR из fork pipeline не делает deploy. Для самостоятельного rollback см. runbook.

## 4. Мониторинг

```bash
scripts/install-monitoring.sh
kubectl -n monitoring get pods
kubectl -n monitoring port-forward svc/monitoring-grafana 3000:80
# пароль Grafana из Kubernetes Secret monitoring-grafana, не публиковать
```

Prometheus stack: ServiceMonitor backend, инфраструктурные метрики node/kube-state, графики Grafana (RPS, P95, errors, CPU, RSS, drift, model score), Loki + Alloy для логов stdout. Alertmanager + Grafana log alert. Для живых уведомлений настроить приёмник/контакт через Secret, проверить тестовым alert. `PUSHGATEWAY_URL=http://pushgateway-prometheus-pushgateway.monitoring.svc:9091 python -m monitoring.drift` из сети кластера (или port-forward) публикует gauge drift/auc-drop. Не открывать Pushgateway наружу. При изменении версии helm chart проверьте значения `helm show values` и `helm template`; внешняя установка не проверена. Открыть `reports/drift.html` в браузере — подробный Evidently отчёт.

## 5. Airflow и A/B

`docker compose -f airflow/compose.yaml up --build` (Linux: `export AIRFLOW_UID=$(id -u)` перед запуском). Подготовьте данные и модели локальным DVC pipeline. Для работы модели используются только финансовые признаки; демографические поля из исторических CSV не передаются в сеть. UI http://localhost:8081, standalone логин/пароль в логах контейнера. DAG `credit_retraining` — ежедневно 03:00 UTC, manual trigger для демонстрации; drift + SHA256 свежих данных, затем обучение, validation/quality gate, accepted.json. При неизменных уже принятых данных DAG пропускает повторное обучение. На Linux файлы должны быть writable для пользователя Airflow. В production планировщик должен получать обезличенные данные из DVC/S3 и использовать внешнюю БД/Executor; этот local standalone — учебная демонстрация.

A/B в API: стабильное хеширование experiment_id; A=90%, B=10%, параметр AB_PERCENT. Возвращаются variant и version; офлайн оценка с независимыми группами в `monitoring/ab.py`; в реальном сервисе присоединять отложенные метки, сравнивать статистику/интервалы и критерии fairness. Для продвижения прошедшего gate кандидата: `python scripts/promote_candidate.py`, проверить артефакты и открыть review PR с `release/model.int8.onnx`, `release/metadata.json`. Docker training stage подключит кандидат в группу B. Pipeline после merge разворачивает его. Если не принят — не продвигать; исходный A остаётся неизменным. Не продвигать автоматически модель только на основании одной метрики.

## 6. Что сдавать

| Критерий      | Баллы по заданию | Файлы / проверка                                                                 |
| ------------- | ---------------: | -------------------------------------------------------------------------------- |
| Модель        |                5 | ml/train.py, validate.py, benchmark.py; docs/benchmark.md; reports (GPU pending) |
| Cloud         |                7 | infra/modules/_, environments/_, bootstrap (apply pending)                       |
| Docker/K8s    |                8 | Dockerfile x2, compose, k8s/app.yaml, deploy.sh, HPA                             |
| CI/CD         |                5 | .github/workflows/\*, Trivy, rollback, staging→prod (run pending)                |
| Мониторинг    |                8 | monitoring/\*, dashboard, metrics/log alerts, runbook, install script            |
| Drift         |                7 | monitoring/drift.py, ab.py, отчёты, A/B API                                      |
| Автоматизация |                5 | airflow/dags/retraining.py, ml/retrain.py, promote script, HPA                   |
| Документация  |                5 | README, architecture, benchmark, runbook                                         |

**Локально выполнено:** обучение двух MLP, экспорт, quantization, onnx validation, DVC repro, 12 тестов (10 тестов прежнего проекта + 2 новых API-теста), benchmarks CPU 1/4 threads и HTTP, Evidently drift, офлайн A/B, retraining gate, HCL/YAML parse/shell syntax. **Не выполнено фактическое внешнее развёртывание** Terraform apply, Docker build, K8s/Helm, GitHub Actions, запуск Airflow-контейнера, GPU benchmark — нет облачного аккаунта, GPU и нужной инфраструктуры. Конфигурации предоставлены для запуска, а не как доказательство работы в облаке. Опциональные Istio blue-green/shadow/Seldon, георепликация, Redis не включены; реализованы rollback, HPA и базовый cluster autoscaling. В отчёте не выдаются предполагаемые результаты за измеренные.
