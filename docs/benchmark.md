# Benchmark-отчёт, 10 декабря 2026 г.

Фактические измерения на локальном Linux x86_64, Python 3.12.16, 9 доступных логических CPU, sklearn 1.5.2, ONNX Runtime 1.20.1. Данные UCI из [предыдущего проекта](https://github.com/Izyakowich/mephi-mlops), reference 3 000 объектов, initial train 19 200; подробнее — `source.md`. Сеть MLP 25→64→32→1, 19 сырых финансовых входов и 6 производных; feature engineering, scaler и clipping ±8 включены в ONNX. INT8 dynamic per-channel применяется к MatMul. 30 warmup, 200 iterations, batch 1/32/256, 1 и 4 потока.

## Метрики и размер

| Модель | ROC-AUC | PR-AUC | Log loss | Байты | Max abs error | Совпадение классов |
|---|---:|---:|---:|---:|---:|---:|
| MLP sklearn | 0.765753 | 0.540585 | 0.440379 | 51326 | 0 | 100.00% |
| ONNX FP32 | 0.765753 | 0.540585 | 0.440379 | 17070 | 2.38e-07 | 100.00% |
| ONNX INT8 | 0.765866 | 0.540680 | 0.440219 | 8979 | 0.0156 | 99.67% |

Размер ONNX уменьшился на 47.40%. ONNX FP32 полностью совпадает по классам с sklearn; INT8 максимальная ошибка 0.01560 ≤ 0.08. При первом эксперименте без clipping/per-channel кандидат не прошёл max abs error (0.1059); изменение обработки нормализованных выбросов и поканальная квантизация позволили сохранить строгий порог. Компромисс: качество FP32 на reference уменьшилось с .78165 до .76575, зато квантизация намного устойчивее. Это не доказательство превосходства над старой LogisticRegression.

На полном предыдущем test (6000): историческая LogisticRegression ROC-AUC 0.761466, новая FP32 0.747786, INT8 0.747932. Новая модель хуже по этой метрике, кроме того, обучалась на меньшей выборке и без демографических полей. Поэтому в реальном банке её не следовало бы продвигать вместо старой только ради нейронной архитектуры. В задании демонстрируем эксплуатацию и конвертацию новой модели.

## CPU latency (P50/P95, ms)

| Batch | sklearn 1 thread | FP32 1 thread | INT8 1 thread | sklearn 4 threads | FP32 4 threads | INT8 4 threads |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.1593/0.7706 | 0.0120/0.0125 | 0.0147/0.0293 | 0.1309/0.3132 | 0.0124/0.0155 | 0.0144/0.0155 |
| 32 | 0.1797/0.8731 | 0.0207/0.1198 | 0.0228/0.1405 | 0.1639/0.4562 | 0.0232/0.0569 | 0.0281/0.0545 |
| 256 | 0.4052/1.3986 | 0.0713/0.1183 | 0.0786/0.2133 | 0.4944/2.8266 | 0.1279/0.4227 | 0.1469/0.2351 |

Raw JSON `reports/benchmark-cpu-1.json`, `reports/benchmark-cpu-4.json` содержат P99 и throughput. FP32 быстрее INT8 на маленькой MLP (динамическая квантизация имеет накладные расходы); INT8 экономит размер. Рекомендуем CPU node 4 vCPU/8 GiB, pod request 250m/128Mi, limit 1 CPU/512Mi, 2+ реплики, ORT_THREADS=1, HPA 65%; точную конфигурацию уточнять на целевом железе.

## HTTP-нагрузочное тестирование (один Uvicorn, локальный клиент и сервер, INT8)

| Workers | Запросы | Успех | Ошибок | RPS | P95, ms | P99, ms |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 500 | 500 | 0 | 567.9 | 14.29 | 24.40 |
| 16 | 1000 | 1000 | 0 | 633.7 | 45.88 | 77.58 |

Это короткие локальные замеры, а не облачный SLA. Raw: `reports/load-4.json`, `reports/load-16.json`.

## CPU/GPU облачная проверка — ещё не выполнена

Нет доступа к реальным облачным инстансам и GPU. Для честного завершения требования запускайте одну и ту же модель на CPU VM 2/4 vCPU и GPU VM с NVIDIA A100, фиксируя тип инстанса, RAM, драйвер/CUDA, частоту и стоимость, версия образа, 200 iterations и 30 warmup. Используйте тот же набор данных и batch. На Linux с Python 3.11 и CUDA 12 + cuDNN 9, драйвером NVIDIA:

```bash
# CPU
python -m ml.benchmark --threads 1 --out reports/cpu-instance-1.json
python -m ml.benchmark --threads 4 --out reports/cpu-instance-4.json
# GPU: отдельная venv с теми же зависимостями, но GPU runtime вместо CPU
pip uninstall -y onnxruntime
pip install onnxruntime-gpu==1.20.1
nvidia-smi
python -m ml.benchmark --provider CUDAExecutionProvider --out reports/gpu-instance.json
```

GPU benchmark FP32, INT8 DynamicQuantizeLinear/MatMulInteger сравнивается на CPU; скрипт отказывается работать при отсутствии CUDA provider. Не путать microbenchmark с HTTP throughput; повторить `scripts/load.py` на облачных CPU/GPU сервисах и сравнить ресурсы, цену за 1000 запросов, P95/P99 и ошибки. После теста удалить GPU node group (enable_gpu=false), чтобы не платить.

Для сопоставимого HTTP-теста на GPU VM (NVIDIA Container Toolkit установлен, GPU доступен):

```bash
docker build -f backend/Dockerfile.gpu -t scoring-gpu:bench .
docker run --rm --gpus all -p 127.0.0.1:8000:8000 -e SCORING_API_KEY=local-demo-key scoring-gpu:bench
# В другом терминале:
SCORING_API_KEY=local-demo-key python scripts/load.py --workers 16 --requests 1000 --out reports/load-gpu.json
```

CPU FP32 для сравнения: `MODEL_FILE=model.onnx SCORING_API_KEY=local-demo-key uvicorn backend.app:app --host 127.0.0.1 --port 8000`. GPU Dockerfile предоставлен, фактически не построен/не запущен. Для сравнения стоимости фиксировать реальную цену инстанса в момент запуска. При выборе GPU измерять end-to-end, а не только время работы ядра.


## Дрифт / A/B / переобучение

- Evidently: 100% финансовых признаков сдвинулись после выделения когорты из held-out current pool, порог 20%. ROC-AUC 0.765866 → 0.763027; падение 0.002838 меньше порога .05, performance_decay=false. Log loss 0.440219 → 0.540041, proxy concept drift=true (не доказывает concept drift: изменение состава наблюдений также влияет на метрику). Метки не менялись.
- A/B офлайн 50/50: A — 1524 строк, AUC 0.791022; B — 1476 строк, AUC 0.752968. Это не статистически доказанное преимущество. Онлайн 90/10, стабильная маршрутизация по experiment_id.
- На независимом fresh_test из 1500 строк: baseline AUC 0.720616, новый candidate INT8 AUC 0.756101, log loss 0.464036 → 0.451185. Quality gate passed; candidate не заменяет A автоматически.
- 12 pytest тестов пройдены, в том числе тест совместимости старого API и инвариантности к демографическим полям.

Отчёты `reports/drift.html`, `drift.json`, `ab.json`, `retraining.json`, `legacy_comparison.json`.
