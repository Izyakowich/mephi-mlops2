FROM apache/airflow:2.10.5-python3.11
COPY requirements-monitor.txt requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements-monitor.txt apache-airflow==2.10.5
WORKDIR /work
ENV PYTHONPATH=/work
