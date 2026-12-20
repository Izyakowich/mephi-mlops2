from datetime import datetime
from airflow.decorators import dag,task

@dag(schedule='0 3 * * *', start_date=datetime(2025,1,1),catchup=False,max_active_runs=1,tags=['mlops'])
def credit_retraining():
    @task.short_circuit
    def trigger():
        from ml.retrain import should_train
        return should_train()
    @task
    def train_candidate():
        from ml.retrain import train_candidate
        return train_candidate()
    @task
    def quality_gate(meta):
        from ml.retrain import gate
        return gate(meta)
    t=trigger(); candidate=train_candidate(); t>>candidate; quality_gate(candidate)
credit_retraining()
