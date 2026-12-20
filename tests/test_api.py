import json
from pathlib import Path
from fastapi.testclient import TestClient
from backend.app import app,variant

def test_ab_stable():
    assert variant('abc',0)=='a' and variant('abc',100)=='b'
    assert .07<sum(variant(str(i),10)=='b' for i in range(1000))/1000<.13

def test_api(monkeypatch):
    monkeypatch.setenv('SCORING_API_KEY','testing-only')
    with TestClient(app) as c:
        assert c.get('/health/ready').status_code==200
        payload={**json.loads(Path('client_example.json').read_text()),'experiment_id':'test'}
        assert c.post('/predict',json=payload).status_code==401
        headers={'X-API-Key':'testing-only'}
        r=c.post('/predict',json=payload,headers=headers); assert r.status_code==200 and 0<=r.json()['default_probability']<=1
        # Demographics are accepted for compatibility but ignored by the ML model.
        changed={**payload,'SEX':2,'AGE':99,'MARRIAGE':3,'EDUCATION':6}
        assert c.post('/predict',json=changed,headers=headers).json()['probability']==r.json()['probability']
        assert c.post('/predict',json={**payload,'LIMIT_BAL':0},headers=headers).status_code==422
        assert 'scoring_requests_total' in c.get('/metrics').text
