from pathlib import Path
import hashlib,json,shutil
root=Path('models/candidate'); gate=json.loads((root/'accepted.json').read_text());meta=json.loads((root/'metadata.json').read_text());model=root/'model.int8.onnx'
assert gate['passed'] and gate['version']==meta['version']==hashlib.sha256(model.read_bytes()).hexdigest()[:16]
Path('release').mkdir(exist_ok=True)
for name in ['model.int8.onnx','metadata.json']:shutil.copy2(root/name,Path('release')/name)
print('Candidate prepared for PR, not automatically deployed:',meta['version'])
