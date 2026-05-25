import h5py
from pathlib import Path
path = Path('plant_disease_model.h5')
print('exists', path.exists())
if not path.exists():
    raise SystemExit(1)
with h5py.File(path, 'r') as f:
    print('keys', list(f.keys()))
    print('attrs', {k: f.attrs[k] for k in f.attrs})
    print('model_config attr', 'model_config' in f.attrs)
    print('model_config ds', 'model_config' in f)
