import json
import os

files = ["sample_data/taco/annotations.json", "sample_data/epi/annotations_epi.json"]
for f in files:
    if not os.path.exists(f):
        print(f"Missing: {f}")
        continue
    with open(f, 'r') as fh:
        data = json.load(fh)
    changed = False
    if 'info' not in data:
        data['info'] = {"description": "generated sample dataset", "year": 2025}
        changed = True
    if 'licenses' not in data:
        data['licenses'] = []
        changed = True
    if changed:
        with open(f, 'w') as fh:
            json.dump(data, fh, indent=2)
        print(f"Updated: {f}")
    else:
        print(f"No change: {f}")
