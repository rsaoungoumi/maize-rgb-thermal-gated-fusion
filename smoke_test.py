"""Exercise the prepared-data reader and nested experiment on synthetic pairs."""
import json
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pilot import evaluate, load_pairs

rng = np.random.default_rng(42)
count = 240
labels = np.tile([0, 1], count // 2)
start = datetime(2025, 1, 1)
records = [
    {'time': (start + timedelta(minutes=5 * (i // 8), seconds=i % 8)).strftime('%Y:%m:%d %H:%M:%S'),
     'y': int(label)}
    for i, label in enumerate(labels)
]
with TemporaryDirectory() as tmp:
    path = Path(tmp)
    rgb = rng.integers(30, 180, size=(count, 8, 8, 3), dtype=np.uint8)
    thermal = rng.integers(20, 180, size=(count, 8, 8), dtype=np.uint8)
    thermal[labels == 1, :4, :] += 18
    order = rng.permutation(count)
    for name, metadata, pixels in (
        ('RGB', records, rgb),
        ('IFR', [records[i] for i in order], thermal[order]),
    ):
        (path / f'{name}.json').write_text(json.dumps(metadata))
        np.savez_compressed(path / f'{name}.npz', images=pixels)
    result = evaluate(*load_pairs(path))
    assert result['pairs'] == count and result['groups'] == 30
    assert len(result['models']) == 11
    print('Synthetic pairing and nested evaluation passed.')
