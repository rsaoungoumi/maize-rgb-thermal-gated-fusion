"""Compare paired augmentation and external RGB representation learning."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import rotate
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pilot import describe, evaluate, load_pairs

ORIGINAL_POLICIES = ('none', 'flip', 'flip_crop', 'flip_crop_rgb_light')
EXTRA_POLICIES = ('rotation', 'rgb_light', 'thermal_noise_train')
POLICIES = ORIGINAL_POLICIES + EXTRA_POLICIES


def local_rgb(images):
    tiles = [images[:, i:i+24, j:j+24] for i in range(0, 96, 24) for j in range(0, 96, 24)]
    return np.column_stack([describe(tile) for tile in tiles])


def auxiliary_samples(root, source, limit):
    pattern = (r'corn_+\(maize\)_+' if source == 'plantvillage' else r'^corn(?:[ _-]|$)')
    paths = sorted(p for p in root.rglob('*') if p.suffix.lower() in {'.png', '.jpg', '.jpeg'}
                   and re.search(pattern, p.parent.name, re.I))
    if not paths:
        raise ValueError(f'No maize folders found for {source} under {root}')
    order = np.random.default_rng(42).permutation(len(paths))
    seen = set()
    for idx in order:
        path = paths[idx]
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest in seen:
            continue
        seen.add(digest)
        with Image.open(path) as image:
            yield digest, np.asarray(image.convert('RGB').resize((96, 96), Image.Resampling.BILINEAR))
        if len(seen) == limit:
            break


def augment_pair(rgb, thermal, policy, seed):
    if policy == 'flip':
        return rgb[:, ::-1].copy(), thermal[:, ::-1].copy()
    rng = np.random.default_rng(seed)
    if policy == 'rotation':
        angle = rng.uniform(-8, 8)
        return tuple(rotate(image, angle, axes=(0, 1), reshape=False, order=1, mode='reflect')
                     for image in (rgb, thermal))
    if policy == 'rgb_light':
        return np.clip(rgb.astype(float) * rng.uniform(.92, 1.08), 0, 255).astype(np.uint8), thermal
    if policy == 'thermal_noise_train':
        noisy = thermal.astype(float) + rng.normal(0, 4, size=thermal.shape)
        return rgb, np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
    top, left = rng.integers(0, 9, size=2)
    box = (int(left), int(top), int(left + 88), int(top + 88))
    a = Image.fromarray(rgb[:, ::-1]).crop(box).resize((96, 96), Image.Resampling.BILINEAR)
    b = Image.fromarray(thermal[:, ::-1, 0]).crop(box).resize((96, 96), Image.Resampling.BILINEAR)
    visible = np.asarray(a)
    if policy == 'flip_crop_rgb_light':
        visible = np.clip(visible.astype(float) * rng.uniform(.92, 1.08), 0, 255).astype(np.uint8)
    return visible, np.asarray(b)[..., None]


def descriptors(rgb, thermal, encoder):
    a = describe(rgb)
    b = describe(thermal)
    if encoder is not None:
        a = np.column_stack((a, encoder.transform(local_rgb(rgb))))
    return a, b, np.column_stack((a, b))


def perturb(rgb, thermal, scenario):
    """Fixed test-time perturbations on 8-bit rendered inputs."""
    if scenario == 'rgb_low_light':
        return np.rint(rgb * .55).astype(np.uint8), thermal
    if scenario == 'thermal_noise':
        rng = np.random.default_rng(744)
        noisy = thermal.astype(np.float32) + rng.normal(0, 12, size=thermal.shape)
        return rgb, np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
    if scenario == 'thermal_shift':
        shifted = np.pad(thermal, ((0, 0), (0, 0), (6, 0), (0, 0)), mode='edge')
        return rgb, shifted[:, :, :thermal.shape[2], :]
    if scenario != 'clean':
        raise ValueError(f'Unknown test scenario: {scenario}')
    return rgb, thermal


def fold_scorer(rgb, thermal, y, encoder, optimize, *, local=False, scenario='clean', fixed_policy=None, extended=False):
    if local and (encoder is not None or optimize):
        raise ValueError('The within-maize PCA ablation uses clean training originals only')
    original = descriptors(rgb, thermal, encoder)
    test_rgb, test_ir = perturb(rgb, thermal, scenario)
    stress = original if scenario == 'clean' else descriptors(test_rgb, test_ir, encoder)
    if local:
        local_original = local_rgb(rgb)
        local_test = local_original if scenario == 'clean' else local_rgb(test_rgb)
    default = POLICIES if extended else ORIGINAL_POLICIES
    policies = (fixed_policy,) if fixed_policy else (default if optimize else ('none',))
    converted = {}
    for policy in policies:
        if policy == 'none':
            continue
        a, b = map(np.stack, zip(*(augment_pair(x, t, policy, 500+i)
                                  for i, (x, t) in enumerate(zip(rgb, thermal)))))
        converted[policy] = descriptors(a, b, encoder)

    def predict(fit, valid, policy, *, final=False):
        labels = y[fit]
        test_features = stress if final else original
        if local:
            projection = make_pipeline(
                StandardScaler(), PCA(n_components=min(16, len(fit)-1), random_state=42))
            train_rgb = np.column_stack((original[0][fit], projection.fit_transform(local_original[fit])))
            test_local = local_test if final else local_original
            valid_rgb = np.column_stack((test_features[0][valid], projection.transform(test_local[valid])))
            train_ir, valid_ir = original[1][fit], test_features[1][valid]
            left = (train_rgb, train_ir, np.column_stack((train_rgb, train_ir)))
            right = (valid_rgb, valid_ir, np.column_stack((valid_rgb, valid_ir)))
        else:
            left = tuple(x[fit] for x in original)
            right = tuple(x[valid] for x in test_features)
        if policy != 'none':
            labels = np.tile(labels, 2)
            left = tuple(np.concatenate((x, aug[fit])) for x, aug in zip(left, converted[policy]))
        return np.column_stack([
            make_pipeline(StandardScaler(), SVC(C=2)).fit(x, labels).decision_function(v)
            for x, v in zip(left, right)
        ])

    def fit_fold(train, test, internal_splits):
        candidates = {}
        for policy in policies:
            internal = np.empty((len(train), 3))
            for fit, valid in internal_splits:
                internal[valid] = predict(train[fit], train[valid], policy)
            candidates[policy] = internal
        selected = max(policies, key=lambda p: f1_score(y[train], candidates[p][:, 2] > 0, zero_division=0))
        return candidates[selected], predict(train, test, selected, final=True), selected

    return fit_fold


def main(args):
    rgb, thermal, y, groups, pair_ids = load_pairs(args.prepared, pixels=True)
    records, seen, counts = [], set(), {}
    for source in ('plantvillage', 'plantdoc'):
        root = getattr(args, source)
        if root is None:
            continue
        start = len(records)
        for digest, image in auxiliary_samples(root, source, args.limit):
            if digest not in seen:
                records.append(image)
                seen.add(digest)
        counts[source] = len(records) - start
    encoder = None
    if counts:
        if len(records) < 3:
            raise ValueError('At least three auxiliary RGB images are needed')
        encoder = make_pipeline(StandardScaler(), PCA(n_components=min(16, len(records)-1), random_state=42))
        encoder.fit(local_rgb(np.stack(records)))
    args.out.mkdir(parents=True, exist_ok=True)
    global_rgb, global_ir = describe(rgb), describe(thermal)
    conditions = {'reference': (None, False), 'augmentation': (None, True)}
    if encoder is not None:
        conditions.update(rgb_auxiliary=(encoder, False), rgb_auxiliary_augmentation=(encoder, True))
    scenarios = ('clean', 'rgb_low_light', 'thermal_noise', 'thermal_shift') if args.robustness else ('clean',)
    runs = [(name, representation, optimize, False, 'clean')
            for name, (representation, optimize) in conditions.items()]
    runs.append(('rgb_local_maize', None, False, True, 'clean'))
    for scenario in scenarios[1:]:
        # Compare clean-trained global, local and auxiliary representations.
        runs.append((f'reference__{scenario}', None, False, False, scenario))
        runs.append((f'rgb_local_maize__{scenario}', None, False, True, scenario))
        if encoder is not None:
            runs.append((f'rgb_auxiliary__{scenario}', encoder, False, False, scenario))
    if args.augmentation_grid:
        representations = [('reference', None)]
        if encoder is not None:
            representations.append(('rgb_auxiliary', encoder))
        runs.extend((f'{name}__train_{policy}', rep, False, False, 'clean', policy)
                    for name, rep in representations for policy in POLICIES[1:])
    results = {}
    for run in runs:
        name, representation, optimize, local, scenario = run[:5]
        fixed_policy = run[5] if len(run) == 6 else None
        details = {}
        fit_fold = fold_scorer(rgb, thermal, y, representation, optimize,
                               local=local, scenario=scenario, fixed_policy=fixed_policy,
                               extended=args.extended_augmentation)
        results[name] = evaluate(global_rgb, global_ir, y, groups, args.outer, args.inner,
                                 fit_fold=fit_fold, details=details)
        with (args.out / f'{name}_oof.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('pair', 'block', 'label', *details))
            writer.writerows(zip(pair_ids, groups, y, *details.values()))
    (args.out / 'results.json').write_text(json.dumps({'auxiliary_rgb_counts': counts, 'experiments': results}, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=Path('prepared'))
    parser.add_argument('--plantvillage', type=Path)
    parser.add_argument('--plantdoc', type=Path)
    parser.add_argument('--out', type=Path, default=Path('results_extended'))
    parser.add_argument('--limit', type=int, default=2000, help='Maximum RGB images per auxiliary source')
    parser.add_argument('--outer', type=int, default=5)
    parser.add_argument('--inner', type=int, default=4)
    parser.add_argument('--robustness', action='store_true', help='Also apply fixed corruptions to outer test images')
    parser.add_argument('--augmentation-grid', action='store_true',
                        help='Cross each fixed augmentation with all gates')
    parser.add_argument('--extended-augmentation', action='store_true',
                        help='Include additional policies in the inner-fold search')
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit must be positive')
    main(args)
