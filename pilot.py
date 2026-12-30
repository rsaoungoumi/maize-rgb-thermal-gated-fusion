"""Nested group evaluation of binary RGB–thermal fusion routing."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def describe(images):
    x = images.astype(np.float32) / 255
    return np.column_stack([
        v.reshape(len(x), -1)
        for v in (x.mean((1, 2)), x.std((1, 2)), x.min((1, 2)), x.max((1, 2)),
                  np.abs(np.diff(x, axis=1)).mean((1, 2)),
                  np.abs(np.diff(x, axis=2)).mean((1, 2)))
    ])


def load_pairs(path, *, pixels=False):
    rgb, thermal = [
        json.loads((path / f'{modality}.json').read_text())
        for modality in ('RGB', 'IFR')
    ]
    by_time = {r['time']: i for i, r in enumerate(thermal)}
    times = {r['time'] for r in rgb}
    if None in times or len(times) != len(rgb) or len(by_time) != len(thermal) or times != by_time.keys():
        raise ValueError('Pairing requires unique and identical timestamp sets')
    order = [by_time[r['time']] for r in rgb]
    if any(r['y'] != thermal[i]['y'] for r, i in zip(rgb, order)):
        raise ValueError('Mismatched paired labels')
    visible = np.load(path / 'RGB.npz')['images']
    infrared = np.load(path / 'IFR.npz')['images'][order, ..., None]
    groups = [f"{r['time'][:13]}:{int(r['time'][14:16]) // 5}" for r in rgb]
    labels = np.array([r['y'] for r in rgb])
    if pixels:
        return visible, infrared, labels, np.array(groups), np.array([r['time'] for r in rgb])
    return describe(visible), describe(infrared), labels, np.array(groups)


def splits(y, groups, count, seed):
    for train, test in StratifiedGroupKFold(count, shuffle=True, random_state=seed).split(y, y, groups):
        if len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2:
            raise ValueError('A grouped fold lacks a class. Inspect groups or lower the fold count.')
        assert not set(groups[train]).intersection(groups[test])
        yield train, test


def scores(inputs, y, train, test):
    return np.column_stack([
        make_pipeline(StandardScaler(), SVC(C=2)).fit(x[train], y[train]).decision_function(x[test])
        for x in inputs
    ])


def class_gate(internal, labels, held_out, *, anchor=1):
    """Fit a sigmoid gate by the binary class loss of blended SVM scores."""
    scaler = StandardScaler().fit(internal)
    design = np.column_stack((scaler.transform(internal), np.ones(len(internal))))
    base, fusion = internal[:, anchor], internal[:, 2]
    delta = fusion - base

    def objective(weights):
        gate = expit(design @ weights)
        logits = base + gate * delta
        loss = np.mean(np.logaddexp(0, logits) - labels * logits)
        residual = (expit(logits) - labels) * delta * gate * (1 - gate)
        gradient = design.T @ residual / len(labels)
        penalty = 0.01 * np.sum(weights[:-1] ** 2)
        gradient[:-1] += 0.02 * weights[:-1]
        return loss + penalty, gradient

    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B')
    if not result.success:
        raise RuntimeError(f'Class gate optimization failed: {result.message}')
    test_design = np.column_stack((scaler.transform(held_out), np.ones(len(held_out))))
    gate = expit(test_design @ result.x)
    logits = held_out[:, anchor] + gate * (held_out[:, 2] - held_out[:, anchor])
    return (logits > 0).astype(int)


def rgb_routing(internal, labels, held_out):
    """Route disagreements around a fixed RGB reference."""
    train_rgb, train_fusion = internal[:, 0] > 0, internal[:, 2] > 0
    test_rgb, test_fusion = held_out[:, 0] > 0, held_out[:, 2] > 0
    train_disagree = train_rgb != train_fusion
    test_disagree = test_rgb != test_fusion
    train_margins = np.abs(internal[:, [0, 2]])
    test_margins = np.abs(held_out[:, [0, 2]])
    scale = np.maximum(np.median(train_margins, axis=0), 1e-8)
    normalized = test_margins / scale
    margin_choice = test_disagree & (normalized[:, 1] > normalized[:, 0])
    target = (train_fusion[train_disagree] == labels[train_disagree]).astype(int)
    # A two-variable logistic gate requires evidence from both outcomes.
    if len(target) >= 10 and np.bincount(target, minlength=2).min() >= 3:
        gate = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
        gate.fit(train_margins[train_disagree], target)
        learned_choice = test_disagree & (gate.predict_proba(test_margins)[:, 1] > .5)
        fitted = True
    else:
        learned_choice, fitted = margin_choice.copy(), False
    return margin_choice, learned_choice, len(target), fitted


def rgb_alternative_routes(internal, labels, held_out):
    """Use a fixed safety margin or estimate gain from all inner examples."""
    disagree = (held_out[:, 0] > 0) != (held_out[:, 2] > 0)
    margins = np.abs(held_out[:, [0, 2]])
    scale = np.maximum(np.median(np.abs(internal[:, [0, 2]]), axis=0), 1e-8)
    normalized = margins / scale
    conservative = disagree & (normalized[:, 1] - normalized[:, 0] > .25)
    rgb_ok = (internal[:, 0] > 0) == labels
    fused_ok = (internal[:, 2] > 0) == labels
    target = fused_ok.astype(int) - rgb_ok.astype(int)
    if len(np.unique(target)) > 1:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=1000))
        model.fit(internal, target)
        gain = model.predict_proba(held_out) @ model.classes_
    else:
        gain = np.full(len(held_out), target[0])
    return conservative, disagree & (gain > 0)


def evaluate(rgb, ir, y, groups, outer=5, inner=4, *, fit_fold=None, details=None):
    inputs = (rgb, ir, np.column_stack([rgb, ir]))
    predictions = {k: np.empty_like(y) for k in ('rgb', 'thermal', 'fusion', 'score_stacking', 'class_gate', 'gain_gate', 'rgb_margin_gate', 'rgb_learned_gate', 'rgb_conservative_gate', 'rgb_all_gain_gate', 'rgb_soft_class_gate')}
    enabled = np.zeros(len(y), dtype=bool)
    fold_ids = np.empty(len(y), dtype=int)
    selections = []
    route_info = []
    margin_enabled = np.zeros(len(y), dtype=bool)
    learned_enabled = np.zeros(len(y), dtype=bool)
    conservative_enabled = np.zeros(len(y), dtype=bool)
    all_gain_enabled = np.zeros(len(y), dtype=bool)
    for fold, (train, test) in enumerate(splits(y, groups, outer, 42)):
        fold_ids[test] = fold
        internal_splits = list(splits(y[train], groups[train], inner, 43))
        if fit_fold is None:
            internal = np.empty((len(train), 3))
            for fit, valid in internal_splits:
                internal[valid] = scores(inputs, y, train[fit], train[valid])
            held_out = scores(inputs, y, train, test)
            selections.append('none')
        else:
            internal, held_out, selected = fit_fold(train, test, internal_splits)
            selections.append(selected)
        base_ok = (internal[:, 1] > 0) == y[train]
        fusion_ok = (internal[:, 2] > 0) == y[train]
        target = fusion_ok.astype(int) - base_ok.astype(int)
        if len(np.unique(target)) > 1:
            gate = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            gate.fit(internal, target)
            expected_gain = gate.predict_proba(held_out) @ gate.classes_
        else:
            expected_gain = np.full(len(test), target[0])
        enabled[test] = expected_gain > 0
        direct = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        direct.fit(internal, y[train])
        decisions = (held_out > 0).astype(int)
        predictions['rgb'][test], predictions['thermal'][test], predictions['fusion'][test] = decisions.T
        predictions['gain_gate'][test] = np.where(enabled[test], decisions[:, 2], decisions[:, 1])
        predictions['score_stacking'][test] = direct.predict(held_out)
        predictions['class_gate'][test] = class_gate(internal, y[train], held_out)
        margin, learned, examples, fitted = rgb_routing(internal, y[train], held_out)
        margin_enabled[test] = margin
        learned_enabled[test] = learned
        predictions['rgb_margin_gate'][test] = np.where(margin, decisions[:, 2], decisions[:, 0])
        predictions['rgb_learned_gate'][test] = np.where(learned, decisions[:, 2], decisions[:, 0])
        conservative, all_gain = rgb_alternative_routes(internal, y[train], held_out)
        conservative_enabled[test] = conservative
        all_gain_enabled[test] = all_gain
        predictions['rgb_conservative_gate'][test] = np.where(conservative, decisions[:, 2], decisions[:, 0])
        predictions['rgb_all_gain_gate'][test] = np.where(all_gain, decisions[:, 2], decisions[:, 0])
        predictions['rgb_soft_class_gate'][test] = class_gate(internal, y[train], held_out, anchor=0)
        route_info.append({'fold': fold, 'inner_disagreements': examples,
                           'rule': 'logistic' if fitted else 'margin_fallback'})
    base = predictions['thermal'] == y
    gated = predictions['gain_gate'] == y
    corrected = int(np.sum(~base & gated))
    introduced = int(np.sum(base & ~gated))
    assert np.isclose(gated.mean() - base.mean(), (corrected - introduced) / len(y))
    if details is not None:
        details.update(predictions)
        details.update(fold=fold_ids, fusion_enabled=enabled.astype(int),
                       rgb_margin_enabled=margin_enabled.astype(int),
                       rgb_learned_enabled=learned_enabled.astype(int),
                       rgb_conservative_enabled=conservative_enabled.astype(int),
                       rgb_all_gain_enabled=all_gain_enabled.astype(int))
    rgb_ok = predictions['rgb'] == y
    oracle = np.where(predictions['fusion'] == y, predictions['fusion'], predictions['rgb'])
    rgb_gates = {}
    route_activations = {
        'rgb_margin_gate': margin_enabled, 'rgb_learned_gate': learned_enabled,
        'rgb_conservative_gate': conservative_enabled, 'rgb_all_gain_gate': all_gain_enabled,
        'rgb_soft_class_gate': None,
    }
    for name, activations in route_activations.items():
        ok = predictions[name] == y
        corrections = int(np.sum(ok & ~rgb_ok))
        regressions = int(np.sum(~ok & rgb_ok))
        assert np.isclose(ok.mean() - rgb_ok.mean(), (corrections - regressions) / len(y))
        rgb_gates[name] = dict(activated=None if activations is None else int(activations.sum()), corrected=corrections,
                               introduced=regressions)
    return {
        'pairs': len(y), 'groups': len(np.unique(groups)), 'selected_policies': selections,
        'models': {k: {'f1_positive': f1_score(y, v, zero_division=0), 'accuracy': accuracy_score(y, v)}
                   for k, v in predictions.items()},
        'rgb_gate_diagnostics': rgb_gates,
        'rgb_router_folds': route_info,
        'rgb_fusion_oracle': {'errors': int(np.sum(oracle != y)),
                              'f1_positive': f1_score(y, oracle, zero_division=0)},
        'gate': {'activated': int(enabled.sum()), 'corrected': corrected, 'introduced': introduced},
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=Path('prepared'))
    parser.add_argument('--out', type=Path, default=Path('pilot_results.json'))
    parser.add_argument('--outer', type=int, default=5)
    parser.add_argument('--inner', type=int, default=4)
    args = parser.parse_args()
    result = evaluate(*load_pairs(args.prepared), outer=args.outer, inner=args.inner)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
