import math
from itertools import combinations
from statistics import mean, pstdev

import pytest
import torch

from bonus.b1_drift import (
    DriftDetector, SyntheticDriftStream, cosine_centroid_distance,
    extract_embeddings, mmd_rbf, sliced_wasserstein_distance,
)
from modules.transformer import TransformerEncoder


@pytest.mark.parametrize("metric", [mmd_rbf, cosine_centroid_distance, sliced_wasserstein_distance])
def test_distance_validation_and_symmetry(metric):
    x = torch.tensor([[1., 0.], [1., 1.], [2., 2.]], dtype=torch.double)
    y = torch.tensor([[0., 1.], [3., 1.]], dtype=x.dtype)
    for bad in [y[0], y[:0], y[:, :1]]:
        with pytest.raises(ValueError):
            metric(x, bad)
    kwargs = {"seed": 12} if metric is sliced_wasserstein_distance else {}
    distance = metric(x, y, **kwargs)
    assert distance.ndim == 0 and distance >= 0 and distance.dtype == x.dtype
    torch.testing.assert_close(metric(y, x, **kwargs), distance)
    assert metric(x, x, **kwargs).item() == pytest.approx(0, abs=1e-10)


def test_known_distances():
    x = torch.tensor([[1.]])
    y = torch.tensor([[3.]])
    assert mmd_rbf(x, y).item() == pytest.approx(2 - 2 * math.exp(-0.5))
    assert mmd_rbf(x, y, gamma=1).item() == pytest.approx(2 - 2 * math.exp(-4))
    assert mmd_rbf(x.repeat(5, 1), y) == mmd_rbf(x.repeat(5, 1), y, gamma=1)
    assert cosine_centroid_distance(x, -x) == 2
    state = torch.random.get_rng_state()
    assert sliced_wasserstein_distance(x, torch.tensor([[2.], [4.]]), seed=42) == 2
    assert torch.equal(state, torch.random.get_rng_state())
    with pytest.raises(ValueError):
        sliced_wasserstein_distance(x, y, n_projections=0)


@pytest.mark.parametrize("training", [True, False])
def test_extract_restores_mode(training):
    model = TransformerEncoder(10, 8, 2, 12, 1, 5).train(training)
    ids = torch.tensor([[1, 2, 3, 0], [0, 0, 0, 0]])
    output = extract_embeddings(model, ids, ids != 0)
    assert not output.requires_grad and model.training == training
    assert output[1].count_nonzero() == 0
    short = ids[:1, :3]
    torch.testing.assert_close(output[:1], extract_embeddings(model, short, short != 0))
    cls = extract_embeddings(model, ids, ids != 0, pooling="cls")
    assert model.training == training and not cls.requires_grad
    with pytest.raises(ValueError):
        extract_embeddings(model, ids, ids != 0, pooling="unknown")
    long = torch.ones(1, 6, dtype=torch.long)
    with pytest.raises(ValueError):
        extract_embeddings(model, long, long != 0)
    assert model.training == training
    torch.testing.assert_close(cls, model.eval()(ids, ids != 0)[:, 0])


def test_window_index_and_strict_threshold():
    detector = DriftDetector("cosine", window_size=2, threshold=1, step=2)
    ref = torch.tensor([[1., 0.], [1., 0.]])
    with pytest.raises(RuntimeError):
        detector.detect(ref)
    with pytest.raises(ValueError):
        detector.fit(ref[:1])
    detector.fit(ref)
    assert detector.detect(ref[:1]) == dict(
        drift_detected=False, drift_index=None, distances=[], threshold=1.0
    )
    with pytest.raises(ValueError):
        detector.detect(torch.zeros(3, 3))
    stream = torch.cat((ref.flip(1), -ref, ref))
    assert detector.detect(stream) == dict(
        drift_detected=True, drift_index=2, distances=[1., 2., 0.], threshold=1.0
    )


def test_adaptive_threshold_drops_tail():
    d = DriftDetector("swd", window_size=2, metric_kwargs={"seed": 4})
    ref = torch.tensor([[0.], [0.], [1.], [1.], [3.], [3.], [99.]])
    with pytest.raises(ValueError):
        d.fit(ref[:3])
    d.fit(ref[:4])
    assert d.detect(ref)["threshold"] == pytest.approx(1.0)
    d.fit(ref)
    # Средние расстояния между парами полных окон равны 1, 3 и 2.
    result = d.detect(ref)
    assert result["threshold"] == pytest.approx(2 + 3 * math.sqrt(2 / 3))
    assert len(result["distances"]) == 6
    assert result["distances"][0] == pytest.approx(sliced_wasserstein_distance(ref[:2], ref, seed=4).item())


@pytest.mark.parametrize("kind", ["mean_shift", "variance_change", "component_swap"])
def test_stream(kind):
    source = SyntheticDriftStream(d=8, seed=42)
    # При перестановке весов смеси генератор игнорирует drift_intensity.
    # Беру больше наблюдений, чтобы уменьшить разброс расстояний внутри train.
    w = 400 if kind == "component_swap" else 100
    stream, point = source.generate(8 * w, 2 * w, drift_type=kind, drift_intensity=6)
    d = DriftDetector("swd", window_size=w, step=w // 2, metric_kwargs={"seed": 4})
    d.fit(stream[:6 * w])
    result = d.detect(stream[6 * w:])
    assert result["drift_detected"]
    assert result["drift_index"] + 6 * w + w > point


def test_small_windows_follow_three_sigma_rule():
    source = SyntheticDriftStream(d=8, seed=42)
    stream, _ = source.generate(800, 200, drift_type="component_swap", drift_intensity=6)
    ref = stream[:600]
    d = DriftDetector("swd", window_size=100, step=50, metric_kwargs={"seed": 4})
    d.fit(ref)
    result = d.detect(stream[600:])
    values = [sliced_wasserstein_distance(a, b, seed=4).item()
              for a, b in combinations(ref.chunk(6), 2)]
    threshold = mean(values) + 3 * pstdev(values)
    assert result["threshold"] == pytest.approx(threshold)
    assert max(result["distances"]) < threshold
    assert result["drift_index"] is None and not result["drift_detected"]


def test_stationary_stream():
    stream, _ = SyntheticDriftStream(d=8, seed=42).generate(800, 0)
    d = DriftDetector("swd", window_size=100, step=50, metric_kwargs={"seed": 4})
    d.fit(stream[:600])
    assert not d.detect(stream[600:])["drift_detected"]
