"""Ink U-Net (WP13): shapes, labels only on ink, determinism, model file. Small and fast."""

import numpy as np
import pytest
import torch

from sketch2cad.ink import unet
from sketch2cad.ink.classes import BACKGROUND, CUT, DIMENSION, TEXT


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    torch.manual_seed(0)
    widths = (4, 8, 8, 8, 8)
    m = unet.InkUNet(widths)
    path = tmp_path_factory.mktemp("m") / "tiny.pt"
    torch.save({"state": m.state_dict(), "config": {"widths": list(widths), "n_classes": 3}}, path)
    return path


def _ink():
    b = np.zeros((90, 130), np.uint8)
    b[20:24, 10:120] = 1
    b[10:70, 60:63] = 1
    return b


def test_forward_shape_cpu():
    m = unet.InkUNet((4, 8, 8, 8, 8)).eval()
    with torch.no_grad():
        y = m(torch.rand(1, 1, 64, 48))
    assert y.shape == (1, 3, 64, 48)


def test_parameter_budget():
    assert 0.2e6 < unet.count_parameters(unet.InkUNet()) < 2.5e6


def test_labels_only_on_ink_and_shapes(tiny_model):
    b = _ink()
    res = unet.classify_ink_unet(b * 255, model_path=tiny_model, stroke_width=3.0)
    assert res.labels.shape == b.shape and res.labels.dtype == np.uint8
    assert res.confidence.shape == b.shape
    assert (res.labels[b == 0] == BACKGROUND).all()
    assert set(np.unique(res.labels[b > 0])) <= {CUT, DIMENSION, TEXT}
    assert (res.labels[b > 0] > 0).all()
    assert res.confidence[b > 0].min() > 0


def test_deterministic(tiny_model):
    b = _ink()
    a = unet.classify_ink_unet(b, model_path=tiny_model, stroke_width=3.0)
    c = unet.classify_ink_unet(b, model_path=tiny_model, stroke_width=3.0)
    assert np.array_equal(a.labels, c.labels)


def test_empty_input(tiny_model):
    assert not unet.classify_ink_unet(np.zeros((40, 40), np.uint8), model_path=tiny_model).labels.any()


def test_tiled_inference_shape():
    m = unet.InkUNet((4, 8, 8, 8, 8)).eval()
    img = np.random.default_rng(0).random((150, 140)).astype(np.float32)
    lg = unet.predict_logits(m, img, tile=64, overlap=16)
    assert lg.shape == (3, 150, 140) and np.isfinite(lg).all()
    single = unet.predict_logits(m, img, tile=512)
    assert np.abs(lg - single).mean() < 1.0  # same net, different tiling: comparable logits


def test_shipped_model_loads_if_present():
    if not unet.DEFAULT_MODEL.exists():
        pytest.skip("models/ink_unet_v1.pt not present")
    m, cfg = unet.load_model()
    assert cfg["n_classes"] == 3
    res = unet.classify_ink_unet(_ink())
    assert (res.labels[_ink() == 0] == 0).all()
