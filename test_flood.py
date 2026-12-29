import numpy as np
import torch

import flood


def test_country_name_keeps_hyphen():
    assert flood.country("Sri-Lanka_101973") == "Sri-Lanka"


def test_otsu_splits_two_groups():
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(-22, 1, 5000), rng.normal(-12, 1, 5000)])
    assert -19 < flood.otsu(values) < -15


def test_no_data_pixels_are_ignored():
    label = np.array([[1, 0], [-1, -1]])
    call = np.array([[True, False], [True, True]])
    assert flood.iou(flood.counts(call, label)) == 1.0
    logit = torch.tensor([[[9.0, -9.0], [9.0, 9.0]]])
    other = torch.tensor([[[9.0, -9.0], [-9.0, -9.0]]])
    target = torch.from_numpy(label)[None]
    assert torch.isclose(flood.loss_fn(logit, target), flood.loss_fn(other, target))


def test_unet_keeps_image_size():
    assert flood.UNet(width=4)(torch.zeros(2, 2, 64, 64)).shape == (2, 64, 64)


def test_prediction_does_not_depend_on_training_mode():
    torch.manual_seed(0)
    net = flood.UNet(width=4).to(flood.DEVICE)
    radar = np.random.default_rng(0).normal(-14, 5, (2, 64, 64)).astype(np.float32)
    calls = [flood.predict(net.train(mode), radar) for mode in (True, False)]
    assert (calls[0] == calls[1]).all()
