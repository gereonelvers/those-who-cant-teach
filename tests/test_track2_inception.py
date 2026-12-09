import pytest
import torch

pytest.importorskip("braindecode")

from track2.deep_cnn import make_model  # noqa: E402
from track2.deep_inception_branch import CROP, fuse_inception, inception_logits_fused, plain_seed  # noqa: E402


def test_fused_inception_matches_braindecode():
    torch.manual_seed(0)
    ms = []
    for s in range(2):
        m = make_model("inceptionmi", 41, CROP)
        for mod in m.modules():  # non-trivial BatchNorm statistics
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.normal_(0, 0.3)
                mod.running_var.uniform_(0.5, 2.)
        ms.append(m.eval())
    x = torch.randn(3, 41, CROP)
    q = fuse_inception([plain_seed(m) for m in ms])
    with torch.inference_mode():
        ref = torch.stack([m(x) for m in ms], 1)
        got = inception_logits_fused(q, x)
    assert got.shape == (3, 2, 3)
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)
