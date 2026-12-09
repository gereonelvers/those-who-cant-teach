"""artifacts/track2/pop-recol.pt (track2/runtype_final.py): the plain export with the folded read-out reproduces the torch model's posteriors on
real windows.  Skipped when the candidate has not been built on this machine."""
import os
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.skipif(not (os.path.exists(ROOT + "/artifacts/track2/pop-recol.pt") and os.path.isdir(ROOT + "/artifacts/track2/pop-recol/folded")), reason="candidate not built")
def test_plain_export_equals_torch_model():
    from track2 import runtype_final as rf
    r = rf.verify(streams=(("P04", "2"), ("P09", "1")), n_max=60)
    assert r["windows"] == 120 and len(r["seeds"]) == 12
    assert max(r["max_abs_dprob"].values()) < 1e-6, r["max_abs_dprob"]
    assert r["argmax_agreement"] == 1.0
