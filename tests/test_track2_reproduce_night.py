"""Request R85: the stage `night` of track2/reproduce.py (the night pipeline's file night.pt retrained on all ten released
people) and its wiring into `reproduce all` and the gated-v34 family of package definitions. CPU, no Modal call: the
stage's commands are recorded, not run."""
import ast
import inspect
import json
import os
import types

import numpy as np
import pytest

from track2 import night_core as NC
from track2 import reproduce as R
from track2 import v34_night_train as VT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WINDOWS = os.path.join(ROOT, "data/track2/official/proteus_windows_uv.npz")
SHIPPED = os.path.join(ROOT, "artifacts/track2/night-v34-all.pt")
FAMILY = {"pnpl-proteus-gated-v34": 0.05, "pnpl-proteus-gated-v34b": 0.04, "pnpl-proteus-gated-v34c": 0.02,
          "pnpl-proteus-gated-v34t4": 0.04, "pnpl-proteus-gated-v34t6": 0.04}


def _args(**kw):
    return types.SimpleNamespace(**{"prefix": "audit-", "only": "", "force": False, "inplace": False, **kw})


def _launcher_constant(name):
    """A literal of track2/v34_night_modal.py (the module imports modal, which the package environment does not have)."""
    tree = ast.parse(open(os.path.join(ROOT, "track2/v34_night_modal.py")).read())
    (node,) = [n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == name]
    return ast.literal_eval(node.value)


def test_stage_defined_and_before_package():
    assert R.STAGES["night"] is R.stage_night
    order = list(R.STAGES)
    assert order == ["data", "corpus", "deep", "personal", "pdeep", "pcond", "v15", "pop", "runid", "night", "package", "compare"]
    assert order.index("night") < order.index("package") < order.index("compare")


def test_reproduce_all_runs_night_before_the_packages(monkeypatch):
    calls = []
    monkeypatch.setattr(R, "STAGES", {k: (lambda a, k=k: calls.append((k, a.prefix, a.only))) for k in R.STAGES})
    monkeypatch.setattr("sys.argv", ["reproduce", "all", "--prefix", "audit-", "--only", "pnpl-proteus-gated-v34t4"])
    R.main()
    names = [c[0] for c in calls]
    assert names == list(R.STAGES) and names.index("night") < names.index("package")
    assert all(c[1:] == ("audit-", "pnpl-proteus-gated-v34t4") for c in calls)


def test_definitions_take_the_rebuilt_file_under_a_prefix_and_the_shipped_one_without():
    shipped, rebuilt = R.packages(""), R.packages("audit-")
    assert R.night_path("") == "artifacts/track2/night-v34-all.pt" == R.V34_NIGHT["src"]
    assert R.night_path("audit-") == "artifacts/track2/night/audit-v34/night-v34-all.pt"
    assert {k for k, v in shipped.items() if v.get("night")} == set(FAMILY)
    for name, w in FAMILY.items():
        assert shipped[name]["night"] == {"w": w, "file": "night.pt", "src": "artifacts/track2/night-v34-all.pt"}
        assert list(shipped[name]["night"]) == ["w", "file", "src"]                 # the order the configuration is written in
        assert rebuilt[name]["night"] == {"w": w, "file": "night.pt", "src": R.night_path("audit-")}
        assert os.path.basename(rebuilt[name]["night"]["src"]) == os.path.basename(SHIPPED)      # torch.save writes the name into the file
    # the teacher term of gated-v34t4: the shipped schedule's seven exponents x 4, nothing else in the schedule
    t4, b = rebuilt["pnpl-proteus-gated-v34t4"], rebuilt["pnpl-proteus-gated-v34b"]
    assert t4["sched"]["teach"] == [float(v) * 4.0 for v in b["sched"]["teach"]]
    assert {k: v for k, v in t4.items() if k not in ("sched", "selection")} == {k: v for k, v in b.items() if k not in ("sched", "selection")}
    assert {k: v for k, v in t4["sched"].items() if k != "teach"} == {k: v for k, v in b["sched"].items() if k != "teach"}


def test_all_data_fold_holds_out_nobody():
    assert R.NIGHT_FOLD == "ALL" and R.NIGHT_FOLD not in NC.SPLITS and R.NIGHT_FOLD not in R.PEOPLE
    subj = np.repeat(R.PEOPLE, 3)
    P = dict(subj=subj, sid=np.array([f"{s}|{i % 3 + 1}" for i, s in enumerate(subj)]))
    assert not NC.test_mask(P, R.NIGHT_FOLD).any()
    assert NC.test_mask(P, "P07").sum() == 3 and NC.test_mask(P, "S1k3").sum() == 2          # the mask does hold out when asked to
    src = inspect.getsource(VT.train_seed) + inspect.getsource(NC.prepare)
    assert "te = NC.test_mask(P, person)" in src and "tr = ~test_mask(P, person)" in src     # the training rows are the mask's complement


@pytest.mark.skipif(not os.path.exists(WINDOWS), reason="released windows not extracted on this machine")
def test_all_data_fold_is_all_ten_people_and_all_windows(monkeypatch):
    monkeypatch.setattr(NC, "DATA", WINDOWS)
    P = NC.load_proteus()
    tr = ~NC.test_mask(P, R.NIGHT_FOLD)
    assert len(tr) == 2655 and int(tr.sum()) == 2655
    assert sorted(set(P["subj"][tr])) == R.PEOPLE and len(set(P["sid"][tr])) == 14
    from track2.night_static import SPLITS
    assert R.NIGHT_FOLD not in SPLITS and not (P["subj"] == R.NIGHT_FOLD).any()              # v34_night_static's rule for the read-outs


def test_seeds_recipe_and_card_are_pinned():
    assert R.NIGHT_SEEDS == [0, 1, 2, 3] and R.NIGHT_GPU == "NVIDIA A10" and R.NIGHT_VOL == "pnpl-track2-v34"
    assert R.night_jobs("audit-") == [["mine", "ALL", s, "audit-"] for s in (0, 1, 2, 3)]
    assert R.night_jobs("audit-r1-", [3]) == [["mine", "ALL", 3, "audit-r1-"]]
    y1 = _launcher_constant("Y1")
    cfg = json.load(open(os.path.join(ROOT, "track2/night_port_cfg.json")))
    assert y1 == cfg["train_cfg"] and y1["steps"] == 12000 and y1["ext"] == [] and y1["kinds"] == ["pro"]
    assert set(y1) <= VT.USED
    src = inspect.getsource(VT.train_seed)
    assert "torch.manual_seed(seed)" in src and "np.random.default_rng(1000 + seed)" in src
    launcher = open(os.path.join(ROOT, "track2/v34_night_modal.py")).read()
    assert 'gpu="A10G"' in launcher and '"torch==2.14.0"' in launcher and 'def train_job(kind, person, seed, dest="")' in launcher


@pytest.mark.skipif(not os.path.exists(SHIPPED), reason="shipped night.pt not on this machine")
def test_shipped_file_is_the_pinned_one():
    import hashlib
    import torch
    assert hashlib.sha256(open(SHIPPED, "rb").read()).hexdigest() == R.NIGHT_SHA256
    b = torch.load(SHIPPED, map_location="cpu", weights_only=True)
    assert b["fold"] == R.NIGHT_FOLD and len(b["enc"]) == len(R.NIGHT_SEEDS) == len(b["head_w"])
    from track2 import v34_night_check as VC
    rep = VC.blob(SHIPPED, SHIPPED)
    assert rep["file_identical"] and rep["content_identical"] and rep["all_entries_equal"] and rep["tensors"] == 61


def test_stage_skips_without_a_prefix_and_for_packages_without_the_night_file(monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("the stage must not run anything here")
    for fn in ("run", "volume_get", "wait_volume"):
        monkeypatch.setattr(R, fn, boom)
    monkeypatch.setattr(R.subprocess, "run", boom)
    R.stage_night(_args(prefix="", only="pnpl-proteus-gated-v34t4"))
    assert "shipped file artifacts/track2/night-v34-all.pt" in capsys.readouterr().out
    R.stage_night(_args(only="pnpl-proteus-gated-v32sa"))
    assert "no selected package needs it" in capsys.readouterr().out


def _fake_volume(monkeypatch, tmp_path, gpu_of):
    """The stage with every command recorded: `modal run` 'trains' by filling a fake volume; gpu_of(tag, seed) = the card."""
    cmds, volume, windows_sha = [], {}, R.WINDOWS_SHA256
    monkeypatch.setattr(R, "ROOT", tmp_path)
    monkeypatch.setattr(R, "MODAL", "modal")
    monkeypatch.setattr(R, "windows_sha256", lambda: windows_sha)       # the window file of this machine (stage data checked it)

    def run(cmd, env=None, **kw):
        cmd = [str(c) for c in cmd]
        cmds.append(cmd)
        if cmd[:3] == ["modal", "run", "--detach"]:
            assert cmd[3] == "track2/v34_night_modal.py::main" and cmd[4] == "--jobs"
            for kind, fold, seed, tag in json.loads(cmd[5]):
                assert (kind, fold) == ("mine", "ALL") and tag.startswith("audit-")
                volume[f"/{tag}enc/ALL_s{seed}.pt"] = volume[f"/{tag}enc/ALL_s{seed}.npz"] = "x"
                volume[f"/{tag}done/mine_ALL_s{seed}.json"] = json.dumps(
                    dict(gpu=gpu_of(tag, seed), torch="2.14.0+cu130", seconds=190, data_sha256=windows_sha, tag=tag))
        if "track2.v34_night_blob" in cmd:
            open(cmd[cmd.index("--out") + 1], "w").write("blob")

    def volume_get(vol, src, dst):
        assert vol == R.NIGHT_VOL
        if src not in volume:
            return False
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        open(dst, "w").write(volume[src])
        return True

    def wait_volume(vol, pairs, what, minutes=240):
        assert all(volume_get(vol, s, d) for s, d in pairs)

    def sub_run(cmd, **kw):
        cmd = [str(c) for c in cmd]
        cmds.append(cmd)
        return types.SimpleNamespace(returncode=0, stdout="data/proteus_windows_uv.npz\n" if cmd[:3] == ["modal", "volume", "ls"] else "")
    monkeypatch.setattr(R, "run", run)
    monkeypatch.setattr(R, "volume_get", volume_get)
    monkeypatch.setattr(R, "wait_volume", wait_volume)
    monkeypatch.setattr(R.subprocess, "run", sub_run)
    return cmds, volume


def test_stage_plan_trains_four_seeds_and_retrains_a_seed_on_another_card(monkeypatch, tmp_path, capsys):
    cmds, volume = _fake_volume(monkeypatch, tmp_path, lambda tag, seed: "NVIDIA A10G" if (tag, seed) == ("audit-", 3) else "NVIDIA A10")
    R.stage_night(_args(only="pnpl-proteus-gated-v34b,pnpl-proteus-gated-v34t4,pnpl-proteus-gated-v34c"))
    work = tmp_path / "artifacts/track2/night/audit-v34"
    mods = [c[2] if c[1] == "-m" else c[1] for c in cmds if c[0] == R.PY]
    assert mods == ["track2.night_feats", "track2.v34_night_static", "track2.v34_night_blob", "track2.v34_night_check"]
    static = cmds[[i for i, c in enumerate(cmds) if "track2.v34_night_static" in c][0]]
    assert static[static.index("--folds") + 1] == "ALL"
    launches = [json.loads(c[5]) for c in cmds if c[:3] == ["modal", "run", "--detach"]]
    assert launches == [[["mine", "ALL", s, "audit-"] for s in (0, 1, 2, 3)], [["mine", "ALL", 3, "audit-r1-"]]]
    assert not any(c[:3] == ["modal", "volume", "rm"] or c[:3] == ["modal", "volume", "put"] for c in cmds)
    blob = cmds[[i for i, c in enumerate(cmds) if "track2.v34_night_blob" in c][0]]
    assert blob[blob.index("--seeds") + 1] == "0,1,2,3" and blob[blob.index("--fold") + 1] == "ALL"
    assert blob[blob.index("--out") + 1] == str(work / "night-v34-all.pt") and blob[blob.index("--static") + 1] == str(work / "static.npz")
    rec = json.load(open(work / "train.json"))
    assert [rec[str(s)]["gpu"] for s in (0, 1, 2, 3)] == ["NVIDIA A10"] * 4 and rec["3"]["tag"] == "audit-r1-"
    out = capsys.readouterr().out
    assert "seeds [3] did not run on NVIDIA A10: training them again" in out and "NOTE" not in out
    # finished output: the stage does nothing more; with the files on the volume and no local file: fetched, not trained again
    n = len(cmds)
    R.stage_night(_args(only="pnpl-proteus-gated-v34t4"))
    assert len(cmds) == n
    (work / "night-v34-all.pt").unlink()
    R.stage_night(_args(only="pnpl-proteus-gated-v34t4"))
    assert not any(c[:3] == ["modal", "run", "--detach"] for c in cmds[n:])


def test_stage_says_so_when_the_card_never_matches(monkeypatch, tmp_path, capsys):
    cmds, _ = _fake_volume(monkeypatch, tmp_path, lambda tag, seed: "NVIDIA A10G" if seed == 2 else "NVIDIA A10")
    R.stage_night(_args(only="pnpl-proteus-gated-v34t4"))
    launches = [json.loads(c[5]) for c in cmds if c[:3] == ["modal", "run", "--detach"]]
    assert [[j[2:] for j in jobs] for jobs in launches] == [[[0, "audit-"], [1, "audit-"], [2, "audit-"], [3, "audit-"]], [[2, "audit-r1-"]], [[2, "audit-r2-"]]]
    assert len(launches) == R.NIGHT_TRIES
    out = capsys.readouterr().out
    assert "NOTE: seeds [2] ran on another card" in out
    assert any("track2.v34_night_blob" in c for c in cmds) and any("track2.v34_night_check" in c for c in cmds)       # it still builds and compares


def test_stage_refuses_encoders_trained_on_another_window_file(monkeypatch, tmp_path):
    cmds, volume = _fake_volume(monkeypatch, tmp_path, lambda tag, seed: "NVIDIA A10")
    monkeypatch.setattr(R, "windows_sha256", lambda: "0" * 64)         # the encoders read another file than the one here
    with pytest.raises(AssertionError, match="another window file"):
        R.stage_night(_args(only="pnpl-proteus-gated-v34t4"))
    assert not any("track2.v34_night_blob" in c for c in cmds)


def test_force_never_reaches_the_shipped_runs_on_the_volume(monkeypatch, tmp_path):
    cmds, _ = _fake_volume(monkeypatch, tmp_path, lambda tag, seed: "NVIDIA A10")
    R.stage_night(_args(only="pnpl-proteus-gated-v34t4", force=True))
    rm = [c[-1] for c in cmds if c[:3] == ["modal", "volume", "rm"]]
    assert rm == ["/audit-enc", "/audit-done"] and "/enc" not in rm and "/done" not in rm
    cmds.clear()
    R.stage_night(_args(prefix="", only="pnpl-proteus-gated-v34t4", force=True))          # no prefix: nothing, even with --force
    assert cmds == []
