"""The training-side configuration of a package, as track2/reproduce.py holds it, as JSON on stdout.

    .venv/bin/python tools/dump_training_config.py [pnpl-proteus-gated-v34b] [--prefix <prefix>]

It prints what `python -m track2.reproduce all --only <package>` trains and fits: the package definition handed to
track2/proteus_package.py (`packages(prefix)[name]`), the recipes of the stages, and the pins of the inputs."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from track2 import reproduce as R  # noqa: E402
from track2 import pop_jobs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="pnpl-proteus-gated-v34b")
    ap.add_argument("--prefix", default="<prefix>")
    a = ap.parse_args()
    night_cfg = json.load(open(R.ROOT / "track2/night_port_cfg.json"))
    out = dict(
        package=a.name,
        command=f".venv/bin/python -m track2.reproduce all --prefix {a.prefix} --only {a.name} --gpu --data-from-release",
        inputs=dict(proteus_release="NEMAR nm000290 v1.0.0 (track2/download_proteus.py, every file checksummed)",
                    windows_file=str(R.WINDOWS.relative_to(R.ROOT)), windows_sha256=R.WINDOWS_SHA256,
                    windows_release=dict(repo=R.RELEASE_REPO, tag=R.WINDOWS_RELEASE_TAG, asset=R.WINDOWS_ASSET),
                    pretrained=R.HF_PINS, external_corpora=R.CORPUS_SETS),
        package_definition=R.packages(a.prefix)[a.name],
        stage_deep=dict(launcher="track2/modal_deep.py", jobs=R.DEEP_JOBS, reve_merge=list(R.REVE6)),
        stage_v15=dict(launcher="track2/pop_known_permea.py::train_pe --split ALL", export_spec=R.V15_SPEC, blobs_per_network=R.V15_SEEDS),
        stage_pop=dict(launcher="track2/runtype_modal.py::main, then track2/runtype_final.py rows=acq", runs=list(R.RECOL_RUNS),
                       seed_sets=pop_jobs.SEED_SETS, net={**pop_jobs.TRI3, "deterministic": True}, rt={"recol": 0.5}),
        stage_runid=dict(launcher="track2/runid_modal.py::main", name=R.RUNID, cfg={**R.RUNID_CFG, "deterministic": True}),
        stage_night=dict(launcher="track2/v34_night_modal.py::main (training loop track2/v34_night_train.py)", fold=R.NIGHT_FOLD,
                         seeds=R.NIGHT_SEEDS, gpu=R.NIGHT_GPU, tries=R.NIGHT_TRIES, shipped_sha256=R.NIGHT_SHA256,
                         night_port_cfg=night_cfg),
        release_of_the_shipped_zip=dict(repo=R.RELEASE_REPO, tag=R.RELEASES.get(a.name)),
    )
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
