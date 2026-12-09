PNPL, Track 2 (PROTEUS BCI decoding), EEG Foundation Challenge 2026
Full training code and materials for the reproducibility audit of sealed submission 1060839
(package pnpl-proteus-gated-v34b, sealed score 0.860)

START HERE: open AUDIT.md. Section 4 says how to retrain the model.
Method in four pages: METHOD_DESCRIPTION.pdf. What every folder holds: README.md.

This archive is self-sufficient. It needs no access to the team's GitHub repository, no token and no account of ours.
It is the team's audit repository at commit {commit} ({date}),
plus this file and the two large files below, already at the paths where the pipeline looks for them.

  artifacts/track2/release/pnpl-proteus-gated-v34b.zip    the submitted package, byte for byte ({zip_bytes} bytes)
      sha256 {zip_sha}
      (also in artifacts/track2/pnpl-proteus-gated-v34b.sha256; the pipeline checks it before use)
  data/track2/official/proteus_windows_uv.npz              the extracted PROTEUS windows every shipped model was trained on ({win_bytes} bytes)
      sha256 {win_sha}
      (also in data/track2/official/proteus_windows_uv.npz.sha256; the pipeline checks it before use)
      PROTEUS is CC-BY-4.0: data/track2/official/PROTEUS_ATTRIBUTION.txt

UNPACK
  unzip pnpl-track2-audit-1060839.zip && cd pnpl-track2-audit-1060839
  (If your unpacker drops Unix file modes, nothing has to be repaired: the commands below call their scripts with bash.)

ROUTE A, the primary route: one Linux machine with one 24 GB NVIDIA GPU, Docker; no cloud account
  docker build -f docker/Dockerfile.track2-audit -t pnpl-track2-audit .
  docker run --rm --gpus all --ipc=host -v "$PWD":/work -w /work pnpl-track2-audit \
      bash scripts/reproduce_local.sh --prefix audit-local- --stress
  About 12.5 hours on an NVIDIA A10G. Result: artifacts/track2/repro/audit-local-pnpl-proteus-gated-v34b.zip, a normal
  submission ZIP, and a comparison of its decisions with the submitted package. Details: AUDIT.md, section 4A.

ROUTE B, the original pipeline as it was used for the submission: needs an account at modal.com (about USD 25)
  bash scripts/bootstrap.sh
  .venv-modal/bin/modal setup
  .venv/bin/python -m track2.reproduce all --prefix audit- --only pnpl-proteus-gated-v34b --gpu --data-from-release
  About 2 h 45 min. Result: artifacts/track2/repro/audit-pnpl-proteus-gated-v34b.zip. Details: AUDIT.md, section 4B.

WHAT THE RUN STILL DOWNLOADS (all public, no account): the PROTEUS release from data.nemar.org, the REVE weights from
huggingface.co, the organizers' harness from github.com/neural-interfaces26, the teacher's eight public EEG data sets from
their publishers, Python packages from pypi.org, and for route A the Docker base image. The list with URLs is in AUDIT.md,
section 3.

Records of our own rehearsals of both routes: REHEARSAL_RESULTS.md (if present), REHEARSAL.md, docs/track2/audit/LOCAL_REPRODUCTION.md.
