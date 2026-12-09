#!/usr/bin/env bash
# For the OWNER only, and only once he has decided to publish (request R87). Nothing in the pipeline runs this.
#
# Attaches the pinned extracted window file data/track2/official/proteus_windows_uv.npz (sha256 below, the file every shipped
# Track 2 model was trained on) and its .sha256 to a GitHub release of the repository, so that
#   .venv/bin/python -m track2.reproduce data --data-from-release
# can download it instead of re-extracting it (a Linux re-extraction differs in the last float bit; track2/reproduce.py, R86).
#
#   bash scripts/track2_publish_windows.sh            # creates the release as a DRAFT (default)
#   gh release edit track2-data-windows --repo <repository> --draft=false   # publish it later
#
# Visibility: `gh` has no "private release". A release has the visibility of its repository; a draft is visible only to
# people with push access. `gh release download` (used by reproduce.py) finds a draft for such accounts; the HTTPS fallback
# (GitHub API /releases/tags/<tag>) does not see drafts, so auditors without push access need the release published.
#
# Licence: the file is an extraction of PROTEUS (NEMAR nm000290 v1.0.0, CC-BY-4.0, DOI 10.82901/nemar.nm000290), the
# organizers' released data, unchanged except for windowing. The attribution goes into the release notes below.
set -euo pipefail
cd "$(dirname "$0")/.."

REPO="${PNPL_RELEASE_REPO:-gereonelvers/eeg-challenge-2026-track2-audit}"   # = track2/reproduce.py RELEASE_REPO
TAG="track2-data-windows"                           # = WINDOWS_RELEASE_TAG
FILE="data/track2/official/proteus_windows_uv.npz"  # = WINDOWS (asset name WINDOWS_ASSET)
SHA="6030e45a05f6f67a64b962756d6d04beef8afa6eb1c8ae8a60fdb3c5a6eaed5e"   # = WINDOWS_SHA256

[[ -f "$FILE" ]] || { echo "missing $FILE (run: .venv/bin/python -m track2.reproduce data)"; exit 1; }
if command -v sha256sum >/dev/null; then got=$(sha256sum "$FILE" | cut -d' ' -f1); else got=$(shasum -a 256 "$FILE" | cut -d' ' -f1); fi
[[ "$got" == "$SHA" ]] || { echo "$FILE has sha256 $got, not the pinned $SHA: not uploaded"; exit 1; }
if gh release view "$TAG" --repo "$REPO" >/dev/null 2>&1; then
  echo "release $TAG exists already in $REPO: nothing done (inspect it with: gh release view $TAG --repo $REPO)"; exit 1
fi

tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
echo "$SHA  proteus_windows_uv.npz" > "$tmp/proteus_windows_uv.npz.sha256"
cat > "$tmp/notes.md" <<EOF
Extracted cue windows of the PROTEUS release used by Track 2 of the EEG Foundation Challenge 2026.

**File:** \`proteus_windows_uv.npz\`, sha256 \`$SHA\`: all 2,655 labelled cue windows of the ten released people
(14 sessions), in µV, with their labels and session metadata, as extracted by \`track2/official_extract.py\` through the
organizers' pipeline (neuroai 0.4.0, task \`_motor_imagery_stream\`). \`python -m track2.reproduce data --data-from-release\`
downloads it and checks this sha256.

**Source and licence.** This file is an extraction of the organizers' released data, unchanged except for windowing:
*PROTEUS BCI Bordeaux — EEG/EMG Foundation Challenge 2026, Track 02*, NEMAR nm000290 v1.0.0
(https://nemar.org/dataset/nm000290, DOI 10.82901/nemar.nm000290), by Pauline Dreyer, Manon Bourdil, Loic Bechon,
Simon Kojima, Sebastien Velut, Sebastien Rimbert, Raphaëlle Roy and Fabien Lotte; licensed CC-BY-4.0
(https://creativecommons.org/licenses/by/4.0/). Redistributed under that licence with this attribution; the original
authors do not endorse this extraction. Please cite the dataset when you use it.
EOF

gh release create "$TAG" --repo "$REPO" --draft --title "Track 2: PROTEUS extracted windows (nm000290 v1.0.0, CC-BY-4.0)" \
  --notes-file "$tmp/notes.md" "$FILE" "$tmp/proteus_windows_uv.npz.sha256"
echo "draft release $TAG created in $REPO; publish with: gh release edit $TAG --repo $REPO --draft=false"
