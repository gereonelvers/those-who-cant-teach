# Tools of the team's own rehearsals (REHEARSAL_RESULTS.md)

Not part of the reproduction path. These are the scripts with which the team rehearsed both routes from the audit archive on
25 and 26 November 2026. They rent machines in the team's Modal workspace and are kept here as the record of how the
rehearsals were driven.

| File | What it did |
|---|---|
| `exp2b_modal.py`, `exp2b_ctl.py` | route B: a rented CPU container as the auditor's machine (the team's own machine is too small for the CPU parts); it runs shell commands in the unpacked archive and keeps their logs |
| `exp2a.py` | route A: builds `docker/Dockerfile.track2-audit` of the unpacked archive, rents one A10G container from that image (no Modal client, no credentials inside) and starts the one command in it |
| `inner_full.sh` | route A, second run: runs inside the rented container; unpacks the archive or restores the copied state of a pre-empted container, starts the one command, and copies what the run wrote to permanent storage after every finished job and stage |
| `inner_plumb.sh`, `inner_plumb2.sh` | the plumbing runs p1 and p2: copy outputs of the route B rehearsal into the local backend's volume folders, then the one command; the second file is the repetition after the stop at stage `deep` |
| `inner_c3.sh` | the checks of archive version 3 in a GPU container: resume test of stage `deep`, help, imports, unit tests |
| `exp2_chk_modal.py` | the checks of a rebuilt ZIP against the shipped one: decisions in both delivery orders, stress test, file comparison (a copy of `track2/local_chk_modal.py` with another app name; copied to `track2/` to run) |
| `chk_report.py` | turns the result files of those checks into the summary under `reports/track2/` |
