"""Recognition at its root: the recogniser's weights for a package (numpy; reference track2/known4_rec.GaussRec).

rec_weights(F_le_car, person, session, run) -> (dict of arrays for weights.npz, people in the recogniser's order)
  rec_idx  positions of the log band powers inside the router view `le_car` (per band: the channel block after the covariance block)
  rec_mu, rec_sd   standardisation of those entries over the training windows
  rec_T    (d, k) projection: PCA to k dimensions, then whitening by the pooled within-run covariance
  rec_M    (people, k) person means in the projected coordinates (mean of the person's session means)
  rec_R    median over the people of the squared distance to the nearest other person
"""

import numpy as np

from track2.known4_rec import GaussRec

CFG = {"view": "le_car", "tau": [0.4, 0.5], "route": "or", "known": "or", "keep_sf": False, "deep_gate": False}      # recommended
CFG_STRICT = {**CFG, "route": "rec", "known": "rec x deep"}            # the recogniser alone (first variant tested: packages k4-rec)


def pow_index(d, n_ch):
    tri = n_ch * (n_ch + 1) // 2
    nb = d // (tri + n_ch)
    assert nb * (tri + n_ch) == d, (d, n_ch)
    return np.concatenate([b * (tri + n_ch) + tri + np.arange(n_ch) for b in range(nb)]).astype(np.int64)


def rec_weights(F, person, session, run, n_ch=41, k=100):
    idx = pow_index(F.shape[1], n_ch)
    rec = GaussRec(k=min(k, len(idx))).fit(np.asarray(F, np.float64)[:, idx], np.asarray(person), np.asarray(session), np.asarray(run))
    return dict(rec_idx=idx, rec_mu=rec.mu, rec_sd=rec.sd, rec_T=rec.T, rec_M=rec.M, rec_R=np.array(float(rec.R))), list(rec.people)
