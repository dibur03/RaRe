# (subject, object) priors

These three files are ready-made `pair_logp` for Stage3. Pass `--so_prior_json` and enable with `--so_prior_beta` (default beta is 0, so omitting it disables the prior).

| File | Use | (s, o) pairs | Novel predicates |
|---|---|---|---|
| `vg150_predcls_so_prior.json` | VG150 PredCls | 9846 | Uniform |
| `vg150_sgdet_so_prior.json` | VG150 SGDet | 7898 | Top-5 nearest base predicates |
| `psg_so_prior.json` | PSG | 4249 | Transferred from base by similarity |

Predicate order matches `configs/vg150.py` and `assets/psg_predicates.json`. Counts use base predicates from the training split only.

`scripts/01_build_prior.sh` can recompute the same format. With an embedding model, novel slots are filled by top-5 base mean; without a model, novel is uniform—numbers may differ slightly from the bundled SGDet/PSG files.