# RaRe data

VG150 and PSG share the same **scene-graph JSON** contract before inference (`image_id`, `image_path`, `objects[]`, `relations[]`).

| Subdir | Contents |
|--------|----------|
| [vg150/](vg150/README.md) | RAHP / VG-SGG conversion |
| [psg/](psg/README.md) | OpenPSG conversion |
| [detections/](detections/README.md) | SGDet detections + `topk_pairs` example JSON |
| [priors/](priors/README.md) | Precomputed (subject, object) predicate priors |

Pipeline env vars: parent **[../README.md](../README.md)**.