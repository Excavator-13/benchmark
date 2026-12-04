# p02-t006-region-gru-v4-s0-lr3e3-a-20261202-02

- operation: fit
- purpose: formal
- encoder: GRU, seed 0, learning rate 0.003
- protocol controls complete: True
- paused: cost_stop ({'reason': ['estimated single-fit cost 8266.1s exceeds 3600s', 'projected block cost 53481.4s plus spent 4748.1s exceeds 43200s'], 'estimate_seconds': 8142.775385290544})
- dataset: region (16345 nodes)
- demand source: dataset\demand\region.parquet
- status: paused
- completed epochs: 10 / 400
- selected checkpoint: epoch 10 (updates 190)
- best validation MSE / MAE: 100978 / 59.822
- training-only RMS scale: 665.43
- test labels used during fit: no

## Evidence

- per-epoch validation history: `history.json`
- fixed-parameter scores (init/10/50/100/200/best): `scores.json`
- update/clip records: `gradients.json`
- validation predictions/labels: `validation/`
- selected weights: `weights/best.pt`
- recoverable last state: `recovery/last.pt`
- cost sample and estimate: `cost.json`

## Cost sample

- status: fail
- measured sample seconds: 123.33897380000053
- steady-state median epoch seconds: 7.768943900000522
- estimated full fit seconds: 8142.775385290544

Development evidence is software evidence only; it is not research acceptance, a formal run or a scientific conclusion.
