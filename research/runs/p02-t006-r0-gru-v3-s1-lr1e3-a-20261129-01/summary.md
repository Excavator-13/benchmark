# p02-t006-r0-gru-v3-s1-lr1e3-a-20261129-01

- operation: fit
- purpose: formal
- encoder: GRU, seed 1, learning rate 0.001
- protocol controls complete: True
- dataset: r0 (2335 nodes)
- demand source: dataset\demand\r0.parquet
- status: completed
- completed epochs: 400 / 400
- selected checkpoint: epoch 257 (updates 4883)
- best validation MSE / MAE: 184018 / 115.897
- training-only RMS scale: 3505.72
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

- status: ok
- measured sample seconds: 15.736068800004432
- steady-state median epoch seconds: 0.5721556000062265
- estimated full fit seconds: 608.0068221564733

Development evidence is software evidence only; it is not research acceptance, a formal run or a scientific conclusion.
