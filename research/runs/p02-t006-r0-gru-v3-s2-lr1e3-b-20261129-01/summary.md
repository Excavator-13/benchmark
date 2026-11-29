# p02-t006-r0-gru-v3-s2-lr1e3-b-20261129-01

- operation: fit
- purpose: formal
- encoder: GRU, seed 2, learning rate 0.001
- protocol controls complete: True
- dataset: r0 (2335 nodes)
- demand source: dataset\demand\r0.parquet
- status: completed
- completed epochs: 400 / 400
- selected checkpoint: epoch 268 (updates 5092)
- best validation MSE / MAE: 185161 / 111.182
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
- measured sample seconds: 15.338858399998571
- steady-state median epoch seconds: 0.5586014000000432
- estimated full fit seconds: 593.3979898600446

Development evidence is software evidence only; it is not research acceptance, a formal run or a scientific conclusion.
