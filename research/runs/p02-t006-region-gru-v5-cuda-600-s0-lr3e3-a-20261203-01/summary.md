# p02-t006-region-gru-v5-cuda-600-s0-lr3e3-a-20261203-01

- operation: fit
- purpose: formal
- encoder: GRU, seed 0, learning rate 0.003
- protocol controls complete: True
- dataset: region (16345 nodes)
- demand source: dataset\demand\region.parquet
- status: completed
- completed epochs: 600 / 600
- selected checkpoint: epoch 503 (updates 9557)
- best validation MSE / MAE: 15230.4 / 48.0225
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

- status: ok
- measured sample seconds: 42.64203009999619
- steady-state median epoch seconds: 0.7126338000016403
- estimated full fit seconds: 1155.4013109625528

Development evidence is software evidence only; it is not research acceptance, a formal run or a scientific conclusion.
