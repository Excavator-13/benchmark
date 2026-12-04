# p02-t006-r1-gru-v5-cuda-600-s2-lr1e3-a-resume-20261204-01

- operation: resume
- purpose: formal
- encoder: GRU, seed 2, learning rate 0.001
- protocol controls complete: True
- dataset: r1 (32690 nodes)
- demand source: dataset\demand\r1.parquet
- status: completed
- completed epochs: 600 / 600
- selected checkpoint: epoch 600 (updates 11400)
- best validation MSE / MAE: 12430 / 27.9861
- training-only RMS scale: 476.652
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
- measured sample seconds: 38.95394020000094
- steady-state median epoch seconds: 0.9121652000030736
- estimated full fit seconds: 1453.179720724795

Development evidence is software evidence only; it is not research acceptance, a formal run or a scientific conclusion.
