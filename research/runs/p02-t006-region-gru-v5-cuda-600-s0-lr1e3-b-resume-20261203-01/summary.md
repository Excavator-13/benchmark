# p02-t006-region-gru-v5-cuda-600-s0-lr1e3-b-resume-20261203-01

- operation: resume
- purpose: formal
- encoder: GRU, seed 0, learning rate 0.001
- protocol controls complete: True
- dataset: region (16345 nodes)
- demand source: dataset\demand\region.parquet
- status: completed
- completed epochs: 600 / 600
- selected checkpoint: epoch 346 (updates 6574)
- best validation MSE / MAE: 15035.9 / 33.7577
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
- measured sample seconds: 38.82771909999428
- steady-state median epoch seconds: 1.3472611000033794
- estimated full fit seconds: 2132.7238130952696

Development evidence is software evidence only; it is not research acceptance, a formal run or a scientific conclusion.
