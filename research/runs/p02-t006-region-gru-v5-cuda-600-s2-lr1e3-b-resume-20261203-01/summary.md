# p02-t006-region-gru-v5-cuda-600-s2-lr1e3-b-resume-20261203-01

- operation: resume
- purpose: formal
- encoder: GRU, seed 2, learning rate 0.001
- protocol controls complete: True
- dataset: region (16345 nodes)
- demand source: dataset\demand\region.parquet
- status: completed
- completed epochs: 600 / 600
- selected checkpoint: epoch 413 (updates 7847)
- best validation MSE / MAE: 12787.2 / 29.7546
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
- measured sample seconds: 36.00475179999921
- steady-state median epoch seconds: 1.2959098000064841
- estimated full fit seconds: 2049.2827589101144

Development evidence is software evidence only; it is not research acceptance, a formal run or a scientific conclusion.
