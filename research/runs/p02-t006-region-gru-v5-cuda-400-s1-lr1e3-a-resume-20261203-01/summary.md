# p02-t006-region-gru-v5-cuda-400-s1-lr1e3-a-resume-20261203-01

- operation: resume
- purpose: formal
- encoder: GRU, seed 1, learning rate 0.001
- protocol controls complete: True
- dataset: region (16345 nodes)
- demand source: dataset\demand\region.parquet
- status: completed
- completed epochs: 400 / 400
- selected checkpoint: epoch 361 (updates 6859)
- best validation MSE / MAE: 13222.1 / 27.6364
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
- measured sample seconds: 58.25608280000233
- steady-state median epoch seconds: 1.4562675999986823
- estimated full fit seconds: 1570.110072178632

Development evidence is software evidence only; it is not research acceptance, a formal run or a scientific conclusion.
