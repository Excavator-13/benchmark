# p02-t008-r0-lstm-v6-cuda-400-s0-lr1e3-a-resume-20261211-02

- operation: resume
- purpose: formal
- encoder: LSTM, seed 0, learning rate 0.001
- protocol controls complete: True
- dataset: r0 (2335 nodes)
- demand source: dataset\demand\r0.parquet
- status: completed
- completed epochs: 400 / 400
- selected checkpoint: epoch 271 (updates 5149)
- best validation MSE / MAE: 169871 / 113.505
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
- measured sample seconds: 19.530999999988126
- steady-state median epoch seconds: 0.15600000001722947
- estimated full fit seconds: 185.05110001790746

Development evidence is software evidence only; it is not research acceptance, a formal run or a scientific conclusion.
