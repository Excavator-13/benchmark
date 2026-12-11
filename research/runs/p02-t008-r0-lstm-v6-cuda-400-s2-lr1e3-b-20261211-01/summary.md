# p02-t008-r0-lstm-v6-cuda-400-s2-lr1e3-b-20261211-01

- operation: fit
- purpose: formal
- encoder: LSTM, seed 2, learning rate 0.001
- protocol controls complete: True
- dataset: r0 (2335 nodes)
- demand source: dataset\demand\r0.parquet
- status: completed
- completed epochs: 400 / 400
- selected checkpoint: epoch 244 (updates 4636)
- best validation MSE / MAE: 153227 / 104.023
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
- measured sample seconds: 19.296999999991385
- steady-state median epoch seconds: 0.15599999998812564
- estimated full fit seconds: 184.86779998763524

Development evidence is software evidence only; it is not research acceptance, a formal run or a scientific conclusion.
