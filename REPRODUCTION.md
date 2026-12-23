# Reproducing the MARS result

## Source and model

The model and losses derive from [blue-blue272/BiCnet-TKS](https://github.com/blue-blue272/BiCnet-TKS) at revision `bc24b3dbb928cdd4ee20101490afd29b8c26eaac`. The high-to-low projections preserve spatial layout. Both branches share the TKS batch normalization layer. The final embedding combines detail and context features with equal weights.

The source includes adaptations from [Open-ReID](https://github.com/Cysu/open-reid) and [PyTorch examples](https://github.com/pytorch/examples). See the source comments in `losses.py` and `utils.py`.

## Training recipe

| Setting | Value |
| --- | --- |
| Hardware | 2 × NVIDIA A100 40 GB |
| Training split | 625 identities, 8,298 tracklets |
| Global batch | 64 tracklets, sampled in groups of 4 per identity |
| Temporal crop | 8 frames at stride 4 when the tracklet is long enough |
| Augmentation | Random horizontal flip and random erasing |
| Loss | Cross-entropy + triplet + 0.01 × diversity regularization |
| Optimizer | Adam, initial learning rate 0.00035, weight decay 0.0005 |
| Schedule | Multiply by 0.1 after epochs 40, 80 and 120 |
| Final epoch | 150 |

The reported run used PyTorch seed 1 and logged sampled-frame metrics during training. The release omits intermediate test passes and saves only the final epoch. It also seeds Python and NumPy with the same value. Random sampling and GPU execution can change the result of a fresh run.

## Evaluation protocol

MARS provides 1,980 query and 9,330 other gallery tracklets in this split. Including the queries gives 11,310 gallery entries. For each query, evaluation excludes matches with the same identity and camera. Retrieval uses cosine distance without re-ranking.

The last incomplete clip cycles through the tracklet from its first frame. For example, ten frames produce clips 1–8 and 9, 10, 1–6. The network processes up to 32 clips at a time.

## Checkpoint verification

The distributed file contains the one-based epoch number and the model state dictionary. All 380 entries were checked against the training checkpoint. A full MARS evaluation with the packaged code and exported checkpoint matched the original run on mAP and Rank-1, Rank-5, Rank-10 and Rank-20 to two decimal places. Release checks covered a training update, a small MARS evaluation and exact feature agreement for the original and refactored clip extraction routines at lengths 2, 8, 13 and 257.

```bash
sha256sum weights/bicnet-tks-mars-ep150.pth.tar
```

Expected SHA-256

```text
74add6368062af996ebacf766c0ff35728c28cdfad0e8072c85b20117a316002
```
