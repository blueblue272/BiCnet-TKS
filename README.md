# BiCnet-TKS

PyTorch implementation of [BiCnet-TKS: Learning Efficient Spatial-Temporal Representation for Video Person Re-Identification](https://arxiv.org/abs/2104.14783) on MARS, adapted from the [original implementation](https://archive.softwareheritage.org/browse/revision/bc24b3dbb928cdd4ee20101490afd29b8c26eaac/).

## Final models

| Dataset | Checkpoint |
| --- | --- |
| MARS | [bicnet-tks-mars-ep150.pth.tar](https://github.com/blueblue272/BiCnet-TKS/releases/download/v1.1.0/bicnet-tks-mars-ep150.pth.tar) |

## Setup

Use Linux with a CUDA-enabled build of PyTorch. We tested Python 3.12 and PyTorch 2.9.0 with CUDA 12.6. Install PyTorch first, then install the remaining dependencies.

```bash
python -m pip install -r requirements.txt
```

- `--root` points to the MARS directory containing `bbox_train/` and `bbox_test/`.
- `--info` points to the directory containing `train_name.txt`, `test_name.txt`, `tracks_train_info.mat`, `tracks_test_info.mat` and `query_IDX.mat`. It defaults to `<root>/info`.

## Training

Train on two GPUs with PyTorch DataParallel. The model uses ImageNet initialization, 256 × 128 RGB frames and eight frames per clip.

```bash
python main.py \
  --root /data/MARS --info /data/MARS/info --gpu_devices 0,1 \
  --save_dir runs/train
```

The default run saves `runs/train/bicnet-tks-mars-ep150.pth.tar` after 150 epochs. The first run downloads the ImageNet ResNet-50 weights if they are absent from the PyTorch cache.

## Evaluation

Evaluate the final model on all frames. The command groups consecutive frames into clips of eight, averages clip embeddings and applies the shared BN neck once per tracklet. Evaluation uses a single view without horizontal flipping.

```bash
python main.py --evaluate \
  --root /data/MARS --info /data/MARS/info --gpu_devices 0 \
  --resume weights/bicnet-tks-mars-ep150.pth.tar --save_dir runs/eval
```

To evaluate your own run, replace the checkpoint path with `runs/train/bicnet-tks-mars-ep150.pth.tar`.

## Citation

```bibtex
@inproceedings{hou2021bicnet,
  author = {Hou, Ruibing and Chang, Hong and Ma, Bingpeng and Huang, Rui and Shan, Shiguang},
  title = {BiCnet-TKS: Learning Efficient Spatial-Temporal Representation for Video Person Re-Identification},
  booktitle = {CVPR},
  year = {2021},
  pages = {2014--2023}
}
```
