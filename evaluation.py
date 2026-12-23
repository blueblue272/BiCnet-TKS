"""MARS all-frame protocol. Pool all clips before the shared BN neck."""

import numpy as np
import torch
from torch.utils.data import DataLoader

from eval_metrics import eval_market1501
from video_loader import VideoDataset


def clips(video):
    """Split a single tracklet into clips, cycling from frame zero for padding."""
    n, c, t, h, w = video.shape
    if n != 1 or t == 0:
        raise ValueError("Expected one nonempty tracklet")
    pad = (-t) % 8
    if pad:
        video = torch.cat(
            [video, video.index_select(2, torch.arange(pad, device=video.device) % t)],
            2,
        )
    return video.view(c, -1, 8, h, w).transpose(0, 1)


def extract(model, records, transform, workers):
    loader = DataLoader(
        VideoDataset(records, spatial_transform=transform, temporal_transform=None),
        batch_size=1,
        num_workers=workers,
        pin_memory=True,
    )
    feats, pids, cams = [], [], []
    for i, (video, pid, cam) in enumerate(loader, 1):
        z = torch.cat([model(x).flatten(0, 1) for x in clips(video).cuda().split(32)])
        feats.append(model.module.bn(z.mean(0, keepdim=True)))
        pids.append(pid.item())
        cams.append(cam.item())
        if i % 1000 == 0 or i == len(loader):
            print(f"{i}/{len(loader)}", flush=True)
    return torch.cat(feats), np.asarray(pids), np.asarray(cams)


@torch.no_grad()
def evaluate(model, data, transform, workers):
    model.eval()
    q, qp, qc = extract(model, data.query, transform, workers)
    g, gp, gc = extract(model, data.gallery, transform, workers)
    # MARS includes the query tracklets in the gallery.
    g = torch.cat([q, g])
    q = q / q.norm(dim=1, keepdim=True)
    g = g / g.norm(dim=1, keepdim=True)
    distances = (-(q @ g.T)).cpu().numpy()
    cmc, ap = eval_market1501(
        distances, qp, np.concatenate([qp, gp]), qc, np.concatenate([qc, gc]), 50
    )
    print(f"mAP: {ap:.2%}")
    for rank in (1, 5, 10, 20):
        print(f"Rank-{rank}: {cmc[rank - 1]:.2%}")
