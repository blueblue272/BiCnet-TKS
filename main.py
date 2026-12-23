"""Train BiCnet-TKS on MARS or evaluate one explicit checkpoint."""

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from engine import train
from evaluation import evaluate
from losses import DivRegLoss, TripletLoss
from mars import Mars
from models import BiCnet_TKS
from samplers import RandomIdentitySampler
from transforms import spatial_transforms as st
from transforms.temporal_transforms import TemporalRandomCrop
from utils import Logger
from video_loader import VideoDataset


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="MARS image root")
    p.add_argument("--info", type=Path, help="Metadata directory (default ROOT/info)")
    p.add_argument("--save_dir", type=Path, default=Path("runs/mars"))
    p.add_argument(
        "--gpu_devices", help="Comma-separated GPU IDs (default visible devices)"
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--evaluate", action="store_true", help="Run all-frame evaluation")
    p.add_argument("--resume", type=Path, help="Evaluation checkpoint")
    args = p.parse_args()
    if args.resume and not args.evaluate:
        p.error("--resume is for evaluation only")
    if args.evaluate and not args.resume:
        args.resume = Path("weights/bicnet-tks-mars-ep150.pth.tar")
    if args.evaluate and not args.resume.is_file():
        p.error(f"Missing checkpoint {args.resume}")
    if (
        args.batch_size < 8
        or args.batch_size % 4
        or args.workers < 0
        or args.epochs < 1
    ):
        p.error(
            "Use a batch size divisible by four (at least 8), nonnegative workers and positive epochs"
        )
    return args


def transform(training):
    ops = [st.Scale((256, 128), interpolation=3)]
    if training:
        ops.append(st.RandomHorizontalFlip())
    ops += [st.ToTensor(), st.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    if training:
        ops.append(st.RandomErasing())
    return st.Compose(ops)


def main():
    args = parse_args()
    if args.gpu_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_devices
    if not torch.cuda.is_available():
        raise RuntimeError("BiCnet-TKS requires CUDA")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    output = args.save_dir / "bicnet-tks-mars-ep{}.pth.tar".format(args.epochs)
    if not args.evaluate and output.exists():
        raise FileExistsError(f"{output} exists. Choose a new --save_dir.")
    sys.stdout = Logger(
        str(args.save_dir / ("eval.log" if args.evaluate else "train.log"))
    )
    print(args)
    data = Mars(args.root, args.info or args.root / "info")
    net = BiCnet_TKS(num_classes=data.num_train_pids, pretrained=not args.evaluate)
    if args.evaluate:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        net.load_state_dict(state["state_dict"], strict=True)
        print(f"Loaded epoch {state['epoch']} from {args.resume}")
        evaluate(nn.DataParallel(net).cuda(), data, transform(False), args.workers)
        return

    loader = DataLoader(
        VideoDataset(
            data.train,
            spatial_transform=transform(True),
            temporal_transform=TemporalRandomCrop(size=8, stride=4),
        ),
        sampler=RandomIdentitySampler(data.train, num_instances=4),
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
    )
    if not len(loader):
        raise ValueError("Empty training loader. Check the split and batch size.")
    model = nn.DataParallel(net).cuda()
    losses = (nn.CrossEntropyLoss(), TripletLoss(), DivRegLoss())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.00035, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, [40, 80, 120], gamma=0.1
    )
    for epoch in range(args.epochs):
        train(epoch, model, *losses, optimizer, loader)
        scheduler.step()
    torch.save({"epoch": args.epochs, "state_dict": model.module.state_dict()}, output)
    print(f"Saved final model to {output}")


if __name__ == "__main__":
    main()
