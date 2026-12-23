import time

import torch

from utils import AverageMeter


def train(
    epoch, model, criterion_xent, criterion_htri, criterion_div, optimizer, trainloader
):
    batch_xent_loss = AverageMeter()
    batch_htri_loss = AverageMeter()
    batch_div_loss = AverageMeter()
    batch_loss = AverageMeter()
    batch_corrects = AverageMeter()
    batch_time = AverageMeter()
    data_time = AverageMeter()

    model.train()

    end = time.time()
    for batch_idx, (vids, pids, _) in enumerate(trainloader):
        vids, pids = vids.cuda(), pids.cuda()

        # measure data loading time
        data_time.update(time.time() - end)

        # zero the parameter gradients
        optimizer.zero_grad()

        # forward
        outputs, features, masks = model(vids)

        # combine hard triplet loss with cross entropy loss
        xent_loss = criterion_xent(outputs, pids)
        htri_loss = criterion_htri(features, pids)
        div_loss = criterion_div(masks)
        loss = xent_loss + htri_loss + 0.01 * div_loss

        # backward + optimize
        loss.backward()
        optimizer.step()

        # statistics
        _, preds = torch.max(outputs.data, 1)
        batch_corrects.update(
            torch.sum(preds == pids.data).float() / pids.size(0), pids.size(0)
        )

        batch_xent_loss.update(xent_loss.item(), pids.size(0))
        batch_htri_loss.update(htri_loss.item(), pids.size(0))
        batch_div_loss.update(div_loss.item(), pids.size(0))
        batch_loss.update(loss.item(), pids.size(0))

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

    print(
        "Epoch{0} "
        "Time:{batch_time.sum:.1f}s "
        "Data:{data_time.sum:.1f}s "
        "Loss:{loss.avg:.4f} "
        "Xent:{xent.avg:.4f} "
        "Htri:{htri.avg:.4f} "
        "div_loss:{div_loss.avg:.4f} "
        "Acc:{acc.avg:.2%} ".format(
            epoch + 1,
            batch_time=batch_time,
            data_time=data_time,
            loss=batch_loss,
            xent=batch_xent_loss,
            htri=batch_htri_loss,
            div_loss=batch_div_loss,
            acc=batch_corrects,
        )
    )
