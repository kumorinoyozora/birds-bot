import os
import sys
import time
import pickle
from PIL import Image

from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from torch.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2
import timm
from timm.optim import create_optimizer_v2
from timm.scheduler import CosineLRScheduler

from utils.dataset import BirdsDataset, show_random_images
from utils.train import trainable_parameters_num, gradually_unfreeze
from utils.metrics import MetricsAccumulator, timeit
from utils.io import Urite, safely_save, get_parser
# https://timm.fast.ai/


torch.backends.cudnn.benchmark = True


@timeit
def train_epoch(
    train_data: DataLoader, model: nn.Module, 
    optimizer: optim.Optimizer, loss_func, 
    scaler: GradScaler, cutmix: v2.CutMix | v2.RandomApply,
    ma: MetricsAccumulator, epoch: int, show_pbar=True,
    device: str="cuda"
):
    model.train()

    if show_pbar:
        pbar = tqdm(train_data, leave=False, miniters=5, mininterval=1, unit="batch", desc=f"Epoch {epoch} [train]")
    else:
        pbar = train_data

    for x, y in pbar:
        # в cudagraph есть жёстий счётчик для отслеживания backward-forward
        # поэтому нужно его оповещать на каждой итерации и в train, и в val
        torch.compiler.cudagraph_mark_step_begin()

        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        y_orig = torch.clone(y) # just to avoid .argmax(dim=1) after the CutMix or editing it
        x, y = cutmix(x, y) # y [batch_size] -> [batch_size, num_classes]

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type=device, dtype=torch.float16):
            predict = model(x)
            loss = loss_func(predict, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        ma.update(predict.detach(), y_orig.detach(), loss.detach())


@timeit
def validate_epoch(
    val_data: DataLoader, model: nn.Module, loss_func, 
    ma: MetricsAccumulator, epoch: int=0, show_pbar=True,
    device: str="cuda"
):
    model.eval()

    if show_pbar:
        description = f"Epoch {epoch} [train]" if epoch else "Validation"
        pbar = tqdm(val_data, leave=False, miniters=1, mininterval=1, unit="batch", desc=description)
    else:
        pbar = val_data

    with torch.no_grad():
        for x, y in pbar:
            torch.compiler.cudagraph_mark_step_begin()

            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            with autocast(device_type=device, dtype=torch.float16):
                pred = model(x) # shape: [batch, num_classes]
                loss = loss_func(pred, y)

            ma.update(pred.detach(), y.detach(), loss.detach())


def train_validate(
    epochs: int, train_data: DataLoader, val_data: DataLoader,
    model: nn.Module, optimizer: optim.Optimizer, loss_func, 
    scheduler, scaler: GradScaler,
    cutmix: v2.CutMix | v2.RandomApply,
    logs_out=sys.stdout, # "./reports/plogs.txt"
    show_pbar=True,
    device: str="cuda"
):
    mA_train = MetricsAccumulator.init_from_dataloader(train_data, device)
    mA_val = MetricsAccumulator.init_from_dataloader(val_data, device)

    with Urite(logs_out) as f:
        for epoch in range(1, epochs + 1):
            train_time = train_epoch(train_data, model, optimizer, loss_func, scaler, cutmix, mA_train, epoch, show_pbar)
            mA_train.compute()
            mA_train.print_macro(op_type="Train", op_time=train_time, epoch=str(epoch), file=f)
            mA_train.reset() 

            val_time = validate_epoch(val_data, model, loss_func, mA_val, epoch, show_pbar)
            val_metrics = mA_val.compute()
            mA_val.print_macro(op_type="Val", op_time=val_time, epoch=str(epoch), file=f)
            mA_val.reset()

            scheduler.step(epoch, val_metrics["average_loss"])


def train(
    epochs: int, train_data: DataLoader,
    model: nn.Module, optimizer: optim.Optimizer, loss_func, 
    scheduler, scaler: GradScaler,
    cutmix: v2.CutMix | v2.RandomApply,
    logs_out=sys.stdout, # "./reports/plogs.txt"
    device: str="cuda"
):
    mA_ = MetricsAccumulator.init_from_dataloader(train_data, device)

    with Urite(logs_out) as f:
        for epoch in range(1, epochs + 1):
            # should delete @timeit above the train_epoch
            train_epoch(train_data, model, optimizer, loss_func, scaler, cutmix, mA_, epoch, show_pbar=False)
            
            metrics = mA_.compute()
            scheduler.step(epoch, metrics["average_loss"])

            current_time = time.strftime("%H:%M:%S", time.localtime())
            mA_.print_macro(current_time, str(epoch), "Train", file=f, flush=True)

            mA_.reset() # to avoid memory reallocation in GPU        


def test(
    model: nn.Module, 
    test_data: DataLoader, 
    loss_func,
    device: str="cuda"
):
    mA_ = MetricsAccumulator.init_from_dataloader(test_data, device)
    val_time = validate_epoch(test_data, model, loss_func, mA_)

    mA_.compute()
    mA_.print_macro(op_type="Test", op_time=val_time)
    # mA.print_per_class()
    mA_.visualize()


def main():
    args = get_parser().parse_args()

    train_transform = v2.Compose([
        v2.Resize(256, antialias=True),
        v2.RandomResizedCrop(224, scale=(0.75, 1), ratio=(0.75, 1.333), antialias=True),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomRotation(15),
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True), 
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = v2.Compose([
        v2.Resize(256, antialias=True),
        v2.CenterCrop(224),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    # TODO:
    # решить проблему с числом классов через отдельную функцию для создания модели    

    # tf_efficientnet_b0 | efficientvit_b0 
    model_name="tf_efficientnet_b0"
    model: nn.Module = timm.create_model(
        model_name=model_name,
        pretrained=True
    )
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(model.classifier.in_features, len(classes))
    )
    model = model.to(device, dtype=torch.float32)

    print("Compiling model...")
    model = torch.compile(model, dynamic=False, backend="cudagraphs")
    print("Compilation finished.")

    loss_function = nn.CrossEntropyLoss(label_smoothing=0.1)
    param_groups = create_optimizer_v2(
        model_or_params=model,
        opt="adamw",
        lr=5e-4, # 3e-4,
        weight_decay=2e-2,
        layer_decay=0.75,
    ).param_groups
    optimizer = optim.AdamW(param_groups)
    scheduler = CosineLRScheduler(
        optimizer,
        t_initial=epochs,
        warmup_t=5,
        warmup_lr_init=1e-6,
        cycle_limit=1,
        t_in_epochs=True
    )
    grad_scaler = GradScaler()

    # .to(device) is not needed since transforms are automatically applied on the tensor device
    cutmix = v2.CutMix(num_classes=len(d_train.classes), alpha=1.0)
    random_cutmix = v2.RandomApply(nn.ModuleList([cutmix]), p=0.8)

    if args.val is not None:
        epochs = args.val
        print(f"Start of validation for {epochs} epochs")
        
        d_train = BirdsDataset(root_dir="./stratified_data/train", transform=train_transform)
        d_val = BirdsDataset(root_dir="./stratified_data/val", transform=val_transform)

        train_data = DataLoader(
            dataset=d_train, batch_size=128, shuffle=True, drop_last=True,
            num_workers=4, pin_memory=True, persistent_workers=True
        )
        val_data = DataLoader(
            dataset=d_val, batch_size=128, shuffle=False, drop_last=True, # to allow MetricsAccumulator work correctly
            num_workers=4, pin_memory=True, persistent_workers=True
        )

        train_validate(
            epochs, train_data, val_data,
            model, optimizer, loss_function, 
            scheduler, grad_scaler,
            random_cutmix,
            logs_out=sys.stdout,
            device=device
        )

    elif args.train is not None:
        epochs = args.train
        print(f"Start of training for {epochs} epochs")

        d_train = BirdsDataset(root_dir="./clean_data", transform=train_transform, min_samples=10)
        train_data = DataLoader(
            dataset=d_train, batch_size=128, shuffle=True, 
            num_workers=4, pin_memory=True, persistent_workers=True,
            drop_last=True
        )

        train(
            epochs, train_data,
            model, optimizer, loss_function, 
            scheduler, grad_scaler,
            cutmix,
            device=device
        )
        safely_save(model, model_name, "./models")

    elif args.test:
        if not args.checkpoint:
            print("Error: --checkpoint is reaquired for --test")
        print(f"Start of testing")

        state_path = args.checkpoint
        state_dict = torch.load(state_path, map_location="cuda:0")
        model.load_state_dict(state_dict)

        d_test = BirdsDataset(root_dir="./clean_data", transform=val_transform, min_samples=10)
        test_data = DataLoader(
            dataset=d_test, batch_size=128, shuffle=True, drop_last=True,
            num_workers=4, pin_memory=True, persistent_workers=True
        )

        test(model, test_data, loss_function, device=device)


if __name__ == "__main__":
    main()

    # os.system("shutdown /s /t 0")
    # print(torch._dynamo.list_backends())

# TODO:
# - проверить работу парсера
# - в процессе проверки работы парсера проверить корректность всех режимов работы 
#  которые были переписаны через унифицированные <>_epoch
# - проверить на train корректность работы safely_save