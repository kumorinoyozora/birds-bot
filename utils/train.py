from torch import nn


def trainable_parameters_num(model: nn.Module):
    # Проверка числа обучаемых параметров
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_count = sum(p.numel() for p in model.parameters())
    print(
        f"Trainable parameters: {trainable_count:,} / {total_count:,}"
        f"({trainable_count/total_count*100:.1f}%)"
    )


def gradually_unfreeze(model: nn.Module, epoch, unfreeze_every = 3):
    '''
    Перед основым циклом обязательно:
        `model.requires_grad_(False)` # classifier включится на первой эпохе в `gradually_unfreeze`
    '''
    blocks_to_unfreeze = (epoch - 1) // unfreeze_every
    for name, param in model.named_parameters():
        if "classifier" in name:
            param.requires_grad = True
        elif "blocks" in name:
            block_idx = int(name.split("blocks.")[1].split(".")[0]) # _orig_mod.blocks.0.0.conv_dw.weight [0, 6]
            param.requires_grad = (block_idx >= 7 - blocks_to_unfreeze)
        else:
            param.requires_grad = False
    trainable_parameters_num(model)