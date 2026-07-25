import sys
import argparse
from pathlib import Path
from contextlib import nullcontext

import torch


class Urite:
    ''' filepath or sys.stdout '''
    def __init__(self, output):
        if isinstance(output, (str, Path)):
            self._cm = open(output, "w", encoding="utf-8")
        elif output is sys.stdout:
            self._cm = nullcontext(output)
        else:
            raise TypeError("Filepath or sys.stdout should be passed.")
    
    def __enter__(self):
        # Здесь нужен `self._cm.__enter__()` а не просто `self._cm`, хотя
        # оба возвращают `self` что для `TextIOWrapper` из `open()`, что для `nullcontext`.
        # Зачем? Чтобы корректно вызвать `__exit__`, полностью делегировав логику
        # на используемые классы и, в частности, избавить себя от необходимости в флагах,
        # например, для закрытия файла - это делает `TextIOWrapper.__exit__`.
        return self._cm.__enter__()
    
    def __exit__(self, *exc):
        return self._cm.__exit__(*exc)


def safely_save(
    model_or_state_dict: torch.nn.Module | dict,
    model_name: str,
    models_dir: str = "./models"
) -> str:
    """
    Сохраняет state_dict модели в директорию models_dir.
    Автоматически определяет следующий номер файла в формате:
    {model_name}_state_{N}.pt
    
    Если в папке ещё нет файлов вида {model_name}_state_*.pt — сохраняет с _state_0
    Если есть — берёт максимальный номер и увеличивает на 1.
    
    Параметры:
        model_or_state_dict: либо модель (torch.nn.Module), либо уже готовый state_dict
        model_name: имя модели (то же самое, что передаёте в timm.create_model)
        models_dir: путь к папке с моделями (по умолчанию "./models")
    
    Возвращает: полный путь к сохранённому файлу
    """
    if isinstance(model_or_state_dict, torch.nn.Module):
        state_dict = model_or_state_dict.state_dict()
    else:
        state_dict = model_or_state_dict

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)

    pattern = f"{model_name}_state_*.pt"
    existing_files = list(models_path.glob(pattern))

    if existing_files:
        nums = list()
        for f in existing_files:
            stem = f.stem # without .pt
            if stem.startswith(f"{model_name}_state_"):
                try:
                    num_str = stem[len(f"{model_name}_state_"):]
                    num = int(num_str)
                    nums.append(num)
                except ValueError:
                    continue 
        next_num = max(nums) + 1 if nums else 0
    else:
        next_num = 0

    filename = f"{model_name}_state_{next_num}.pt"
    filepath = models_path / filename

    torch.save(state_dict, filepath)
    
    print(f"Model is saved: {filepath}")


def get_parser():
    parser = argparse.ArgumentParser(
        description="Unified interface: val / train / test",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    group = parser.add_mutually_exclusive_group(required=True)

    group.add_argument(
        "--train",
        metavar="EPOCHS",
        type=int,
        nargs="?",
        const=100,
        default=None,
        help="Start full train without validation (epochs = 100 by default)"
    )

    group.add_argument(
        "--val",
        metavar="EPOCHS",
        type=int,
        nargs="?",
        const=100,
        default=None,
        help="Start train with validation (epochs = 100 by default)"
    )

    group.add_argument(
        "--test",
        action="store_true",
        help="Start test"
    )

    parser.add_argument(
        "--checkpoint", 
        type=str, 
        default= "./models/tf_efficientnet_b0_state_1.pt", # None,
        help="Path to the model (required for --test)")
    # parser.add_argument("--batch-size", type=int, default=64)
    # parser.add_argument("--seed", type=int, default=42)

    return parser