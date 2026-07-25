import time

import torch
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score # precision_score, recall_score, f1_score, 


class MetricsAccumulator:
    def __init__(self, n_batches: int, batch_size: int, n_classes: int, device: str, class_names: list[str]):
        self.logits = torch.empty(
            size=(n_batches, batch_size, n_classes), 
            dtype=torch.float16, device=device
        )
        self.targets = torch.empty(
            size=(n_batches, batch_size), 
            dtype=torch.long, device=device
        )
        self.total_loss = torch.tensor([0.0], dtype=torch.float16, device=device)
        self.device = device
        self.class_names = class_names

        self.max_updates = n_batches
        self.n_updates = 0

    @classmethod
    def init_from_dataloader(cls, dataloader: DataLoader, device: str):
        n_batches = len(dataloader)
        batch_size = dataloader.batch_size
        n_classes = len(dataloader.dataset.classes)
        class_names = [name.split(", ")[0] for name in dataloader.dataset.classes]

        ma = cls(n_batches, batch_size, n_classes, device, class_names)
        return ma

    # TODO:
    # - add unit tests (shape, dtype)
    def update(self, logits: torch.Tensor, targets: torch.Tensor, loss: torch.Tensor):
        ''' 
        Allows not to envoke .item() with torch.cuda.synchronize() (data transition from GPU) at each iteration.
        '''
        i = self.n_updates
        if i == self.max_updates:
            raise ValueError("The maximum number of updates has been exceeded")

        self.logits[i] = logits
        self.targets[i] = targets
        self.total_loss += loss

        self.n_updates += 1

    def reset(self):
        ''' Reset at the end of each epoch to avoid reallocation of memory. '''
        self.total_loss.zero_()
        self.n_updates = 0
        # Relatively expensive and there is no need for this 'cause batch_size=const through epochs
        # self.logits[:self.n_updates].zero_()
        # self.targets[:self.n_updates].zero_()

    @torch.no_grad()
    def compute(self):
        ''' Calculation of n_batches averages of metrics. '''
        logits: torch.Tensor = self.logits # [n_batches, batch_size, num_classes]
        targets: torch.Tensor = self.targets # [n_batches, batch_size]
        n_batches, _, n_classes = logits.shape

        # 1. Accuracy и top5-accuracy
        logits_flat = logits.view(-1, n_classes)
        targets_flat = targets.view(-1)

        preds_flat = torch.argmax(logits_flat, dim=1)
        accuracy = (preds_flat == targets_flat).float().mean().item() * 100

        _, top5_idx = torch.topk(logits_flat, k=5, dim=1) # ( values[], indices[] )
        top5_accuracy = (top5_idx == targets_flat[:, None]).any(dim=1).float().mean().item() * 100

        # 2. Confusion matrix for per-class and macro
        conf_mat = torch.zeros((n_classes, n_classes), dtype=torch.long, device=targets_flat.device)
        conf_mat[targets_flat.int(), preds_flat.int()] += 1

        tp = conf_mat.diag()
        fp = conf_mat.sum(0) - tp
        fn = conf_mat.sum(1) - tp

        # "True" accuracy per class is kinda useless so it basically equals to recall
        # per-class accuracy = class-wise accuracy = tp / (tp + fn) = recall
        precision = tp / (tp + fp + 1e-8)
        recall    = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        precision_macro = precision.mean().item() * 100
        recall_macro = recall.mean().item() * 100
        f1_macro = f1.mean().item() * 100

        # 3. mAP - mean Average Precision
        probs_flat = torch.softmax(logits_flat, dim=1).cpu().numpy()
        targets_np = targets_flat.cpu().numpy()

        aps = [
            average_precision_score((targets_np == cl), probs_flat[:, cl])
            for cl in range(n_classes) if np.sum(targets_np == cl) > 0
        ]
        map_score = np.mean(aps) * 100 if aps else 0.0

        # 4. Average loss
        avg_loss = self.total_loss.item() / n_batches

        self.metrics = {
            "average_loss": avg_loss,
            'accuracy': accuracy,
            'top5_accuracy': top5_accuracy,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_macro': f1_macro,
            'mAP': map_score,
            'precision_per_class': precision.cpu().numpy() * 100,
            'recall_per_class': recall.cpu().numpy() * 100,
            'f1_per_class': f1.cpu().numpy() * 100,
            'num_classes': n_classes,
            'class_names': self.class_names,
        }
        return self.metrics

    def visualize(self):
        metrics = self.metrics
        class_names = metrics['class_names']
        acc_per_class = metrics['recall_per_class']

        # Сортируем по возрастанию точности (худшие классы сначала)
        sorted_idx = np.argsort(acc_per_class)
        sorted_acc = acc_per_class[sorted_idx]
        sorted_names = [class_names[i] for i in sorted_idx]

        print("\nTop 10 worst classes:")
        for i in range(min(10, metrics['num_classes'])):
            print(f"{sorted_names[i]}: {sorted_acc[i]:.2f}%")

        print("\nTop 10 best classes:")
        for i in range(-1, -min(11, metrics['num_classes']) - 1, -1):
            print(f"{sorted_names[i]}: {sorted_acc[i]:.2f}%")

        # Гистограмма
        plt.figure(figsize=(10, 6))
        plt.hist(acc_per_class, bins=20, edgecolor='black')
        plt.title("Distribution of Per-Class Accuracies")
        plt.xlabel("Accuracy (%)")
        plt.ylabel("Number of Classes")
        plt.show()

        # Бар-чарт всех классов (очень широкий)
        plt.figure(figsize=(50, 10))
        plt.bar(sorted_names, sorted_acc)
        plt.xticks(rotation=90, ha='right')
        plt.ylabel("Accuracy (%)")
        plt.title("Per-Class Accuracy (sorted)")
        plt.tight_layout()
        plt.show()

    def print_macro(self, time="", epoch="", op_type="", op_time="", file=None, flush=False):
        metrics = self.metrics
        time = f"{time} - " if time else time
        epoch = f"Epoch {epoch:<3} | " if epoch else epoch
        op_time = f"time: {op_time} - " if op_time else op_time
        op_type = f"{op_type:5} " if op_type else op_type # Train / Val / Test
        str_metrics = (
            f"loss: {self.metrics['average_loss']:6.4f} | "
            f"Accuracy: {metrics['accuracy']:5.2f}% | "
            f"Top-5 Accuracy: {metrics['top5_accuracy']:5.2f}% | "
            f"Precision (macro): {metrics['precision_macro']:5.2f}% | "
            f"Recall (macro): {metrics['recall_macro']:5.2f}% | "
            f"F1 (macro): {metrics['f1_macro']:5.2f}% | "
            f"mAP: {metrics['mAP']:5.2f}%"
        )
        print(time + op_type + op_time + epoch + op_type + str_metrics, file=file, flush=flush)

    def print_per_class(self):
        metrics = self.metrics
        precision_per_class = metrics['precision_per_class']
        recall_per_class = metrics['recall_per_class']
        f1_per_class = metrics['f1_per_class']

        _, _, n_classes = self.logits.shape
        print(f"{'Class':>6} | {'Precision':>9} | {'Recall':>6} | {'F1':>6}")
        for i in range(n_classes):
            p = precision_per_class[i]
            r = recall_per_class[i]
            f = f1_per_class[i]
            print(f"{i:>6} | {p:>9.2f} | {r:>6.2f} | {f:>6.2f}")


def timeit(func):
    def wrapper(*args, **kwargs):
        s_time = time.monotonic()
        func(*args, **kwargs)
        e_time = time.monotonic()
        return time.strftime("%H:%M:%S", time.gmtime(e_time - s_time))
    return wrapper