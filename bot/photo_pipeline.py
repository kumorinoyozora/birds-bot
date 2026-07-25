import io
from PIL import Image

import numpy as np
import timm
import torch
from torch import nn
import torchvision.transforms.v2 as v2
from ultralytics import YOLO

from detection_processing import crop_box
from config import Config


CLASSIFICATION_MODEL_PATH = Config.CLASSIFICATION_MODEL_PATH
DEVICE = Config.DEVICE

IMAGE_TRANSFORM = v2.Compose([ # как в nn.py
    v2.Resize(256, antialias=True),
    v2.CenterCrop(224),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def bird_identify(buffer: io.BytesIO | str, d_model: YOLO, c_model: nn.Module, classes) -> str:
    image = Image.open(buffer).convert("RGB")

    bird_class_idx = 14

    results = d_model(image, conf=0.5, verbose=False)
    if len(results[0].boxes) == 0:
        return "На фото ничего не найдено..."

    is_bird_idx: np.ndarray = np.nonzero(results[0].boxes.cls.cpu().numpy() == bird_class_idx)[0]
    if is_bird_idx.size == 0:
        return "Птиц на фото не найдено..."

    xyxys = results[0].boxes.xyxy.cpu().numpy()[is_bird_idx]
    crops: list[Image.Image] = list()
    for i, box in enumerate(xyxys): # [x1, y1, x2, y2]
        crop = crop_box(image, box, i)
        crops.append(crop)

    tensor_crops = torch.empty(
        size=(len(xyxys), 3, 224, 224), # [batch_size, n_channels, w, h]
        dtype=torch.float32
    ) 
    for i, img in enumerate(crops):
        tensor_crops[i] = IMAGE_TRANSFORM(img)
    tensor_crops = tensor_crops.to(d_model.device) # модели на одном device'е

    # return tensor_crops
    predict = c_model(tensor_crops) # [batch_size, n_classes]

    if predict.size(0) > 1: # если птиц много - возвращаем по самому вероятному виду для каждого бокса
        predict_class = torch.argmax(predict, dim=1) # индекс самого вероятного класса для каждой птицы
        predict_probs = torch.softmax(predict, dim=1) # вероятности по всем классам
        top_probs = predict_probs.max(dim=1).values # вероятность топ-1 для каждой птицы

        res_str = "Птицы на фото:"
        for i in range(predict.size(0)):
            class_idx = predict_class[i].item()
            prob = top_probs[i].item()
            species_name = classes[class_idx]
            res_str += f"\n{species_name} — {prob * 100:.2f}%"

    else: # если птица одна - возвращаем до 5 видов с их вероятностями
        top5_cls, top5_cls_idx = torch.topk(predict, k=5, dim=1)
        top5_cls_idx = top5_cls_idx.flatten()
        top5_probs = torch.softmax(top5_cls, dim=1).flatten() # вероятности классов

        species = dict()
        for i in range(top5_cls_idx.size(0)):
            species[classes[top5_cls_idx[i]]] = top5_probs[i]
        res_str = "Птица на фото: \n" + "\n".join(
            f"{s} — {p * 100:.2f}%" 
            for s, p in species.items() 
            if (p > 1e-2)
        )
    return res_str


def init_model(n_classes, device="cpu"):
    model: nn.Module = timm.create_model(model_name="tf_efficientnet_b0")
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(model.classifier.in_features, n_classes)
    )
    model = model.to(device, dtype=torch.float32)

    state_dict: dict = torch.load(CLASSIFICATION_MODEL_PATH, map_location=device)
    is_strict = True

    if device == "cpu":
        # удаление префикса для загрузки по соответствующим ключам
        state_dict = {
            str.removeprefix(name, "_orig_mod."): param 
            for name, param in state_dict.items()
        }
        is_strict = False # количество ключей разное в скомпилированной и обычной модели
    else:
        model = torch.compile(model, dynamic=False, backend="cudagraphs") # обученная модель скомпилирована

    model.load_state_dict(state_dict, strict=is_strict)

    model.eval()
    model.requires_grad_(False)
    return model


# local example
if __name__ == "__main__":
    import pickle

    examples = (
        "reports/singlebird_example.png", 
        "reports/multibirds_example.png", 
        "reports/multispecies_example.png"
    )

    with open("./variables/classes.pkl", "rb") as f:
        classes = pickle.load(f)

    detection_model = YOLO(Config.DETECTION_MODEL_PATH).to(DEVICE)
    classification_model = init_model(
        n_classes=len(classes), 
        device=DEVICE
    )

    for img_path in examples:
        res = bird_identify(img_path, detection_model, classification_model, classes)
        print(res)
        print()