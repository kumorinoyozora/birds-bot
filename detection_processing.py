from PIL import Image
import os
from ultralytics import YOLO
from tqdm import tqdm
import time
import multiprocessing as mp

from config import Config


def crop_box(image: Image.Image, box, i: int):
    x1, y1, x2, y2 = map(int, box)

    # соотношение сторон
    box_w = x2 - x1
    box_h = y2 - y1
    side = max(box_w, box_h)

    pad_left = (side - box_w) // 2
    pad_right = side - box_w - pad_left
    pad_top = (side - box_h) // 2
    pad_bottom = side - box_h - pad_top

    x1 = max(0, x1 - pad_left)
    y1 = max(0, y1 - pad_top)
    x2 = min(image.width, x2 + pad_right)
    y2 = min(image.height, y2 + pad_bottom)

    final_w = x2 - x1
    final_h = y2 - y1
    if final_h != final_w:
        side = max(final_w, final_h)
        dx = (side - final_w) // 2
        dy = (side - final_h) // 2

        x1 = max(0, x1 - dx)
        y1 = max(0, y1 - dy)
        x2 = min(image.width, x2 + (side - final_w - dx))
        y2 = min(image.height, y2 + (side - final_h - dy))
    
    # размер
    target_pre_crop = 256
    final_crop = 224
    scale_factor = 1.15 # target_pre_crop / final_crop
    min_box_size = min(x2 - x1, y2 - y1)
    if min_box_size <= final_crop:
        pad_per_side = int((target_pre_crop - min_box_size) / 2)
    else:
        pad_per_side = int(min_box_size * (scale_factor - 1) / 2)
    
    x1 = max(0, x1 - pad_per_side)
    y1 = max(0, y1 - pad_per_side)
    x2 = min(image.width,  x2 + pad_per_side)
    y2 = min(image.height, y2 + pad_per_side)

    crop = image.crop(box=(x1, y1, x2, y2))
    return crop


def species_processing(args):
    root_dir, new_dir, class_name, confidence_threshold, model_path = args

    model = YOLO(model_path) # class 14: 'bird'

    class_dir = os.path.join(root_dir, class_name)
    new_class_dir = os.path.join(new_dir, class_name)
    os.makedirs(new_class_dir, exist_ok=True)

    processed = 0
    created = 0

    images = [f for f in os.listdir(class_dir) if f.lower().endswith((".png", ".jpg"))]

    for img_name in images:
        img_path = os.path.join(class_dir, img_name)
        new_img_path = os.path.join(new_class_dir, img_name)

        image = Image.open(img_path).convert("RGB")

        results = model(img_path, conf=confidence_threshold, verbose=False)

        processed += 1

        if len(results[0].boxes) == 0:
            continue
            image.save(new_img_path) # или сохранить

        for i, box in enumerate(results[0].boxes.xyxy): # [x1, y1, x2, y2]
            crop = crop_box(image, box, i)
            crop.save(f"{new_img_path.split(".")[0]}_{i}.jpg")

            created += 1
    return processed, created


def main():
    start_time = time.time()

    model_path = Config.DETECTION_MODEL_PATH
    confidence_threshold = 0.5

    root_dir = os.path.abspath("./data")
    new_dir = os.path.join(os.path.dirname(root_dir), "clean_data")
    os.makedirs(new_dir, exist_ok=True)

    classes = [d for d in os.listdir(root_dir)]
    print(f"Найдено классов: {len(classes)}")

    num_processes = 4
    print(f"Запуск {num_processes} процессов")

    tasks = [
        (root_dir, new_dir, class_name, confidence_threshold, model_path)
        for class_name in classes
    ]

    with mp.Pool(processes=num_processes) as pool:
        results = list(tqdm(
            pool.imap(species_processing, tasks),
            total=len(tasks),
            desc="Обработка видов",
            unit="species"
        ))

    total_processed = sum(p for p, c in results)
    total_created = sum(c for p, c in results)

    print(f"\nГотово за {time.time() - start_time:.1f} сек")
    print(f"Обработано изображений : {total_processed}")
    print(f"Создано кропов         : {total_created}")
    print(f"Папка с результатом     : {new_dir}")


if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()