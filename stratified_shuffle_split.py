import os
import random
import shutil


def split_dataset(
    root_dir,
    min_samples = 0,
    train_ratio = 0.7,
    random_seed = 42
):
    root_dir = os.path.abspath(root_dir)

    new_dir = os.path.join(os.path.dirname(root_dir), "stratified_data")
    os.makedirs(new_dir, exist_ok=True)

    train_dir = os.path.join(new_dir, "train")
    val_dir = os.path.join(new_dir, "val")

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    random.seed(random_seed)

    stats = list()
    not_included = list()

    for class_name in os.listdir(root_dir):
        class_dir = os.path.join(root_dir, class_name)
        images = [os.path.join(class_dir, img_name) for img_name in os.listdir(class_dir)]

        n_img = len(images)
        if n_img < min_samples:
            not_included.append(class_name)
            continue

        random.shuffle(images)

        if n_img == 1:
            n_train = 1
            n_val = 0
        else:
            n_train = max(1, int(n_img * train_ratio))
            n_val = n_img - n_train
            if n_val == 0: # n >= 2
                n_val = 1
                n_train = n_img - 1

        train_imgs = images[:n_train]
        val_imgs = images[n_train:]

        train_class_dir = os.path.join(train_dir, class_name)
        val_class_dir = os.path.join(val_dir, class_name)
        os.mkdir(train_class_dir)
        os.mkdir(val_class_dir)

        for img in train_imgs:
            shutil.copy2(img, train_class_dir)
        for img in val_imgs:
            shutil.copy2(img, val_class_dir)

        stats.append((class_name, n_img, len(train_imgs), len(val_imgs)))

    # вывод статистики
    print(f"{'класс':<35} всего  train  val   val%")
    print("-" * 60)
    for name, total, tr, va in sorted(stats, key=lambda x: x[0]):
        val_pct = f"{va/total:.0%}" if total > 0 else "-"
        print(f"{name:<35} {total:5}  {tr:5}  {va:4}  {val_pct:>4}")
    
    total_files = sum(t for _,t,_,_ in stats)
    total_train = sum(tr for _,_,tr,_ in stats)
    print(f"\nВсего: {total_files:,} файлов")
    print(f"train: {total_train:,}  ({total_train/total_files:.1%})")
    print(f"  val: {total_files - total_train:,}  ({(total_files - total_train)/total_files:.1%})")
    print(f"Пропущены классы: {not_included}")


if __name__ == "main":
    split_dataset("./clean_data", min_samples=10, train_ratio=0.7, random_seed=42)


# Всего: 27,901 файлов
# train: 19,422  (69.6%)
#   val: 8,479  (30.4%)
# Пропущены классы: [
#     'Белокрылый клёст, Loxia leucoptera', 
#     'Беркут, Aquila chrysaetos', 
#     'Большая выпь, Botaurus stellaris', 
#     'Вальдшнеп, Scolopax rusticola', 
#     'Водяной пастушок, Rallus aquaticus', 
#     'Глухарь, Tetrao urogallus', 
#     'Домовый сыч, Athene noctua', 
#     'Козодой, Caprimulgus europaeus', 
#     'Краснозобая гагара, Gavia stellata', 
#     'Лапландский подорожник, Calcarius lapponicus', 
#     'Луговая тиркушка, Glareola pratincola', 
#     'Малая белая цапля, Egretta garzetta', 
#     'Малый веретенник, Limosa lapponica', 
#     'Морской песочник, Calidris maritima', 
#     'Мохноногий сыч, Aegolius funereus', 
#     'Оляпка, Cinclus cinclus', 
#     'Орёл-могильник, Aquila heliaca', 
#     'Пеночка-зарничка, Phylloscopus inornatus', 
#     'Перепел, Coturnix coturnix', 
#     'Пестроносая крачка, Thalasseus sandvicensis', 
#     'Пискулька, Anser erythropus', 
#     'Розовый пеликан, Pelecanus onocrotalus', 
#     'Серая неясыть, Strix aluco', 
#     'Сибирская завирушка, Prunella montanella', 
#     'Синьга, Melanitta nigra', 
#     'Турпан, Melanitta fusca', 
#     'Фазан, Phasianus colchicus', 
#     'Черноголовая чайка, Ichthyaetus melanocephalus', 
#     'Черноголовый чекан, Saxicola rubicola'
# ]
