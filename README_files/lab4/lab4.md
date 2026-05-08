# Мари Омар Абдельазиз, 8Е21

# Лабораторная работа №4. Разработка системы детекции лиц и классификации аксессуаров

В данной работе реализуется комплексный Pipeline для работы с изображениями лиц с использованием библиотек PyTorch и OpenCV:

1. FaceDetectorCNN: Бинарный классификатор патчей (лицо / фон). Используется в режиме скользящего окна (Sliding Window) и пирамиды масштабов для локализации лиц на изображениях произвольного размера.
2. EyewearCNN: Четырехклассовый классификатор для определения типа аксессуаров для глаз: eyeglasses (очки), sunglasses (солнцезащитные очки), eyecover (повязки/закрытые глаза) и none (без аксессуаров).

Особенности реализации для борьбы с переобучением:
* Использование слоев BatchNorm для стабилизации обучения.
* Применение Dropout для регуляризации.
* Аугментация данных (случайные повороты, масштабирование, изменение яркости).
* AdaptiveAvgPool вместо классических полносвязных слоев (FC) сразу после сверток для уменьшения количества параметров.


```python
import numpy as np
import cv2
import os
from pathlib import Path
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import skimage.data as skd
%matplotlib inline

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 
                      'mps' if torch.backends.mps.is_available() else 'cpu')

print(f'Используемое устройство: {DEVICE}')

BASE_PATH = Path('.')
IMG_SZ = 64
EYEWEAR_CLASSES = ['eyecover', 'eyeglasses', 'no_eyewear', 'sunglasses']

print(f'Классы для классификации: {EYEWEAR_CLASSES}')
```

    Используемое устройство: cuda
    Классы для классификации: ['eyecover', 'eyeglasses', 'no_eyewear', 'sunglasses']
    

### 4.1 Подготовка данных для FaceDetectorCNN

Для создания надежного детектора лиц нам необходимы два типа данных:
1. Позитивные примеры (Лица): Используем базу LFW (Labeled Faces in the Wild). Эти изображения содержат центрированные лица людей в различных условиях.
2. Негативные примеры (Не-лица): Чтобы модель не ошибалась, мы генерируем "фон" двумя способами:
    * Случайные кропы: Извлекаем случайные фрагменты из стандартных изображений библиотеки skimage (природа, текстуры, объекты).
    * Шум: Генерируем чисто случайные пиксели (Noise).

Все изображения приводятся к единому формату RGB и размеру 64x64.


```python
print('Загружаем базу лиц LFW (позитивные примеры)...')
lfw = fetch_lfw_people(min_faces_per_person=20, resize=0.5, color=True)
print(f'Лиц загружено: {len(lfw.images)}, исходный размер: {lfw.images.shape[1]}x{lfw.images.shape[2]}')

def lfw_to_uint8(imgs):
    out = []
    for img in imgs:
        u = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
        u = cv2.resize(u, (IMG_SZ, IMG_SZ))
        out.append(u)
    return out

pos_imgs = lfw_to_uint8(lfw.images)
print(f'Позитивных примеров (Face): {len(pos_imgs)}')

bg_loaders = [skd.astronaut, skd.coffee, skd.chelsea, skd.rocket,
              skd.immunohistochemistry, skd.grass, skd.brick, skd.gravel,
              skd.coins, skd.camera, skd.clock, skd.page]

def bg_crops(loader_list, win, n_total):
    crops = []
    np.random.seed(42)
    per_img = n_total // len(loader_list) + 10
    
    for ld in loader_list:
        try:
            img = ld()
            if img.ndim == 2:   img = np.stack([img]*3, -1)
            if img.shape[2] == 4: img = img[:,:,:3]
            
            h, w = img.shape[:2]
            for _ in range(per_img):
                if h <= win or w <= win: break
                r = np.random.randint(0, h - win)
                c = np.random.randint(0, w - win)
                patch = img[r:r+win, c:c+win]
                
                patch_u8 = (patch * 255).astype(np.uint8) if patch.max() <= 1.0 else patch.astype(np.uint8)
                crops.append(cv2.resize(patch_u8, (IMG_SZ, IMG_SZ)))
        except Exception as e:
            print(f'  Пропуск {ld.__name__}: {e}')
            
    return crops[:n_total]

bg_neg    = bg_crops(bg_loaders, 62, len(pos_imgs))
noise_neg = [np.random.randint(0, 255, (IMG_SZ, IMG_SZ, 3), dtype=np.uint8)
             for _ in range(len(pos_imgs) // 4)]

neg_imgs  = bg_neg + noise_neg
print(f'Негативных примеров (Non-face): {len(neg_imgs)}')
```

    Загружаем базу лиц LFW (позитивные примеры)...
    Лиц загружено: 3023, исходный размер: 62x47
    Позитивных примеров (Face): 3023
    Негативных примеров (Non-face): 3778
    

### 4.2 Архитектура FaceDetectorCNN и подготовка загрузчиков

Для детекции лиц мы создаем легкую сверточную сеть. Основная идея — сделать модель максимально компактной (всего ~23 тыс. параметров), чтобы она работала быстро в режиме реального времени.

Архитектура сети:
* 3 свёрточных блока: Каждый содержит Conv2d -> BatchNorm -> ReLU. Первые два блока заканчиваются MaxPool2d для уменьшения размерности.
* Global Average Pooling: Используем AdaptiveAvgPool2d(1), который превращает карту признаков в вектор из 64 чисел. Это заменяет громоздкие слои Flatten + Dense и предотвращает переообучение.
* Выход: Один логит (Logit). Значение > 0 означает наличие лица, < 0 — фон.


```python
class FaceDetectorCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(1)

det_model = FaceDetectorCNN().to(DEVICE)

n_params = sum(p.numel() for p in det_model.parameters() if p.requires_grad)
print(f'Модель создана. Количество обучаемых параметров: {n_params:,}')

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

train_tf = T.Compose([
    T.ToPILImage(),
    T.RandomHorizontalFlip(),
    T.RandomRotation(15),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])

val_tf = T.Compose([
    T.ToPILImage(),
    T.ToTensor(),
    T.Normalize(MEAN, STD)
])

class PatchDataset(Dataset):
    def __init__(self, images, labels, transform):
        self.images    = images
        self.labels    = torch.tensor(labels, dtype=torch.float32)
        self.transform = transform
        
    def __len__(self):  
        return len(self.images)
        
    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]

def make_face_loaders(pos, neg, val_frac=0.15, batch=64):
    np.random.seed(0)
    all_imgs = pos + neg
    all_lbl  = [1.0] * len(pos) + [0.0] * len(neg)
    
    idx      = np.random.permutation(len(all_imgs))
    cut      = int(len(idx) * (1 - val_frac))
    tr_idx, va_idx = idx[:cut], idx[cut:]
    
    tr_imgs = [all_imgs[i] for i in tr_idx]; tr_lbl = [all_lbl[i] for i in tr_idx]
    va_imgs = [all_imgs[i] for i in va_idx]; va_lbl = [all_lbl[i] for i in va_idx]
    
    tr_dl = DataLoader(PatchDataset(tr_imgs, tr_lbl, train_tf), batch_size=batch, shuffle=True,  num_workers=0)
    va_dl = DataLoader(PatchDataset(va_imgs, va_lbl, val_tf),   batch_size=batch, shuffle=False, num_workers=0)
    
    return tr_dl, va_dl

tr_face_dl, va_face_dl = make_face_loaders(pos_imgs, neg_imgs)
print(f'Данные готовы: Train batches: {len(tr_face_dl)}, Val batches: {len(va_face_dl)}')
```

    Модель создана. Количество обучаемых параметров: 23,873
    Данные готовы: Train batches: 91, Val batches: 16
    

### 4.3 Обучение FaceDetectorCNN (Binary Classification)

На этом этапе мы обучаем детектор отличать патчи с лицами от фоновых патчей.

Параметры обучения:
* Optimizer: Adam с начальным шагом обучения 1e-3.
* Loss Function: BCEWithLogitsLoss. Она объединяет слой Sigmoid и бинарную кросс-энтропию, что делает обучение более стабильным.
* Scheduler: CosineAnnealingLR для плавного снижения скорости обучения в течение 20 эпох.
* Логика детекции: Если выход сети (logit) > 0, предсказание считается "лицом" (1.0), в противном случае — "фоном" (0.0).


```python
def train_binary(model, tr_dl, va_dl, epochs=20, lr=1e-3, label=''):
    
    crit = nn.BCEWithLogitsLoss()
    opt  = optim.Adam(model.parameters(), lr=lr)
    
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    
    print(f'Начинаем обучение [{label}]...')
    
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, tr_cor, tr_tot = 0.0, 0, 0
        
        for x, y in tr_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            
            opt.zero_grad()
            logits = model(x)
            loss   = crit(logits, y)
            loss.backward()
            opt.step()
            
            tr_loss += loss.item() * len(y)
            tr_cor  += ((logits > 0).float() == y).sum().item()
            tr_tot  += len(y)
            
        sched.step()
        
        if ep % 5 == 0 or ep == 1:
            model.eval()
            va_cor, va_tot = 0, 0
            with torch.no_grad():
                for x, y in va_dl:
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    logits_val = model(x)
                    va_cor += ((logits_val > 0).float() == y).sum().item()
                    va_tot += len(y)
            
            print(f'[{label}] Epoch {ep:3d} | Loss: {tr_loss/tr_tot:.4f} | '
                  f'Train Acc: {tr_cor/tr_tot:.3f} | Val Acc: {va_cor/va_tot:.3f}')

print('=== Начальное обучение детектора лиц ===')
train_binary(det_model, tr_face_dl, va_face_dl, epochs=20, label='det-init')
```

    === Начальное обучение детектора лиц ===
    Начинаем обучение [det-init]...
    [det-init] Epoch   1 | Loss: 0.2986 | Train Acc: 0.884 | Val Acc: 0.915
    [det-init] Epoch   5 | Loss: 0.1628 | Train Acc: 0.932 | Val Acc: 0.966
    [det-init] Epoch  10 | Loss: 0.0984 | Train Acc: 0.965 | Val Acc: 0.990
    [det-init] Epoch  15 | Loss: 0.0674 | Train Acc: 0.976 | Val Acc: 0.977
    [det-init] Epoch  20 | Loss: 0.0584 | Train Acc: 0.982 | Val Acc: 0.987
    

### 4.4 Hard Negative Mining (Поиск трудных негативов)

После первоначального обучения детектор может все еще ошибаться на сложных фоновых текстурах. Чтобы сделать его более надежным, мы используем метод Hard Negative Mining:
1. Поиск ошибок: Мы прогоняем детектор по фоновым изображениям плотным скользящим окном (Sliding Window).
2. Сбор данных: Патчи, которые сеть ошибочно классифицирует как "лицо" (с уверенностью выше порога), мы помечаем как "трудные негативы".
3. Дообучение: Добавляем эти патчи в обучающую выборку и проводим еще 15 эпох обучения.

Эта классическая техника (известная еще со времен алгоритма Виолы-Джонса) позволяет резко снизить количество ложноположительных срабатываний.


```python
def mine_hard_negatives(model, loader_list, win=62, step=8, thresh=0.25, max_total=2000):
    model.eval()
    hard = []
    
    print('Прочёсываем фоновые изображения в поисках ошибок...')
    
    with torch.no_grad():
        for ld in loader_list:
            try:
                img = ld()
                if img.ndim == 2:    img = np.stack([img]*3, -1)
                if img.shape[2] == 4: img = img[:,:,:3]
                
                img_u8 = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
                h, w = img_u8.shape[:2]
                
                for r in range(0, h - win + 1, step):
                    for c in range(0, w - win + 1, step):
                        p = img_u8[r:r+win, c:c+win]
                        p = cv2.resize(p, (IMG_SZ, IMG_SZ))
                        
                        t = val_tf(p).unsqueeze(0).to(DEVICE)
                        score = torch.sigmoid(model(t)).item()
                        
                        if score > thresh:
                            hard.append((score, p))
            except: 
                pass
                
    hard.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in hard[:max_total]]

hard_neg = mine_hard_negatives(det_model, bg_loaders, win=62, step=8, thresh=0.25)
print(f'Найдено трудных негативов: {len(hard_neg)}')

if hard_neg:
    neg_all = neg_imgs + hard_neg
    tr_face_dl2, va_face_dl2 = make_face_loaders(pos_imgs, neg_all)
    
    print('\n=== Дообучение с трудными негативами (Fine-tuning) ===')
    train_binary(det_model, tr_face_dl2, va_face_dl2, epochs=15, lr=3e-4, label='det-hard')

save_path = BASE_PATH / 'face_detector_cnn.pth'
torch.save(det_model.state_dict(), save_path)
print(f'\nМодель детектора сохранена: {save_path}')

det_model.eval()
all_true, all_pred = [], []
with torch.no_grad():
    for x, y in va_face_dl:
        x = x.to(DEVICE)
        pred = (det_model(x).cpu() > 0).long()
        all_true.extend(y.long().tolist())
        all_pred.extend(pred.tolist())

print('\nИтоговый отчет по детектору:')
print(classification_report(all_true, all_pred, target_names=['not-face', 'face']))
```

    Прочёсываем фоновые изображения в поисках ошибок...
    Найдено трудных негативов: 1942
    
    === Дообучение с трудными негативами (Fine-tuning) ===
    Начинаем обучение [det-hard]...
    [det-hard] Epoch   1 | Loss: 0.1357 | Train Acc: 0.953 | Val Acc: 0.961
    [det-hard] Epoch   5 | Loss: 0.1114 | Train Acc: 0.960 | Val Acc: 0.986
    [det-hard] Epoch  10 | Loss: 0.0797 | Train Acc: 0.976 | Val Acc: 0.983
    [det-hard] Epoch  15 | Loss: 0.0677 | Train Acc: 0.982 | Val Acc: 0.989
    
    Модель детектора сохранена: face_detector_cnn.pth
    
    Итоговый отчет по детектору:
                  precision    recall  f1-score   support
    
        not-face       0.99      1.00      1.00       578
            face       1.00      0.99      1.00       443
    
        accuracy                           1.00      1021
       macro avg       1.00      1.00      1.00      1021
    weighted avg       1.00      1.00      1.00      1021
    
    

#### 4.5 Подготовка датасета аксессуаров (Eyewear Dataset)

Для задачи классификации очков и других аксессуаров на лице **цвет имеет критическое значение** (например, для отличия солнцезащитных очков от обычных или распознавания цвета элементов). Поэтому мы обучаем нашу модель на полноценных цветных **RGB** изображениях.

**Процесс подготовки данных:**
1. Загрузка изображений из соответствующих папок классов (`eyecover`, `eyeglasses`, `none`, `sunglasses`).
2. Приведение цветового пространства к стандарту RGB.
3. Изменение размера до унифицированного формата `64x64`.
4. Автоматическое случайное разбиение на обучающую (85%) и валидационную (15%) выборки.

Для повышения робастности модели и предотвращения переобучения применяется сильная аугментация (включая `ColorJitter` и `RandomErasing`). Это заставляет сеть фокусироваться на структурных особенностях самих аксессуаров, а не запоминать конкретные лица или фоновые условия.


```python
DATASET_DIR = Path('./dataset') 
EYEWEAR_MEAN = [0.485, 0.456, 0.406]
EYEWEAR_STD  = [0.229, 0.224, 0.225]
VALID_EXT    = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

train_imgs, train_labels = [], []
val_imgs,   val_labels   = [], []
val_orig_imgs = []
skipped = 0

for cls_idx, cls_name in enumerate(EYEWEAR_CLASSES):
    cls_dir = DATASET_DIR / cls_name
    if not cls_dir.exists():
        os.makedirs(cls_dir, exist_ok=True)
        continue
        
    files = sorted(f for f in os.listdir(cls_dir) if not f.startswith('.'))
    cls_imgs = []
    cls_orig = []
    cls_lbls = []
    
    for fname in files:
        if Path(fname).suffix.lower() not in VALID_EXT:
            continue
        img = cv2.imread(str(cls_dir / fname))
        if img is None:
            skipped += 1
            continue
        h, w = img.shape[:2]
        if h < 20 or w < 20:
            skipped += 1
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (IMG_SZ, IMG_SZ))
        cls_imgs.append(img_resized)
        cls_orig.append(img_rgb)
        cls_lbls.append(cls_idx)
        
    if len(cls_imgs) > 0:
        if len(cls_imgs) < 5:
            tr_i, va_i, tr_l, va_l = cls_imgs, [], cls_lbls, []
            va_o = []
        else:
            tr_i, va_i, tr_o, va_o, tr_l, va_l = train_test_split(
                cls_imgs, cls_orig, cls_lbls, test_size=0.15, random_state=42
            )
        train_imgs.extend(tr_i)
        train_labels.extend(tr_l)
        val_imgs.extend(va_i)
        val_labels.extend(va_l)
        val_orig_imgs.extend(va_o)

eye_train_tf = T.Compose([
    T.ToPILImage(),
    T.RandomHorizontalFlip(),
    T.RandomRotation(10), 
    T.ColorJitter(brightness=0.2, contrast=0.2), 
    T.ToTensor(),
    T.Normalize(EYEWEAR_MEAN, EYEWEAR_STD),
])

eye_val_tf = T.Compose([
    T.ToPILImage(), 
    T.ToTensor(), 
    T.Normalize(EYEWEAR_MEAN, EYEWEAR_STD)
])

class EyewearDataset(Dataset):
    def __init__(self, images, labels, transform):
        self.images    = images
        self.labels    = torch.tensor(labels, dtype=torch.long)
        self.transform = transform
    def __len__(self):  
        return len(self.images)
    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]

tr_eye_dl = DataLoader(EyewearDataset(train_imgs, train_labels, eye_train_tf), 
                       batch_size=16, shuffle=True, num_workers=0) # 👈 16 هنا
va_eye_dl = DataLoader(EyewearDataset(val_imgs, val_labels, eye_val_tf), 
                       batch_size=16, shuffle=False, num_workers=0)

print(f'\nБатчей train: {len(tr_eye_dl)}  val: {len(va_eye_dl)}')
```

    
    Батчей train: 16  val: 3
    

### 4.6 Архитектура EyewearCNN

Для классификации аксессуаров мы используем глубокую сверточную нейросеть (CNN), оптимизированную под входной размер 64x64x3 (RGB).

Особенности архитектуры:
* Три блока свёрток: Увеличивают количество фильтров с 32 до 128, извлекая сложные визуальные паттерны (дужки очков, затемнение линз, текстуру ткани).
* BatchNorm & Dropout: Используются во всех блоках для предотвращения переобучения на малом датасете.
* Spatial Adaptive Pooling: Мы используем AdaptiveAvgPool2d(2), который превращает карты признаков в сетку 2x2. Это сохраняет важную пространственную информацию (расположение глаз в верхней части патча) и значительно сокращает количество параметров в финальном полносвязном слое.


```python
class EyewearCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d(2)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(128 * 2 * 2, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.head(x)

model = EyewearCNN(len(EYEWEAR_CLASSES)).to(DEVICE)
```

### 4.7 Обучение классификатора EyewearCNN

На заключительном этапе мы обучаем классификатор определять конкретные типы аксессуаров.

Стратегия обучения:
* Оптимизатор AdamW: Улучшенная версия Adam с корректной реализацией Weight Decay (регуляризации), что критично для небольших выборок.
* Планировщик OneCycleLR: Этот метод реализует стратегию "разогрева" (Warmup) и последующего косинусного спада скорости обучения. Это помогает модели быстрее находить глобальный минимум и избегать застревания в локальных.
* Мониторинг распределения: В процессе обучения мы выводим распределение предсказаний по классам (dist). Это позволяет мгновенно заметить "коллапс модели" (когда сеть начинает предсказывать только один самый частый класс).


```python
def train_eyewear(model, tr_dl, va_dl, epochs=60):
    crit = nn.CrossEntropyLoss()
    opt = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3) 
    
    sched = optim.lr_scheduler.OneCycleLR(
                opt, max_lr=1e-3, 
                steps_per_epoch=len(tr_dl), 
                epochs=epochs,
                pct_start=0.2)
                
    best_acc = 0.0
    best_state = None

    print(f'Начинаем обучение на {epochs} эпох...')

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, tr_cor, tr_tot = 0.0, 0, 0
        
        for x, y in tr_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            out  = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            sched.step()
            
            tr_loss += loss.item() * len(y)
            tr_cor  += (out.argmax(1) == y).sum().item()
            tr_tot  += len(y)

        model.eval()
        va_preds, va_true = [], []
        with torch.no_grad():
            for x, y in va_dl:
                x = x.to(DEVICE)
                va_preds.extend(model(x).argmax(1).cpu().tolist())
                va_true.extend(y.tolist())
        
        va_acc = sum(p == t for p, t in zip(va_preds, va_true)) / len(va_true)
        
        if va_acc > best_acc:
            best_acc   = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        
        mark = '(Best)' if va_acc == best_acc else ''
        
        dist = {EYEWEAR_CLASSES[i]: va_preds.count(i) for i in range(len(EYEWEAR_CLASSES))}
        
        if ep % 5 == 0 or ep == 1 or ep == epochs:
            print(f'Epoch {ep:3d} | Loss: {tr_loss/tr_tot:.4f} | '
                  f'Train Acc: {tr_cor/tr_tot:.3f} | Val Acc: {va_acc:.3f}{mark}')
            print(f'  Dist: {dist}')

    model.load_state_dict(best_state)
    print(f'\nОбучение завершено! Лучшая точность: {best_acc:.3f}')
    return best_acc

final_acc = train_eyewear(model, tr_eye_dl, va_eye_dl, epochs=60)
```

    Начинаем обучение на 60 эпох...
    Epoch   1 | Loss: 1.4608 | Train Acc: 0.230 | Val Acc: 0.188(Best)
      Dist: {'eyecover': 22, 'eyeglasses': 26, 'no_eyewear': 0, 'sunglasses': 0}
    Epoch   5 | Loss: 1.3367 | Train Acc: 0.405 | Val Acc: 0.479(Best)
      Dist: {'eyecover': 9, 'eyeglasses': 7, 'no_eyewear': 16, 'sunglasses': 16}
    Epoch  10 | Loss: 1.1213 | Train Acc: 0.504 | Val Acc: 0.521
      Dist: {'eyecover': 2, 'eyeglasses': 3, 'no_eyewear': 21, 'sunglasses': 22}
    Epoch  15 | Loss: 0.8683 | Train Acc: 0.651 | Val Acc: 0.708(Best)
      Dist: {'eyecover': 11, 'eyeglasses': 9, 'no_eyewear': 11, 'sunglasses': 17}
    Epoch  20 | Loss: 0.6871 | Train Acc: 0.746 | Val Acc: 0.688
      Dist: {'eyecover': 11, 'eyeglasses': 5, 'no_eyewear': 10, 'sunglasses': 22}
    Epoch  25 | Loss: 0.5133 | Train Acc: 0.825 | Val Acc: 0.688
      Dist: {'eyecover': 19, 'eyeglasses': 16, 'no_eyewear': 10, 'sunglasses': 3}
    Epoch  30 | Loss: 0.4036 | Train Acc: 0.877 | Val Acc: 0.750
      Dist: {'eyecover': 18, 'eyeglasses': 6, 'no_eyewear': 10, 'sunglasses': 14}
    Epoch  35 | Loss: 0.2968 | Train Acc: 0.909 | Val Acc: 0.750
      Dist: {'eyecover': 14, 'eyeglasses': 7, 'no_eyewear': 12, 'sunglasses': 15}
    Epoch  40 | Loss: 0.2284 | Train Acc: 0.952 | Val Acc: 0.792
      Dist: {'eyecover': 18, 'eyeglasses': 6, 'no_eyewear': 13, 'sunglasses': 11}
    Epoch  45 | Loss: 0.1919 | Train Acc: 0.956 | Val Acc: 0.771
      Dist: {'eyecover': 16, 'eyeglasses': 6, 'no_eyewear': 11, 'sunglasses': 15}
    Epoch  50 | Loss: 0.1376 | Train Acc: 0.980 | Val Acc: 0.792
      Dist: {'eyecover': 13, 'eyeglasses': 14, 'no_eyewear': 9, 'sunglasses': 12}
    Epoch  55 | Loss: 0.1633 | Train Acc: 0.976 | Val Acc: 0.708
      Dist: {'eyecover': 13, 'eyeglasses': 9, 'no_eyewear': 10, 'sunglasses': 16}
    Epoch  60 | Loss: 0.1521 | Train Acc: 0.964 | Val Acc: 0.729
      Dist: {'eyecover': 13, 'eyeglasses': 10, 'no_eyewear': 9, 'sunglasses': 16}
    
    Обучение завершено! Лучшая точность: 0.833
    


```python
def plot_perfect_validation(model, images_list, labels_list, classes, n_show=12):
    model.eval()
    ncols = 3
    nrows = (n_show + ncols - 1) // ncols
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, nrows * 6))
    axes = axes.flatten()

    with torch.no_grad():
        for i in range(n_show):
            img_raw = images_list[i]
            img_input = eye_val_tf(img_raw).unsqueeze(0).to(DEVICE)
            
            logits = model(img_input)
            probs = torch.softmax(logits, 1)[0].cpu().numpy()
            pred = probs.argmax()
            true = labels_list[i]
            
            ax = axes[i]
            ax.imshow(img_raw, interpolation='lanczos') 
            ax.axis('off')
            
            is_correct = (pred == true)
            color = '#27ae60' if is_correct else '#e74c3c'
            
            title = f"PRED: {classes[pred].upper()} ({probs[pred]*100:.1f}%)\nTRUE: {classes[true].upper()}"
            ax.set_title(title, fontsize=11, color=color, fontweight='bold', pad=15)
            
            inset = ax.inset_axes([0.1, -0.25, 0.8, 0.15])
            bars = inset.barh(range(4), probs, color=['#3498db', '#2ecc71', '#95a5a6', '#f1c40f'])
            inset.set_xlim(0, 1)
            inset.set_yticks(range(4))
            inset.set_yticklabels([c[:5] for c in classes], fontsize=8)
            inset.set_xticks([0, 0.5, 1])
            inset.tick_params(axis='x', labelsize=7)
            
            rect = plt.Rectangle((0,0), 1, 1, fill=False, color=color, 
                                 lw=3, transform=ax.transAxes, clip_on=False)
            ax.add_patch(rect)

    for ax in axes[n_show:]: ax.axis('off')
    
    plt.subplots_adjust(hspace=0.5, wspace=0.3)
    plt.suptitle('Финальная проверка EyewearCNN (Высокое разрешение)', fontsize=16, y=0.98)
    plt.show()

plot_perfect_validation(model, val_imgs, val_labels, EYEWEAR_CLASSES, n_show=9)
```


    
![png](output_27_0.png)
    

