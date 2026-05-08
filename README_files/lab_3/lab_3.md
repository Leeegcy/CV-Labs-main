# Мари Омар Абдельазиз, 8Е21

# Лабораторная работа №3. Работа с видеопотоком

Цель: Научится анализировать видео поток.
Ход работы: получить видеопоток с Web камеры и определить перемещающийся в кадре объект.
Порядок работы:
1.	Реализуйте получение данных с Web камеры
2.	Реализуйте алгоритм вычитания фона
3.	Реализуйте определение движущегося предмета
4.	Постройте траекторию движения объекта.
5.	Проведите тестирование на тестовом видео. (возьмите видео у преподавателя.

Проверка работоспособности: будет осуществляться на специальном видео, предоставленном преподавателем. Траектория движения, для которых недоступна.

Основные ограничения: нельзя использовать готовые функции библиотек по обработке изображений. Для визуализации и получения изображений с камеры можно использовать любую библиотеку, например, OpenCV или OpenCL. В качестве языков программирование возможно использование, как C++, так Python, Java, C# и д.р., то есть ограничений на язык программирования нет.



```python
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
from IPython.display import clear_output

%matplotlib inline
```

### 2.1 Получение видеопотока

Работа с видео в компьютерном зрении — это, по сути, работа с последовательностью изображений (кадров), сменяющих друг друга с определенной частотой (FPS).

В данном разделе мы реализуем механизм захвата видеопотока. Согласно заданию, мы можем использовать как Web-камеру в реальном времени, так и заранее записанный тестовый видеофайл. Для обработки мы будем считывать кадры по одному, переводить их в оттенки серого и подготавливать для алгоритма вычитания фона.

**Основные этапы:**
1. Инициализация захвата видео через `cv2.VideoCapture`.
2. Чтение метаданных (ширина, высота, количество кадров).
3. Извлечение первого кадра для инициализации модели фона.


```python
video_path = "track_trim.mp4"

cap = cv2.VideoCapture(video_path)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Ошибка: Не удалось открыть видео файл!")
else:
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"Характеристики видео: {width}x{height}, FPS: {fps}")

    ret, frame = cap.read()
    if ret:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        plt.figure(figsize=(8, 5))
        plt.imshow(frame_rgb)
        plt.title("Первый кадр видеопотока")
        plt.axis('off')
        plt.show()
    
    cap.release()
```

    Характеристики видео: 1280x720, FPS: 30.071030436251803
    


    
![png](output_8_1.png)
    


### 2.2 Реализация алгоритма вычитания фона (Background Subtraction)

В этом разделе мы реализуем алгоритм выделения движущихся объектов полностью вручную, используя матричные операции NumPy.

**Математическая модель алгоритма:**
1. **Построение модели фона (Background Modeling):** Мы считываем первые $N$ кадров видео (например, 50 кадров) и вычисляем медианное значение для каждого пикселя во времени. Медианный фильтр надежно отсекает случайные шумы и кратковременные движения, формируя "чистое" изображение статического фона.
2. **Абсолютная разность:** Для текущего кадра вычисляется разность: $Diff = |I_{current} - I_{background}|$.
3. **Пороговая бинаризация (Thresholding):** Применяется жесткий порог $T$. Если значение разности больше порога, пиксель считается движущимся объектом (255 - белый), иначе — фоном (0 - черный).


```python

cap = cv2.VideoCapture(video_path)
frames_for_bg = 150 
bg_frames = []

for i in range(frames_for_bg):
    ret, frame = cap.read()
    if not ret:
        break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bg_frames.append(gray)

print("Вычисление медианной модели фона (это может занять пару секунд)...")

bg_model = np.median(bg_frames, axis=0).astype(np.uint8)


for _ in range(30):
    cap.read()

ret, current_frame = cap.read()
cap.release() 

if ret:
    current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
    
    
    
    diff = np.abs(current_gray.astype(float) - bg_model.astype(float))
    
    
    THRESHOLD = 40  
    binary_mask = np.zeros_like(diff, dtype=np.uint8)
    binary_mask[diff > THRESHOLD] = 255
    
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    axes[0, 0].imshow(bg_model, cmap='gray')
    axes[0, 0].set_title('Шаг 1: Модель фона (Медиана)')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(current_gray, cmap='gray')
    axes[0, 1].set_title('Шаг 2: Текущий кадр (Grayscale)')
    axes[0, 1].axis('off')
    
    
    axes[1, 0].imshow(diff, cmap='hot')
    axes[1, 0].set_title('Шаг 3: Абсолютная разность (Тепловая карта)')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(binary_mask, cmap='gray')
    axes[1, 1].set_title(f'Шаг 4: Бинарная маска (Порог = {THRESHOLD})')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.show()
else:
    print("Ошибка: Видео закончилось раньше, чем ожидалось.")
```

    Вычисление медианной модели фона (это может занять пару секунд)...
    


    
![png](output_12_1.png)
    


### 2.3 Определение движущегося предмета (Морфология и Поиск объектов)

Полученная на предыдущем шаге бинарная маска содержит шумы: "дырки" внутри объекта (из-за совпадения цвета объекта с фоном) и мелкий шум вокруг. Для устранения этих дефектов и точного определения границ объекта мы применим следующий конвейер:

1. **Морфологические операции (Эрозия и Дилатация):** Мы реализуем их вручную через скользящие окна NumPy (`np.lib.stride_tricks.sliding_window_view`), что обеспечивает высокую скорость.
2. **Поиск связных компонент (BFS):** Для локализации объекта мы используем алгоритм поиска в ширину (Breadth-First Search). Алгоритм найдет все "пятна" (blobs) на маске.
3. **Фильтрация и Bounding Box:** Мы выберем самую большую связную компоненту (наш движущийся объект), найдем её центроид и опишем ограничивающим прямоугольником (Bounding Box).


```python
from numpy.lib.stride_tricks import sliding_window_view


def manual_dilation(img, kernel_size=5):

    pad = kernel_size // 2
    padded = np.pad(img, pad, mode='constant', constant_values=0)
    windows = sliding_window_view(padded, (kernel_size, kernel_size))
    return windows.max(axis=(2, 3))

def manual_erosion(img, kernel_size=5):
    pad = kernel_size // 2
    padded = np.pad(img, pad, mode='constant', constant_values=255)
    windows = sliding_window_view(padded, (kernel_size, kernel_size))
    return windows.min(axis=(2, 3))


cleaned_mask = manual_erosion(binary_mask, kernel_size=11)
cleaned_mask = manual_dilation(cleaned_mask, kernel_size=11)


def find_largest_blob_bfs(binary_img):
    """Находит самую большую связную группу белых пикселей"""
    
    active_pixels = np.argwhere(binary_img == 255)
    active_set = set(map(tuple, active_pixels))
    
    best_blob = []
    
    while active_set:
        start_node = active_set.pop()
        queue = [start_node]
        current_blob = [start_node]
        
        head = 0
        while head < len(queue):
            r, c = queue[head]
            head += 1
            
            
            for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
                nr, nc = r + dr, c + dc
                if (nr, nc) in active_set:
                    active_set.remove((nr, nc))
                    queue.append((nr, nc))
                    current_blob.append((nr, nc))
                    
        
        if len(current_blob) > len(best_blob):
            best_blob = current_blob
            
    return np.array(best_blob)

print("Запуск BFS для поиска движущегося объекта...")
car_blob = find_largest_blob_bfs(cleaned_mask)


result_frame = current_frame.copy()
result_frame_rgb = cv2.cvtColor(result_frame, cv2.COLOR_BGR2RGB)

if len(car_blob) > 50: 
    
    min_y, min_x = np.min(car_blob, axis=0)
    max_y, max_x = np.max(car_blob, axis=0)
    
    
    centroid_y = int(np.mean(car_blob[:, 0]))
    centroid_x = int(np.mean(car_blob[:, 1]))
    
    
    cv2.rectangle(result_frame_rgb, (min_x, min_y), (max_x, max_y), (0, 255, 0), 3)
    
    
    cv2.circle(result_frame_rgb, (centroid_x, centroid_y), 5, (255, 0, 0), -1)
    print(f"Объект найден! Центроид: X={centroid_x}, Y={centroid_y}")
else:
    print("Объект не найден или слишком мал.")


fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].imshow(cleaned_mask, cmap='gray')
axes[0].set_title('Маска после Морфологии (Эрозия + Дилатация)')
axes[0].axis('off')

axes[1].imshow(result_frame_rgb)
axes[1].set_title('Обнаруженный объект (Bounding Box + Центроид)')
axes[1].axis('off')

plt.tight_layout()
plt.show()
```

    Запуск BFS для поиска движущегося объекта...
    Объект найден! Центроид: X=229, Y=294
    


    
![png](output_16_1.png)
    


### 2.4 Построение траектории движения объекта

На заключительном этапе мы объединяем все разработанные алгоритмы (вычитание фона, морфология, BFS) в единый конвейер (pipeline) для обработки всего видеопотока кадр за кадром.

**Алгоритм построения траектории:**
1. На каждом кадре мы определяем центроид движущегося объекта.
2. Сохраняем координаты центроида в глобальный массив (историю движения).
3. Соединяем последовательные точки центроидов линиями для визуализации пути.

**Алгоритм Брезенхема (Bresenham's Line Algorithm):**
В соответствии с требованиями ручной реализации, для отрисовки линий траектории мы отказываемся от `cv2.line` и реализуем алгоритм Брезенхема. Это классический алгоритм растровой машинной графики, который определяет, какие пиксели нужно закрасить, чтобы сформировать прямую линию между двумя заданными точками, используя только операции сложения и вычитания целых чисел.

Результат обработки сохраняется в новый видеофайл для демонстрации работы системы.


```python

def draw_line_bresenham(img, pt1, pt2, color=(0, 255, 255), thickness=2):
    """Отрисовка линии по алгоритму Брезенхема (замена cv2.line)"""
    x1, y1 = pt1
    x2, y2 = pt2
    
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    sx = 1 if x1 < x2 else -1
    sy = 1 if y1 < y2 else -1
    err = dx - dy

    while True:
        
        if 0 <= y1 < img.shape[0] and 0 <= x1 < img.shape[1]:
            
            for i in range(-thickness//2, thickness//2 + 1):
                for j in range(-thickness//2, thickness//2 + 1):
                    if 0 <= y1+i < img.shape[0] and 0 <= x1+j < img.shape[1]:
                        img[y1+i, x1+j] = color

        if x1 == x2 and y1 == y2:
            break
            
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x1 += sx
        if e2 < dx:
            err += dx
            y1 += sy


cap = cv2.VideoCapture(video_path)


width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))


fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out_video = cv2.VideoWriter('output_trajectory.mp4', fourcc, fps, (width, height))

trajectory_points = [] 
frame_count = 0

print(f"Начинаем обработку видео ({total_frames} кадров)...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
        
    frame_count += 1
    if frame_count % 20 == 0:
        print(f"Обработано кадров: {frame_count}/{total_frames}")

    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    diff = np.abs(gray.astype(float) - bg_model.astype(float))
    
    
    binary_mask = np.zeros_like(diff, dtype=np.uint8)
    binary_mask[diff > 30] = 255
    
    
    cleaned = manual_dilation(binary_mask, kernel_size=9)
    cleaned = manual_erosion(cleaned, kernel_size=5)
    
    
    car_blob = find_largest_blob_bfs(cleaned)
    
    result_frame = frame.copy()
    
    
    if len(car_blob) > 100: #
        min_y, min_x = np.min(car_blob, axis=0)
        max_y, max_x = np.max(car_blob, axis=0)
        
        centroid_y = int(np.mean(car_blob[:, 0]))
        centroid_x = int(np.mean(car_blob[:, 1]))
        
        
        trajectory_points.append((centroid_x, centroid_y))
        
        
        cv2.rectangle(result_frame, (min_x, min_y), (max_x, max_y), (0, 255, 0), 2)
        cv2.circle(result_frame, (centroid_x, centroid_y), 5, (0, 0, 255), -1)

    
    for i in range(1, len(trajectory_points)):
        pt1 = trajectory_points[i-1]
        pt2 = trajectory_points[i]
        draw_line_bresenham(result_frame, pt1, pt2, color=(0, 255, 255), thickness=3)
        
    
    out_video.write(result_frame)

cap.release()
out_video.release()
print("Готово! Результат сохранен в файл 'output_trajectory.mp4'.")
```

    Начинаем обработку видео (881 кадров)...
    Обработано кадров: 20/881
    Обработано кадров: 40/881
    Обработано кадров: 60/881
    Обработано кадров: 80/881
    Обработано кадров: 100/881
    Обработано кадров: 120/881
    Обработано кадров: 140/881
    Обработано кадров: 160/881
    Обработано кадров: 180/881
    Обработано кадров: 200/881
    Обработано кадров: 220/881
    Обработано кадров: 240/881
    Обработано кадров: 260/881
    Обработано кадров: 280/881
    Обработано кадров: 300/881
    Обработано кадров: 320/881
    Обработано кадров: 340/881
    Обработано кадров: 360/881
    Обработано кадров: 380/881
    Обработано кадров: 400/881
    Обработано кадров: 420/881
    Обработано кадров: 440/881
    Обработано кадров: 460/881
    Обработано кадров: 480/881
    Обработано кадров: 500/881
    Обработано кадров: 520/881
    Обработано кадров: 540/881
    Обработано кадров: 560/881
    Обработано кадров: 580/881
    Обработано кадров: 600/881
    Обработано кадров: 620/881
    Обработано кадров: 640/881
    Обработано кадров: 660/881
    Обработано кадров: 680/881
    Обработано кадров: 700/881
    Обработано кадров: 720/881
    Обработано кадров: 740/881
    Обработано кадров: 760/881
    Обработано кадров: 780/881
    Обработано кадров: 800/881
    Обработано кадров: 820/881
    Обработано кадров: 840/881
    Обработано кадров: 860/881
    Обработано кадров: 880/881
    Готово! Результат сохранен в файл 'output_trajectory.mp4'.
    
