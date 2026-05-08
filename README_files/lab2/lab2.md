# Мари Омар Абдельазиз, 8Е21

# Лабораторная работа №2. Визуальная одометрия (навигация)

**Цель работы:** Разработать систему визуальной одометрии по группе фотографий, реализовав основные алгоритмы самостоятельно.


### 2.1 Загрузка изображений

Первым шагом в построении системы визуальной одометрии является загрузка последовательности кадров, снятых при перемещении камеры.


```python
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

%matplotlib inline

image_folder = "e:\\4-Четвертый курс\\Второй семестр\\CV\\Lab_2"

image_files = sorted([f for f in os.listdir(image_folder) if f.lower().endswith(('.jpg'))])[:8]

images_rgb = []
for file in image_files:
    full_path = os.path.join(image_folder, file)
    img = cv2.imread(full_path)
    if img is not None:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        images_rgb.append(img_rgb)

print(f"Успешно загружено изображений: {len(images_rgb)}")

if len(images_rgb) >= 2:
    f, axarr = plt.subplots(2,4, figsize = (12,6))

    axarr[0,0].imshow(images_rgb[0])
    axarr[0,1].imshow(images_rgb[1])
    axarr[0,2].imshow(images_rgb[2])
    axarr[0,3].imshow(images_rgb[3])

    axarr[1,0].imshow(images_rgb[4])
    axarr[1,1].imshow(images_rgb[5])
    axarr[1,2].imshow(images_rgb[6])
    axarr[1,3].imshow(images_rgb[7])
    
    plt.tight_layout()
    plt.show()
```

    Успешно загружено изображений: 8
    


    
![png](output_5_1.png)
    


### 2.2 Приведение к одинаковой яркости и перевод в Grayscale

Алгоритмы поиска ключевых точек (такие как детектор Харриса) работают с интенсивностью пикселей. Поэтому первым шагом является перевод цветных изображений в оттенки серого (Grayscale) с использованием математической формулы светимости: `Y = 0.299*R + 0.587*G + 0.114*B`.

Поскольку фотографии могли быть сделаны при разном или неравномерном освещении, нам необходимо нормализовать контраст. Для этого мы переиспользуем нашу собственную функцию эквализации гистограммы из Лабораторной работы №1


```python
def rgb_to_gray_manual(img_rgb):
    gray = np.dot(img_rgb[...,:3], [0.299, 0.587, 0.114])
    return gray.astype(np.uint8)

def apply_hist_equalization_manual(channel):
    hist = np.zeros(256, dtype=int)
    unique_vals, counts = np.unique(channel, return_counts=True)
    hist[unique_vals] = counts
    
    cdf = np.cumsum(hist)
    cdf_min = cdf[cdf > 0].min()
    total_pixels = channel.size
    
    cdf_normalized = np.round(((cdf - cdf_min) / (total_pixels - cdf_min)) * 255).astype(np.uint8)
    equalized_channel = cdf_normalized[channel]
    return equalized_channel

images_gray_eq = []

for img in images_rgb:
    gray = rgb_to_gray_manual(img)
    gray_eq = apply_hist_equalization_manual(gray)
    images_gray_eq.append(gray_eq.astype(float))

print("Все 8 изображений переведены в Grayscale и выравнены собственной функцией эквализации!")

fig, axarr = plt.subplots(2, 4, figsize=(12, 6))

axarr[0,0].imshow(images_gray_eq[0], cmap='gray')
axarr[0,1].imshow(images_gray_eq[1], cmap='gray')
axarr[0,2].imshow(images_gray_eq[2], cmap='gray')
axarr[0,3].imshow(images_gray_eq[3], cmap='gray')

axarr[1,0].imshow(images_gray_eq[4], cmap='gray')
axarr[1,1].imshow(images_gray_eq[5], cmap='gray')
axarr[1,2].imshow(images_gray_eq[6], cmap='gray')
axarr[1,3].imshow(images_gray_eq[7], cmap='gray')

for ax in axarr.flat:
    ax.axis('off')

plt.tight_layout()
plt.show()
```

    Все 8 изображений переведены в Grayscale и выравнены собственной функцией эквализации!
    


    
![png](output_9_1.png)
    


### 2.3 Найти ключевые точки (Детектор Харриса)

Для нахождения ключевых точек мы реализуем алгоритм Харриса (Harris Corner Detector) вручную. Этот метод позволяет найти "углы" — области изображения, в которых интенсивность резко меняется во всех направлениях.

**Математическая модель алгоритма:**
1. **Вычисление градиентов:** Мы сворачиваем изображение с ядрами Собеля для нахождения производных по осям X и Y ($I_x$ и $I_y$).
2. **Структурный тензор:** Вычисляются произведения градиентов: $I_{xx} = I_x^2$, $I_{yy} = I_y^2$, $I_{xy} = I_x \cdot I_y$.
3. **Сглаживание:** Для подавления шума применяется фильтр Гаусса к полученным матрицам ($S_{xx}, S_{yy}, S_{xy}$).
4. **Функция отклика (Response):** Для каждого пикселя вычисляется значение отклика по формуле:
$$R = \det(M) - k \cdot (\text{trace}(M))^2$$
Где $\det(M) = S_{xx}S_{yy} - S_{xy}^2$, а $\text{trace}(M) = S_{xx} + S_{yy}$. Коэффициент $k$ обычно выбирается в диапазоне $0.04 - 0.06$.

5. **Пороговая фильтрация:** Оставляем только те точки, где значение $R$ превышает заданный порог.


```python
def apply_convolution_2d(image, kernel):
    k_h, k_w = kernel.shape
    pad_h, pad_w = k_h // 2, k_w // 2
    
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge')
    result = np.zeros_like(image, dtype=float)
    
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            window = padded[i:i+k_h, j:j+k_w]
            result[i, j] = np.sum(window * kernel)
            
    return result

def generate_gaussian_kernel(size, sigma):
    kernel = np.zeros((size, size))
    center = size // 2
    for i in range(size):
        for j in range(size):
            x, y = i - center, j - center
            kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return kernel / np.sum(kernel)

def detect_harris_corners_manual(img_gray, k=0.04, threshold_ratio=0.01):
    print("1. Вычисление градиентов Ix и Iy (ядра Собеля)...")
    Kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
    Ky = np.array([[-1, -2, -1], [ 0, 0, 0], [ 1, 2, 1]], dtype=float)
    
    Ix = apply_convolution_2d(img_gray, Kx)
    Iy = apply_convolution_2d(img_gray, Ky)
    
    print("2. Возведение в квадрат и сглаживание по Гауссу...")
    Ixx = Ix ** 2
    Iyy = Iy ** 2
    Ixy = Ix * Iy
    
    gauss_kernel = generate_gaussian_kernel(3, 1.0)
    Sxx = apply_convolution_2d(Ixx, gauss_kernel)
    Syy = apply_convolution_2d(Iyy, gauss_kernel)
    Sxy = apply_convolution_2d(Ixy, gauss_kernel)
    
    print("3. Вычисление функции отклика Харриса (R)...")
    det_M = (Sxx * Syy) - (Sxy ** 2)
    trace_M = Sxx + Syy
    R = det_M - k * (trace_M ** 2)
    
    print("4. Пороговая фильтрация...")
    R_max = R.max()
    corners = np.argwhere(R > threshold_ratio * R_max)
    
    print(f"Завершено! Найдено {len(corners)} потенциальных точек.")
    return corners, R

test_image_gray = images_gray_eq[0]
test_image_rgb = images_rgb[0]

corners_0, R_matrix_0 = detect_harris_corners_manual(test_image_gray, k=0.04, threshold_ratio=0.05)

test_image_gray_1 = images_gray_eq[1]
test_image_rgb_1 = images_rgb[1]

corners_1, R_matrix_1 = detect_harris_corners_manual(test_image_gray_1, k=0.04, threshold_ratio=0.05)

fig, ax = plt.subplots(1, 2, figsize=(15, 7))

ax[0].imshow(test_image_rgb)
ax[0].scatter(corners_0[:, 1], corners_0[:, 0], c='red', s=5, marker='o')
ax[0].set_title(f"Кадр 1: {len(corners_0)} точек")
ax[0].axis('off')

ax[1].imshow(test_image_rgb_1)
ax[1].scatter(corners_1[:, 1], corners_1[:, 0], c='red', s=5, marker='o')
ax[1].set_title(f"Кадр 2: {len(corners_1)} точек")
ax[1].axis('off')

plt.tight_layout()
plt.show()
```

    1. Вычисление градиентов Ix и Iy (ядра Собеля)...
    2. Возведение в квадрат и сглаживание по Гауссу...
    3. Вычисление функции отклика Харриса (R)...
    4. Пороговая фильтрация...
    Завершено! Найдено 1136 потенциальных точек.
    1. Вычисление градиентов Ix и Iy (ядра Собеля)...
    2. Возведение в квадрат и сглаживание по Гауссу...
    3. Вычисление функции отклика Харриса (R)...
    4. Пороговая фильтрация...
    Завершено! Найдено 441 потенциальных точек.
    


    
![png](output_13_1.png)
    


### 2.4 Отфильтровать точки (Локальные максимумы и Адаптивный радиус)

Сырой алгоритм Харриса возвращает тысячи точек, которые часто группируются (кластеризуются) вокруг высококонтрастных углов, оставляя другие участки изображения пустыми. Для качественной визуальной одометрии ключевые точки должны быть равномерно распределены по всему кадру.

В соответствии с заданием, мы применяем двухэтапную фильтрацию:
1. **Локальные максимумы (Local Non-Maximum Suppression):** Удаляем избыточные точки, оставляя только те, которые являются строгим максимумом функции отклика $R$ в своей небольшой окрестности (например, 3x3).
2. **Адаптивный радиус (Adaptive Non-Maximal Suppression - ANMS):** Для каждого оставшегося локального максимума мы находим минимальное расстояние до другой точки, отклик которой существенно выше (например, $R_j > 0.9 \cdot R_i$). Сортируя точки по убыванию этого расстояния (радиуса) и выбирая топ-N, мы гарантируем, что выбранные точки будут как сильными, так и пространственно распределенными.


```python
def filter_local_maxima(R_matrix, corners, window_size=3):
    print(f"Поиск локальных максимумов (окно {window_size}x{window_size})...")
    filtered_corners = []
    pad = window_size // 2
    
    for idx in range(len(corners)):
        y, x = corners[idx]
        
        if y - pad < 0 or y + pad + 1 > R_matrix.shape[0] or x - pad < 0 or x + pad + 1 > R_matrix.shape[1]:
            continue
            
        window = R_matrix[y-pad : y+pad+1, x-pad : x+pad+1]
        
        if R_matrix[y, x] == np.max(window):
            filtered_corners.append([y, x])
            
    filtered_corners = np.array(filtered_corners)
    print(f"После локальных максимумов осталось точек: {len(filtered_corners)}")
    return filtered_corners

def filter_anms(corners, R_matrix, num_points=300, c=0.9):
    print(f"Запуск ANMS для выбора лучших {num_points} точек...")
    responses = R_matrix[corners[:, 0], corners[:, 1]]
    N = len(corners)
    radii = np.full(N, np.inf)
    
    for i in range(N):
        stronger_mask = responses > responses[i] * c
        if np.any(stronger_mask):
            dx = corners[stronger_mask, 1] - corners[i, 1]
            dy = corners[stronger_mask, 0] - corners[i, 0]
            dists_sq = dx**2 + dy**2
            radii[i] = np.min(dists_sq)
            
    sorted_indices = np.argsort(radii)[::-1]
    
    best_indices = sorted_indices[:num_points]
    return corners[best_indices]

corners_local_max = filter_local_maxima(R_matrix_0, corners_0, window_size=5)

best_corners_0 = filter_anms(corners_local_max, R_matrix_0, num_points=300)

fig, ax = plt.subplots(1, 2, figsize=(15, 7))

ax[0].imshow(test_image_rgb)
ax[0].scatter(corners_0[:, 1], corners_0[:, 0], c='red', s=5, marker='o')
ax[0].set_title(f"До фильтрации (Все точки: {len(corners_0)})")
ax[0].axis('off')

ax[1].imshow(test_image_rgb)
ax[1].scatter(best_corners_0[:, 1], best_corners_0[:, 0], c='lime', s=15, marker='x')
ax[1].set_title(f"После ANMS фильтрации (Лучшие: {len(best_corners_0)})")
ax[1].axis('off')

plt.tight_layout()
plt.show()
```

    Поиск локальных максимумов (окно 5x5)...
    После локальных максимумов осталось точек: 194
    Запуск ANMS для выбора лучших 300 точек...
    


    
![png](output_17_1.png)
    


### 2.5 Построение дескрипторов (SIFT)

Дескриптор — это математическое описание окрестности ключевой точки, которое позволяет узнать эту же точку на другом кадре, даже если камера немного повернулась или сместилась.

**Оптимизация пайплайна:** В оригинальном алгоритме SIFT есть шаги поиска точек (Пирамиды Гаусса, DoG, Экстремумы — разделы 2.5.1-2.5.3). Однако в шаге 2.3 мы уже нашли отличные ключевые точки с помощью детектора Харриса и отфильтровали их через ANMS. Поэтому делать двойную работу по поиску точек не нужно. Мы переходим напрямую к построению самого дескриптора (созданию уникального "паспорта" для каждой уже найденной точки).

**Как строится SIFT-дескриптор:**
1. Берется окно 16x16 пикселей вокруг ключевой точки.
2. Окно разбивается на 16 блоков размером 4x4.
3. В каждом блоке вычисляются градиенты (магнитуда и направление от 0 до 360 градусов).
4. Направления разбиваются на 8 корзин (bins) по 45 градусов.
5. Получается $4 \times 4 \times 8 = 128$ значений.
6. Вектор нормализуется, чтобы быть устойчивым к изменению освещения.


```python
def compute_gradients_mag_angle(gray_img):
    Kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
    Ky = np.array([[-1, -2, -1], [ 0, 0, 0], [ 1, 2, 1]], dtype=float)
    
    Ix = apply_convolution_2d(gray_img, Kx)
    Iy = apply_convolution_2d(gray_img, Ky)
    
    magnitude = np.sqrt(Ix**2 + Iy**2)

    angle = np.degrees(np.arctan2(Iy, Ix))
    angle[angle < 0] += 360
    
    return magnitude, angle

def build_sift_descriptors(gray_img, keypoints):
    print(f"Построение SIFT-дескрипторов для {len(keypoints)} точек...")
    magnitude, angle = compute_gradients_mag_angle(gray_img)
    
    descriptors = []
    valid_keypoints = []
    
    for y, x in keypoints:
        if y - 8 < 0 or y + 8 >= gray_img.shape[0] or x - 8 < 0 or x + 8 >= gray_img.shape[1]:
            continue
            
        window_mag = magnitude[y-8 : y+8, x-8 : x+8]
        window_ang = angle[y-8 : y+8, x-8 : x+8]
        
        descriptor = []
        
        for i in range(4):
            for j in range(4):
                block_mag = window_mag[i*4 : (i+1)*4, j*4 : (j+1)*4]
                block_ang = window_ang[i*4 : (i+1)*4, j*4 : (j+1)*4]
                
                hist = np.zeros(8)
                for r in range(4):
                    for c in range(4):
                        bin_idx = int(block_ang[r, c] // 45) % 8

                        hist[bin_idx] += block_mag[r, c]
                
                descriptor.extend(hist)
                
        descriptor = np.array(descriptor, dtype=float)
        norm = np.linalg.norm(descriptor)
        if norm > 0:
            descriptor /= norm
            
        descriptor = np.clip(descriptor, 0, 0.2)
        
        norm = np.linalg.norm(descriptor)
        if norm > 0:
            descriptor /= norm
            
        descriptors.append(descriptor)
        valid_keypoints.append([y, x])
        
    print(f"Успешно создано {len(descriptors)} дескрипторов (размерность {len(descriptors[0])}).")
    return np.array(valid_keypoints), np.array(descriptors)

final_keypoints_0, descriptors_0 = build_sift_descriptors(test_image_gray, best_corners_0)

print(f"Форма массива дескрипторов: {descriptors_0.shape}")
print("Дескрипторы готовы к сопоставлению (Matching)!")
```

    Построение SIFT-дескрипторов для 194 точек...
    Успешно создано 194 дескрипторов (размерность 128).
    Форма массива дескрипторов: (194, 128)
    Дескрипторы готовы к сопоставлению (Matching)!
    

### 2.6 Сопоставление точек между соседними кадрами (Feature Matching)

Теперь, когда у каждой ключевой точки есть свой уникальный 128-мерный SIFT-дескриптор, нам нужно найти соответствующие пары точек между Кадром 1 и Кадром 2.

**Алгоритм сопоставления:**
1. Для каждого дескриптора из первого кадра мы вычисляем евклидово расстояние до всех дескрипторов второго кадра.
2. Находим два ближайших совпадения (Best Match и Second Best Match).
3. Критерий Лоу (Lowe's Ratio Test): Чтобы отсеять ложные совпадения (когда точка похожа сразу на несколько других), мы принимаем совпадение только в том случае, если расстояние до лучшего совпадения значительно меньше, чем до второго (например, `best_dist < 0.75 * second_best_dist`). Это надежно отфильтровывает шум.


```python
print("Подготовка второго кадра...")
corners_local_max_1 = filter_local_maxima(R_matrix_1, corners_1, window_size=5)
best_corners_1 = filter_anms(corners_local_max_1, R_matrix_1, num_points=300)

final_keypoints_1, descriptors_1 = build_sift_descriptors(test_image_gray_1, best_corners_1)

def match_features(desc1, desc2, ratio_threshold=0.75):
    print("Сопоставление точек...")
    matches = []
    
    for i, d1 in enumerate(desc1):
        distances = np.linalg.norm(desc2 - d1, axis=1)
        
        sorted_indices = np.argsort(distances)
        best_idx = sorted_indices[0]
        second_best_idx = sorted_indices[1]
        
        if distances[best_idx] < ratio_threshold * distances[second_best_idx]:
            matches.append((i, best_idx))
            
    print(f"Найдено надежных совпадений: {len(matches)}")
    return matches

matches = match_features(descriptors_0, descriptors_1, ratio_threshold=0.75)

def draw_matches(img1, kp1, img2, kp2, matches):
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    
    out_img = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
    out_img[:h1, :w1] = img1
    out_img[:h2, w1:] = img2
    
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.imshow(out_img)
    
    for i, j in matches:
        pt1 = (kp1[i][1], kp1[i][0])
        pt2 = (kp2[j][1] + w1, kp2[j][0])
        
        ax.plot([pt1[0], pt2[0]], [pt1[1], pt2[1]], color='cyan', linewidth=1)
        ax.scatter([pt1[0], pt2[0]], [pt1[1], pt2[1]], color='red', s=10, zorder=5)
        
    ax.axis('off')
    ax.set_title(f"Сопоставление кадров (Надежных совпадений: {len(matches)})")
    plt.show()

draw_matches(test_image_rgb, final_keypoints_0, test_image_rgb_1, final_keypoints_1, matches)
```

    Подготовка второго кадра...
    Поиск локальных максимумов (окно 5x5)...
    После локальных максимумов осталось точек: 68
    Запуск ANMS для выбора лучших 300 точек...
    Построение SIFT-дескрипторов для 68 точек...
    Успешно создано 68 дескрипторов (размерность 128).
    Сопоставление точек...
    Найдено надежных совпадений: 25
    


    
![png](output_26_1.png)
    


### 2.7 Вычислить преобразование (поворот + сдвиг)

На предыдущем шаге мы получили пары соответствующих точек между двумя кадрами. Теперь наша задача — найти геометрическое преобразование, которое переводит точки первого кадра в точки второго. Согласно заданию, модель преобразования должна учитывать только сдвиг и поворот — это так называемое жесткое или Евклидово преобразование.

Поскольку у нас нет идеальных данных и присутствуют небольшие ошибки (шум), мы не можем просто решить систему уравнений. Вместо этого мы ищем оптимальное преобразование, минимизирующее среднеквадратичную ошибку, используя алгоритм Кабша (Kabsch algorithm) на основе сингулярного разложения (SVD):

**Математическая модель:**
1. Вычисление центроидов: Находим центры масс для обоих наборов совпавших точек.
2. Центрирование: Вычитаем центроиды из координат точек.
3. Ковариационная матрица: Вычисляем матрицу $H = P_{centered}^T \cdot Q_{centered}$.
4. SVD-разложение: Выполняем разложение $H = U \Sigma V^T$.
5. Поворот (R): Вычисляется как $R = V U^T$. (С проверкой детерминанта, чтобы избежать отражения).
6. Сдвиг (t): Вычисляется как разница центроидов с учетом найденного поворота: $t = C_Q - R \cdot C_P$.


```python
def estimate_rigid_transform(pts1, pts2):
    assert len(pts1) == len(pts2), "Количество точек должно совпадать!"

    centroid1 = np.mean(pts1, axis=0)
    centroid2 = np.mean(pts2, axis=0)
    
    P_centered = pts1 - centroid1
    Q_centered = pts2 - centroid2
    
    H = np.dot(P_centered.T, Q_centered)

    U, S, Vt = np.linalg.svd(H)

    R = np.dot(Vt.T, U.T)

    if np.linalg.det(R) < 0:
        Vt[1, :] *= -1
        R = np.dot(Vt.T, U.T)
  
    t = centroid2.T - np.dot(R, centroid1.T)
    
    return R, t

pts_frame1 = []
pts_frame2 = []

for idx1, idx2 in matches:
    pts_frame1.append([final_keypoints_0[idx1][1], final_keypoints_0[idx1][0]])
    pts_frame2.append([final_keypoints_1[idx2][1], final_keypoints_1[idx2][0]])

pts_frame1 = np.array(pts_frame1)
pts_frame2 = np.array(pts_frame2)

print(f"Используем {len(pts_frame1)} точек для расчета преобразования...")
R_matrix, t_vector = estimate_rigid_transform(pts_frame1, pts_frame2)

angle_rad = np.arctan2(R_matrix[1, 0], R_matrix[0, 0])
angle_deg = np.degrees(angle_rad)

print("\n--- Результаты преобразования ---")
print(f"Сдвиг по оси X (dx): {t_vector[0]:.2f} пикселей")
print(f"Сдвиг по оси Y (dy): {t_vector[1]:.2f} пикселей")
print(f"Угол поворота: {angle_deg:.2f} градусов")
print("\nМатрица поворота R:")
print(R_matrix)
```

    Используем 25 точек для расчета преобразования...
    
    --- Результаты преобразования ---
    Сдвиг по оси X (dx): 17.30 пикселей
    Сдвиг по оси Y (dy): 136.52 пикселей
    Угол поворота: -0.26 градусов
    
    Матрица поворота R:
    [[ 0.99998982  0.00451202]
     [-0.00451202  0.99998982]]
    

### 2.8 Накопить преобразования и построить траекторию камеры

Финальный этап визуальной одометрии — это интегрирование (накопление) всех локальных преобразований для построения глобальной траектории движения камеры.

**Алгоритм построения траектории:**
1. Мы попарно обрабатываем все 8 кадров (1-2, 2-3, ..., 7-8).
2. Для каждой пары извлекаются ключевые точки, строятся SIFT-дескрипторы и вычисляются локальные смещения ($t_i$) и повороты ($R_i$).
3. Глобальная позиция камеры вычисляется итеративно. Начальная позиция принимается за $P_0 = (0, 0)$. 
4. Каждое новое положение вычисляется с учетом накопленного поворота: 
$$P_{new} = P_{old} + R_{global} \cdot t_{local}$$
$$R_{global} = R_{global} \cdot R_{local}$$
5. Полученный набор координат $(X, Y)$ визуализируется в виде графика, отображающего реальный физический путь (квадрат), пройденный камерой.


```python
import time

print("Начинаем расчет полной траектории для 8 кадров...")
start_time = time.time()

all_keypoints = []
all_descriptors = []

for i in range(8):
    print(f"Извлечение признаков: Кадр {i+1}/8...")
    corners, R_mat = detect_harris_corners_manual(images_gray_eq[i], k=0.04, threshold_ratio=0.01)
    corners_max = filter_local_maxima(R_mat, corners, window_size=5)
    best_corners = filter_anms(corners_max, R_mat, num_points=300)
    kp, desc = build_sift_descriptors(images_gray_eq[i], best_corners)
    
    all_keypoints.append(kp)
    all_descriptors.append(desc)

trajectory_x = [0.0]
trajectory_y = [0.0]

current_R = np.eye(2)
current_t = np.array([0.0, 0.0])

print("\nВычисление парных преобразований...")
for i in range(7):
    matches = match_features(all_descriptors[i], all_descriptors[i+1], ratio_threshold=0.80)
    
    if len(matches) < 3:
        print(f"ВНИМАНИЕ: Слишком мало совпадений между кадрами {i+1} и {i+2}!")
        continue
        
    pts1 = np.array([[all_keypoints[i][m[0]][1], all_keypoints[i][m[0]][0]] for m in matches])
    pts2 = np.array([[all_keypoints[i+1][m[1]][1], all_keypoints[i+1][m[1]][0]] for m in matches])
    
    R, t = estimate_rigid_transform(pts1, pts2)
    
    current_t = current_t + np.dot(current_R, t)
    current_R = np.dot(current_R, R)
    
    trajectory_x.append(current_t[0])
    trajectory_y.append(current_t[1])

print(f"\nТраектория успешно построена за {time.time() - start_time:.1f} сек!")

plt.figure(figsize=(8, 8))

plt.plot(trajectory_x, trajectory_y, marker='o', linestyle='-', color='blue', linewidth=2, markersize=8, label='Путь камеры')

plt.scatter(trajectory_x[0], trajectory_y[0], color='green', s=150, label='Старт (Кадр 1)', zorder=5)
plt.scatter(trajectory_x[-1], trajectory_y[-1], color='red', s=150, label='Финиш (Кадр 8)', zorder=5)

for i in range(len(trajectory_x)):
    plt.text(trajectory_x[i] + 5, trajectory_y[i] + 5, f"{i+1}", fontsize=12)

plt.title("Визуальная одометрия: Глобальная траектория движения камеры")
plt.xlabel("Смещение X (пиксели)")
plt.ylabel("Смещение Y (пиксели)")
plt.grid(True)
plt.legend()
plt.axis('equal')
plt.show()
```

    Начинаем расчет полной траектории для 8 кадров...
    Извлечение признаков: Кадр 1/8...
    1. Вычисление градиентов Ix и Iy (ядра Собеля)...
    2. Возведение в квадрат и сглаживание по Гауссу...
    3. Вычисление функции отклика Харриса (R)...
    4. Пороговая фильтрация...
    Завершено! Найдено 4743 потенциальных точек.
    Поиск локальных максимумов (окно 5x5)...
    После локальных максимумов осталось точек: 448
    Запуск ANMS для выбора лучших 300 точек...
    Построение SIFT-дескрипторов для 300 точек...
    Успешно создано 300 дескрипторов (размерность 128).
    Извлечение признаков: Кадр 2/8...
    1. Вычисление градиентов Ix и Iy (ядра Собеля)...
    2. Возведение в квадрат и сглаживание по Гауссу...
    3. Вычисление функции отклика Харриса (R)...
    4. Пороговая фильтрация...
    Завершено! Найдено 1602 потенциальных точек.
    Поиск локальных максимумов (окно 5x5)...
    После локальных максимумов осталось точек: 180
    Запуск ANMS для выбора лучших 300 точек...
    Построение SIFT-дескрипторов для 180 точек...
    Успешно создано 180 дескрипторов (размерность 128).
    Извлечение признаков: Кадр 3/8...
    1. Вычисление градиентов Ix и Iy (ядра Собеля)...
    2. Возведение в квадрат и сглаживание по Гауссу...
    3. Вычисление функции отклика Харриса (R)...
    4. Пороговая фильтрация...
    Завершено! Найдено 668 потенциальных точек.
    Поиск локальных максимумов (окно 5x5)...
    После локальных максимумов осталось точек: 90
    Запуск ANMS для выбора лучших 300 точек...
    Построение SIFT-дескрипторов для 90 точек...
    Успешно создано 90 дескрипторов (размерность 128).
    Извлечение признаков: Кадр 4/8...
    1. Вычисление градиентов Ix и Iy (ядра Собеля)...
    2. Возведение в квадрат и сглаживание по Гауссу...
    3. Вычисление функции отклика Харриса (R)...
    4. Пороговая фильтрация...
    Завершено! Найдено 1032 потенциальных точек.
    Поиск локальных максимумов (окно 5x5)...
    После локальных максимумов осталось точек: 103
    Запуск ANMS для выбора лучших 300 точек...
    Построение SIFT-дескрипторов для 103 точек...
    Успешно создано 103 дескрипторов (размерность 128).
    Извлечение признаков: Кадр 5/8...
    1. Вычисление градиентов Ix и Iy (ядра Собеля)...
    2. Возведение в квадрат и сглаживание по Гауссу...
    3. Вычисление функции отклика Харриса (R)...
    4. Пороговая фильтрация...
    Завершено! Найдено 1178 потенциальных точек.
    Поиск локальных максимумов (окно 5x5)...
    После локальных максимумов осталось точек: 119
    Запуск ANMS для выбора лучших 300 точек...
    Построение SIFT-дескрипторов для 119 точек...
    Успешно создано 119 дескрипторов (размерность 128).
    Извлечение признаков: Кадр 6/8...
    1. Вычисление градиентов Ix и Iy (ядра Собеля)...
    2. Возведение в квадрат и сглаживание по Гауссу...
    3. Вычисление функции отклика Харриса (R)...
    4. Пороговая фильтрация...
    Завершено! Найдено 873 потенциальных точек.
    Поиск локальных максимумов (окно 5x5)...
    После локальных максимумов осталось точек: 104
    Запуск ANMS для выбора лучших 300 точек...
    Построение SIFT-дескрипторов для 104 точек...
    Успешно создано 104 дескрипторов (размерность 128).
    Извлечение признаков: Кадр 7/8...
    1. Вычисление градиентов Ix и Iy (ядра Собеля)...
    2. Возведение в квадрат и сглаживание по Гауссу...
    3. Вычисление функции отклика Харриса (R)...
    4. Пороговая фильтрация...
    Завершено! Найдено 3308 потенциальных точек.
    Поиск локальных максимумов (окно 5x5)...
    После локальных максимумов осталось точек: 348
    Запуск ANMS для выбора лучших 300 точек...
    Построение SIFT-дескрипторов для 300 точек...
    Успешно создано 299 дескрипторов (размерность 128).
    Извлечение признаков: Кадр 8/8...
    1. Вычисление градиентов Ix и Iy (ядра Собеля)...
    2. Возведение в квадрат и сглаживание по Гауссу...
    3. Вычисление функции отклика Харриса (R)...
    4. Пороговая фильтрация...
    Завершено! Найдено 6154 потенциальных точек.
    Поиск локальных максимумов (окно 5x5)...
    После локальных максимумов осталось точек: 588
    Запуск ANMS для выбора лучших 300 точек...
    Построение SIFT-дескрипторов для 300 точек...
    Успешно создано 300 дескрипторов (размерность 128).
    
    Вычисление парных преобразований...
    Сопоставление точек...
    Найдено надежных совпадений: 41
    Сопоставление точек...
    Найдено надежных совпадений: 42
    Сопоставление точек...
    Найдено надежных совпадений: 37
    Сопоставление точек...
    Найдено надежных совпадений: 37
    Сопоставление точек...
    Найдено надежных совпадений: 30
    Сопоставление точек...
    Найдено надежных совпадений: 10
    Сопоставление точек...
    Найдено надежных совпадений: 9
    
    Траектория успешно построена за 708.1 сек!
    


    
![png](output_35_1.png)
    


### Вывод (Заключение)

В ходе выполнения данной лабораторной работы была успешно разработана и протестирована система визуальной одометрии "с нуля". 
Мы отказались от использования высокоуровневых функций OpenCV и реализовали весь математический аппарат самостоятельно:
1. Вычисление градиентов и поиск углов методом Харриса с использованием ручной свертки (Convolution).
2. Адаптивная фильтрация точек (ANMS) для их равномерного распределения по кадру.
3. Построение 128-мерных SIFT-дескрипторов на основе гистограмм направленности градиентов.
4. Вычисление жестких трансформаций с использованием сингулярного разложения (SVD / Алгоритм Кабша).

В результате была получена интегрированная траектория движения, форма которой соответствует реальному перемещению камеры (квадрату). Система показала устойчивость к небольшим изменениям ракурса и доказала работоспособность базовых принципов SLAM-навигации.
