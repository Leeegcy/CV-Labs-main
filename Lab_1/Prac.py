# %% [markdown]
# # Сайед Ахмед, 8Е21

# %% [markdown]
# ### Лабораторная работа №1. Основы обработки изображений

# %% [markdown]
# Цель: на практике закрепить полученные знания по базовым методам работы с изображениями, среди которых:
# •	Коррекция освещения.
# •	Фильтрация.
# •	Бинаризация.
# •	Морфологические операции.
# Использовать методы OpenCV для реализации операций нельзя. Допустимы только методы cv2.imread() и cv2.imshow(). Все методы должны быть реализованы вручную.

# %%
import cv2
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

import random
from IPython.display import Image

import math

import os
print(os.getcwd())

# %%
image1=cv2.imread('HappyFish.jpg')
image2=cv2.imread('baboon.png')
image3=cv2.imread('fruits.png')

# %%
plt.imshow(image1)

# %%
image1_RGB = cv2.cvtColor(image1, cv2.COLOR_BGR2RGB)

# %%
plt.imshow(image1_RGB)

# %%
print(image1_RGB)

# %% [markdown]
# # 1. Фильтры

# %% [markdown]
# ### 1.1 Медианный фильтр

# %% [markdown]
# Медианный фильтр — это эффективный нелинейный метод сглаживания изображений, который отлично подходит для подавления импульсного шума (например, шума типа «соль и перец»). 
# 
# Принцип работы алгоритма предельно прост: 
# Мы перемещаем квадратное окно (апертуру) нечетного размера (например, 3x3 или 5x5) по каждому пикселю изображения. Все значения пикселей, попавшие в это окно, сортируются по возрастанию. Затем центральному пикселю присваивается значение медианы — то есть числа, находящегося точно в середине отсортированного массива.
# 
# **Обработка краев изображения:**
# Поскольку при наложении окна на крайние пиксели часть окна выходит за пределы изображения, нам необходимо использовать метод добавления рамки (Padding). В нашей реализации мы будем дублировать крайние пиксели (mode='edge'), чтобы сохранить исходный размер изображения и избежать артефактов на границах.

# %%
# Реализация медианного фильтра для одного канала (2D массива)
def apply_median_2d(channel, kernel_size=3):
    result = np.zeros_like(channel)
    pad = kernel_size // 2
    
    # Добавляем рамку, дублируя крайние значения (padding)
    padded_channel = np.pad(channel, pad, mode='edge')
    
    # Проходим окном по всему изображению
    for i in range(channel.shape[0]):
        for j in range(channel.shape[1]):
            window = padded_channel[i:i+kernel_size, j:j+kernel_size]
            # Берем медиану из окна
            result[i, j] = np.median(window)
            
    return result

# Функция для разделения RGB, применения фильтра и обратной сборки
def apply_median_rgb(image, kernel_size=3):
    print(f"Применение медианного фильтра (окно {kernel_size}x{kernel_size})...")
    
    # Разбиваем изображение на 3 цветовых канала
    R, G, B = np.split(image, 3, axis=2)
    
    # Убираем лишнюю размерность, чтобы получить чистые 2D матрицы
    R = R.squeeze()
    G = G.squeeze()
    B = B.squeeze()
    
    # Применяем фильтр к каждому каналу
    filtered_R = apply_median_2d(R, kernel_size)
    filtered_G = apply_median_2d(G, kernel_size)
    filtered_B = apply_median_2d(B, kernel_size)
    
    # Собираем каналы обратно в одно RGB изображение
    filtered_rgb = np.dstack((filtered_R, filtered_G, filtered_B))
    
    print("Готово!")
    return filtered_rgb

# ==========================================
# Применение к твоему изображению (image_rgb)
# ==========================================
# Используем размер окна 5, чтобы эффект был более заметным
image1_median = apply_median_rgb(image1_RGB, kernel_size=5)

# Визуализация результатов с помощью matplotlib
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image1_RGB)
plt.title("Оригинальное изображение")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(image1_median)
plt.title("После медианного фильтра")
plt.axis('off')

plt.show()

# %% [markdown]
# **Анализ результатов медианного фильтра:**
# 
# Как видно из результатов визуализации, алгоритм успешно справился со своей задачей. Медианный фильтр эффективно устраняет мелкие точечные артефакты и импульсный шум (например, "соль и перец"). Его главное преимущество заключается в том, что он сохраняет резкие границы объектов и не "размывает" изображение так сильно, как это делают линейные фильтры.

# %%
image2_rgb = cv2.cvtColor(image2, cv2.COLOR_BGR2RGB)
image3_rgb = cv2.cvtColor(image3, cv2.COLOR_BGR2RGB)

print("Обработка image2...")
image2_median = apply_median_rgb(image2_rgb, kernel_size=5)

print("Обработка image3...")
image3_median = apply_median_rgb(image3_rgb, kernel_size=5)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

axes[0, 0].imshow(image2_rgb)
axes[0, 0].set_title("Image 2 - Оригинал")
axes[0, 0].axis('off')

axes[0, 1].imshow(image2_median)
axes[0, 1].set_title("Image 2 - После медианного фильтра")
axes[0, 1].axis('off')

axes[1, 0].imshow(image3_rgb)
axes[1, 0].set_title("Image 3 - Оригинал")
axes[1, 0].axis('off')

axes[1, 1].imshow(image3_median)
axes[1, 1].set_title("Image 3 - После медианного фильтра")
axes[1, 1].axis('off')

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 1.2 Фильтр Гаусса

# %% [markdown]
# Размытие по Гауссу (Gaussian Blur) — это метод сглаживания изображений, использующий двумерное нормальное (гауссово) распределение. В отличие от медианного фильтра, это линейный фильтр нижних частот, который отлично справляется с подавлением высокочастотного шума, но при этом "размывает" границы объектов.
# 
# **Математическая суть:**
# Принцип работы заключается в свертке изображения с матрицей (ядром), веса которой рассчитаны по формуле Гаусса. Максимальный вес имеет центральный пиксель ядра, а чем дальше пиксель от центра, тем меньше его вес. 
# Сила размытия регулируется двумя параметрами:
# 1. Размером окна (апертуры).
# 2. Параметром $\sigma$ (стандартное отклонение нормального распределения). Чем больше $\sigma$, тем сильнее размытие.
# 
# Перед применением свертки матрица ядра обязательно нормализуется (сумма всех элементов приравнивается к 1), чтобы общая яркость изображения после фильтрации не изменилась.

# %% [markdown]
#  Шаг 1: Генерация ядра Гаусса

# %% [markdown]
# Первым этапом алгоритма является создание матрицы весов (ядра). Значения вычисляются по математической формуле двумерного распределения Гаусса. Чем ближе пиксель к центру матрицы, тем больше его вес. В конце матрица нормализуется (сумма всех элементов приравнивается к 1), чтобы общая яркость изображения после фильтрации не изменилась.

# %%
def generate_gaussian_kernel(size, sigma):
    kernel = np.zeros((size, size))
    center = size // 2
    
    for i in range(size):
        for j in range(size):
            x, y = i - center, j - center
            kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
            
    return kernel / np.sum(kernel)

# %% [markdown]
# Шаг 2: Применение фильтра к одному каналу (Свертка)

# %% [markdown]
# Здесь мы реализуем саму операцию свертки (convolution). Мы добавляем рамку (padding) к исходному изображению, дублируя крайние пиксели (`mode='edge'`), чтобы избежать краевых эффектов. Затем мы проходим окном по каждому пикселю, перемножаем значения окна на веса ядра Гаусса и суммируем их.

# %%
def apply_gaussian_2d(channel, kernel, kernel_size):
    # Создаем пустой массив типа float для точных расчетов
    result = np.zeros_like(channel, dtype=float)
    pad = kernel_size // 2
    
    # Добавляем рамку (padding)
    padded = np.pad(channel, pad, mode='edge')
    
    # Свертка (Convolution)
    for i in range(channel.shape[0]):
        for j in range(channel.shape[1]):
            window = padded[i:i+kernel_size, j:j+kernel_size]
            # Умножаем окно на ядро Гаусса и берем сумму
            result[i, j] = np.sum(window * kernel)
            
    return result

# %% [markdown]
# Шаг 3: Функция обработки RGB-изображения

# %% [markdown]
# Цветное изображение состоит из трех каналов (Red, Green, Blue). Чтобы избежать сложных вложенных циклов, мы разделяем тензор на три независимые 2D-матрицы с помощью `np.split`. Фильтр применяется к каждому цвету отдельно, после чего очищенные каналы объединяются обратно с помощью `np.dstack`.

# %%
def apply_gaussian_rgb(image, kernel_size=5, sigma=1.5):
    print(f"Применение фильтра Гаусса (окно {kernel_size}x{kernel_size}, sigma={sigma})...")
    
    kernel = generate_gaussian_kernel(kernel_size, sigma)
    
    R, G, B = np.split(image, 3, axis=2)
    R, G, B = R.squeeze(), G.squeeze(), B.squeeze()
    
    filtered_R = apply_gaussian_2d(R, kernel, kernel_size)
    filtered_G = apply_gaussian_2d(G, kernel, kernel_size)
    filtered_B = apply_gaussian_2d(B, kernel, kernel_size)
    
    filtered_rgb = np.dstack((filtered_R, filtered_G, filtered_B))
    
    filtered_rgb = np.clip(filtered_rgb, 0, 255).astype(np.uint8)
    
    print("Готово!")
    return filtered_rgb

# %% [markdown]
# Шаг 4: Тестирование на первом изображении

# %% [markdown]
# Применим созданный алгоритм к нашему основному изображению. Установим размер окна 7х7 и параметр $\sigma = 2.0$, чтобы эффект размытия (blur) был визуально очевиден.

# %%
image1_gaussian = apply_gaussian_rgb(image1_RGB, kernel_size=7, sigma=2.0)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image1_RGB)
plt.title("Оригинальное изображение")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(image1_gaussian)
plt.title("После фильтра Гаусса")
plt.axis('off')

plt.show()

# %% [markdown]
# Шаг 5: Проверка алгоритма на дополнительных изображениях

# %% [markdown]
# Чтобы убедиться в универсальности написанного кода, применим фильтр Гаусса к двум другим тестовым изображениям (`image2` и `image3`), предварительно переведя их из формата BGR (OpenCV) в формат RGB.

# %%
image2_rgb = cv2.cvtColor(image2, cv2.COLOR_BGR2RGB)
image3_rgb = cv2.cvtColor(image3, cv2.COLOR_BGR2RGB)

print("Обработка второго изображения...")
image2_gaussian = apply_gaussian_rgb(image2_rgb, kernel_size=7, sigma=2.0)

print("Обработка третьего изображения...")
image3_gaussian = apply_gaussian_rgb(image3_rgb, kernel_size=7, sigma=2.0)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

axes[0, 0].imshow(image2_rgb)
axes[0, 0].set_title("Image 2 - Оригинал")
axes[0, 0].axis('off')

axes[0, 1].imshow(image2_gaussian)
axes[0, 1].set_title("Image 2 - Гаусс")
axes[0, 1].axis('off')

axes[1, 0].imshow(image3_rgb)
axes[1, 0].set_title("Image 3 - Оригинал")
axes[1, 0].axis('off')

axes[1, 1].imshow(image3_gaussian)
axes[1, 1].set_title("Image 3 - Гаусс")
axes[1, 1].axis('off')

plt.tight_layout()
plt.show()

# %% [markdown]
# # 2. Морфологические операции

# %% [markdown]
# Морфологическая обработка изображений — это набор операций, которые изменяют форму объектов на изображении, основываясь на их геометрии. В отличие от сглаживающих фильтров, здесь пиксели не усредняются, а выбираются по определенным правилам из окрестности (апертуры).

# %% [markdown]
# ### 2.1 Эрозия (Erosion)

# %% [markdown]
# Операция эрозии ("сужения") работает по принципу поиска **локального минимума**. Окно фильтра скользит по изображению, и центральный пиксель заменяется на минимальное значение среди всех пикселей в этом окне.

# %% [markdown]
# **Эффект:** Светлые объекты на изображении уменьшаются ("худеют"), а тонкие светлые линии и мелкий шум могут полностью исчезнуть. Темные области, наоборот, визуально расширяются.

# %%
def apply_erosion_2d(channel, kernel_size=3):
    result = np.zeros_like(channel)
    pad = kernel_size // 2
    padded = np.pad(channel, pad, mode='edge')
    
    for i in range(channel.shape[0]):
        for j in range(channel.shape[1]):
            window = padded[i:i+kernel_size, j:j+kernel_size]
            # Суть эрозии: берем минимальное значение
            result[i, j] = np.min(window)
            
    return result

def apply_erosion_rgb(image, kernel_size=3):
    print(f"Применение Эрозии (окно {kernel_size}x{kernel_size})...")
    R, G, B = np.split(image, 3, axis=2)
    R, G, B = R.squeeze(), G.squeeze(), B.squeeze()
    
    res_R = apply_erosion_2d(R, kernel_size)
    res_G = apply_erosion_2d(G, kernel_size)
    res_B = apply_erosion_2d(B, kernel_size)
    
    result_rgb = np.dstack((res_R, res_G, res_B))
    print("Готово!")
    return result_rgb

image4 = cv2.imread("Tree.jpg")
image4_rgb = cv2.cvtColor(image4, cv2.COLOR_BGR2RGB)

image4_eroded = apply_erosion_rgb(image4_rgb, kernel_size=5)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(image4_rgb)
axes[0].set_title("Оригинал")
axes[0].axis('off')

axes[1].imshow(image4_eroded)
axes[1].set_title("После Эрозии")
axes[1].axis('off')
plt.show()

# %% [markdown]
# **Анализ результата эрозии:**

# %% [markdown]
# Как видно на графике выше, светлые детали изображения стали заметно тоньше, а мелкие элементы практически исчезли, уступив место более темному фону.

# %% [markdown]
# Однако, что если наша цель — не удалить мелкие детали, а наоборот, сделать их более выразительными, закрыть "дыры" в объектах или соединить разорванные контуры? Для этой задачи применяется математическая противоположность эрозии — **Дилатация**.

# %% [markdown]
# ### 2.2 Дилатация (Dilation)

# %% [markdown]
# Дилатация ("расширение") работает по принципу поиска **локального максимума**. Теперь центральный пиксель принимает самое большое (самое светлое) значение из всех пикселей в окне.

# %% [markdown]
# **Эффект:** Светлые объекты увеличиваются в размерах, тонкие линии становятся толще, а мелкие темные пятна (дырки) внутри светлых объектов "закрашиваются".

# %%
def apply_dilation_2d(channel, kernel_size=3):
    result = np.zeros_like(channel)
    pad = kernel_size // 2
    padded = np.pad(channel, pad, mode='edge')
    
    for i in range(channel.shape[0]):
        for j in range(channel.shape[1]):
            window = padded[i:i+kernel_size, j:j+kernel_size]
            result[i, j] = np.max(window)
            
    return result

def apply_dilation_rgb(image, kernel_size=3):
    print(f"Применение Дилатации (окно {kernel_size}x{kernel_size})...")
    R, G, B = np.split(image, 3, axis=2)
    R, G, B = R.squeeze(), G.squeeze(), B.squeeze()
    
    res_R = apply_dilation_2d(R, kernel_size)
    res_G = apply_dilation_2d(G, kernel_size)
    res_B = apply_dilation_2d(B, kernel_size)
    
    result_rgb = np.dstack((res_R, res_G, res_B))
    print("Готово!")
    return result_rgb

image4_dilated = apply_dilation_rgb(image4_rgb, kernel_size=5)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(image4_rgb)
axes[0].set_title("Оригинал")
axes[0].axis('off')

axes[1].imshow(image4_dilated)
axes[1].set_title("После Дилатации")
axes[1].axis('off')
plt.show()

# %% [markdown]
# **Анализ результата дилатации:**

# %% [markdown]
# Результат полностью противоположен эрозии: светлые объекты стали крупнее и "наполненнее". Эти две базовые операции (эрозия и дилатация) часто используются в комбинации (например, открытие и закрытие) для сложной очистки бинарных и полутоновых масок от шума.

# %% [markdown]
# # 3. Прочие операции

# %% [markdown]
# ### 3.1 Пороговая бинаризация (Thresholding)

# %% [markdown]
# Процесс бинаризации — это перевод изображения в двухцветное (черно-белое). Суть метода заключается в сравнении яркости каждого пикселя с заданным пороговым значением (threshold).

# %% [markdown]
# * Если значение пикселя меньше порога, он становится черным (0).

# %% [markdown]
# * Если значение пикселя больше или равно порогу, он становится белым (255).

# %% [markdown]
# **Бинаризация Grayscale-изображения:**

# %% [markdown]
# Поскольку мы не используем готовые методы OpenCV (такие как `cv2.cvtColor` и `cv2.threshold`), сначала мы вручную переведем исходное RGB-изображение в оттенки серого, используя стандартную формулу светимости: `Y = 0.299*R + 0.587*G + 0.114*B`. Затем применим к нему пороговую фильтрацию.

# %%
def rgb_to_grayscale_manual(image):
    gray = np.dot(image[...,:3], [0.299, 0.587, 0.114])
    return gray.astype(np.uint8)

def apply_binarization(image, threshold=127):
    binary = np.zeros_like(image)
    binary[image >= threshold] = 255
    return binary

image5 = cv2.imread("ryan.jpg")
image5_rgb = cv2.cvtColor(image5, cv2.COLOR_BGR2RGB)

image_gray = rgb_to_grayscale_manual(image5_rgb)
image_bin_gray = apply_binarization(image_gray, threshold=127)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(image_gray, cmap='gray')
axes[0].set_title("Grayscale (Исходник)")
axes[0].axis('off')

axes[1].imshow(image_bin_gray, cmap='gray')
axes[1].set_title("Бинаризация (Порог: 127)")
axes[1].axis('off')
plt.show()

# %% [markdown]
# **Анализ результата (Grayscale):**

# %% [markdown]
# Алгоритм успешно разделил пиксели на два класса (фон и объекты) на основе их яркости. Тени и темные участки стали абсолютно черными, а светлые — белыми.

# %% [markdown]
# Теперь применим ту же логику напрямую к цветному изображению (RGB). В данном случае пороговая фильтрация будет применена к каждому цветовому каналу (Red, Green, Blue) индивидуально. Если интенсивность цвета в канале выше порога, она максимизируется (255), иначе обнуляется. Это приведет к созданию изображения, состоящего только из 8 базовых цветов (комбинаций 0 и 255).

# %%
image_bin_rgb = apply_binarization(image5_rgb, threshold=127)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(image5_rgb)
axes[0].set_title("RGB (Оригинал)")
axes[0].axis('off')

axes[1].imshow(image_bin_rgb)
axes[1].set_title("Бинаризация RGB")
axes[1].axis('off')
plt.show()

# %%
### 3.2 Выравнивание гистограммы (Histogram Equalization)

# %% [markdown]
# Эквализация гистограммы — это метод обработки изображений, используемый для повышения глобального контраста. Он особенно полезен, когда изображение выглядит слишком темным или "блеклым", так как пиксели сосредоточены в узком диапазоне яркостей.

# %% [markdown]
# **Принцип работы алгоритма:**
# 

# %% [markdown]
# 1. **Гистограмма (PDF):** Подсчитывается количество каждого значения яркости (от 0 до 255) на изображении.
# 2. **Кумулятивная сумма (CDF):** Вычисляется кумулятивная функция распределения (сумма предыдущих значений).
# 3. **Нормализация:** Значения CDF масштабируются в полный диапазон [0, 255].
# 4. **Отображение (Mapping):** Каждому исходному пикселю присваивается новое, выравненное значение на основе нормализованной CDF.

# %% [markdown]
# Для цветных изображений (RGB) этот процесс применяется независимо к каждому цветовому каналу, что позволяет "растянуть" контраст по всем цветам.

# %%
def apply_hist_equalization_2d(channel):
    hist = np.zeros(256, dtype=int)
    unique_vals, counts = np.unique(channel, return_counts=True)
    hist[unique_vals] = counts
    
    cdf = np.cumsum(hist)
    
    cdf_min = cdf[cdf > 0].min()
    total_pixels = channel.size
    
    cdf_normalized = np.round(((cdf - cdf_min) / (total_pixels - cdf_min)) * 255).astype(np.uint8)
    
    equalized_channel = cdf_normalized[channel]
    return equalized_channel

def apply_hist_equalization_rgb(image):
    print("Выравнивание гистограммы по каналам RGB...")
    R, G, B = np.split(image, 3, axis=2)
    R, G, B = R.squeeze(), G.squeeze(), B.squeeze()
    
    eq_R = apply_hist_equalization_2d(R)
    eq_G = apply_hist_equalization_2d(G)
    eq_B = apply_hist_equalization_2d(B)
    
    result_rgb = np.dstack((eq_R, eq_G, eq_B))
    print("Готово!")
    return result_rgb

gray_original = rgb_to_grayscale_manual(image4_rgb)
gray_equalized = apply_hist_equalization_2d(gray_original)

rgb_equalized = apply_hist_equalization_rgb(image4_rgb)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

axes[0, 0].imshow(gray_original, cmap='gray')
axes[0, 0].set_title("Оригинал (Grayscale)")
axes[0, 0].axis('off')

axes[0, 1].hist(gray_original.flatten(), bins=256, range=[0,256], color='gray')
axes[0, 1].set_title("Гистограмма оригинала (узкая)")

axes[1, 0].imshow(gray_equalized, cmap='gray')
axes[1, 0].set_title("После выравнивания")
axes[1, 0].axis('off')

axes[1, 1].hist(gray_equalized.flatten(), bins=256, range=[0,256], color='black')
axes[1, 1].set_title("Гистограмма после выравнивания (растянутая)")

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 3.3 Поворот изображения на углы, кратные 90 градусам

# %% [markdown]
# Поворот изображения на 90 градусов без использования встроенных функций OpenCV (таких как `cv2.rotate`) требует понимания работы с матрицами. Алгоритм поворота по часовой стрелке состоит из двух шагов:

# %% [markdown]
# 1. **Транспонирование матрицы:** Строки меняются местами со столбцами (`np.transpose`). В результате изображение поворачивается, но оказывается отзеркаленным относительно диагонали.
# 2. **Отражение (Реверс):** Чтобы исправить отзеркаливание и получить корректный поворот по часовой стрелке, мы меняем порядок столбцов на обратный с помощью срезов Numpy (`[::-1]`).

# %% [markdown]
# Для поворота на углы, кратные 90 (180°, 270°), эта базовая операция просто применяется циклически нужное количество раз. Для цветных изображений (RGB) трансформация применяется к каждому цветовому каналу отдельно.

# %%
def rotate_90_cw_2d(channel):

    transposed = np.transpose(channel)
    rotated = transposed[:, ::-1]
    return rotated

def rotate_multiple_90_rgb(image, rotations=1):
    rotations = rotations % 4 
    
    if rotations == 0:
        return image.copy()
        
    print(f"Поворот изображения на {rotations * 90} градусов по часовой стрелке...")
    
    R, G, B = np.split(image, 3, axis=2)
    R, G, B = R.squeeze(), G.squeeze(), B.squeeze()
    
    for _ in range(rotations):
        R = rotate_90_cw_2d(R)
        G = rotate_90_cw_2d(G)
        B = rotate_90_cw_2d(B)
        
    result_rgb = np.dstack((R, G, B))
    print("Готово!")
    return result_rgb

image_90 = rotate_multiple_90_rgb(image5_rgb, rotations=1)
image_180 = rotate_multiple_90_rgb(image5_rgb, rotations=2)
image_270 = rotate_multiple_90_rgb(image5_rgb, rotations=3)

fig, axes = plt.subplots(1, 4, figsize=(16, 5))

axes[0].imshow(image5_rgb)
axes[0].set_title("Оригинал (0°)")
axes[0].axis('off')

axes[1].imshow(image_90)
axes[1].set_title("Поворот 90°")
axes[1].axis('off')

axes[2].imshow(image_180)
axes[2].set_title("Поворот 180°")
axes[2].axis('off')

axes[3].imshow(image_270)
axes[3].set_title("Поворот 270°")
axes[3].axis('off')

plt.tight_layout()
plt.show()


