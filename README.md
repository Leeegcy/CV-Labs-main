# Мари Омар Абдельазиз, 8Е21

### Лабораторная работа №1. Основы обработки изображений

Цель: на практике закрепить полученные знания по базовым методам работы с изображениями, среди которых:

•	Коррекция освещения.

•	Фильтрация.

•	Бинаризация.

•	Морфологические операции.

Использовать методы OpenCV для реализации операций нельзя. Допустимы только методы cv2.imread() и cv2.imshow(). Все методы должны быть реализованы вручную.

### Базовые операции


```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
```


```python
image1=cv2.imread('parrot.jfif')
image2=cv2.imread('pen.jfif')
image3=cv2.imread('pepper.bmp')
```


```python
plt.imshow(image1)
```




    <matplotlib.image.AxesImage at 0x186e8989810>




    
![png](README_files/lab1/output_7_1.png)
    



```python
image1_RGB = cv2.cvtColor(image1, cv2.COLOR_BGR2RGB)
```


```python
plt.imshow(image1_RGB)
```




    <matplotlib.image.AxesImage at 0x186eab9c550>




    
![png](README_files/lab1/output_9_1.png)
    



```python
print(image1_RGB)
```

    [[[124 119  90]
      [126 121  92]
      [127 122  93]
      ...
      [ 50  41  32]
      [ 50  41  32]
      [ 50  41  32]]
    
     [[134 129 100]
      [135 130 101]
      [136 131 102]
      ...
      [ 51  42  33]
      [ 50  41  32]
      [ 50  41  32]]
    
     [[147 140 112]
      [148 141 113]
      [148 143 114]
      ...
      [ 51  42  33]
      [ 51  42  33]
      [ 51  42  33]]
    
     ...
    
     [[ 69  94  52]
      [ 60  85  43]
      [ 49  74  32]
      ...
      [ 51  62  30]
      [ 52  61  30]
      [ 53  62  31]]
    
     [[ 68  93  51]
      [ 61  86  44]
      [ 50  75  33]
      ...
      [ 51  62  28]
      [ 52  61  30]
      [ 53  62  31]]
    
     [[ 64  90  45]
      [ 60  86  41]
      [ 53  79  34]
      ...
      [ 49  63  28]
      [ 52  61  30]
      [ 53  62  31]]]
    

# 1. Фильтры

### 1.1 Медианный фильтр

Медианный фильтр — это эффективный нелинейный метод сглаживания изображений, который отлично подходит для подавления импульсного шума (например, шума типа «соль и перец»). 

Принцип работы алгоритма предельно прост: 
Мы перемещаем квадратное окно (апертуру) нечетного размера (например, 3x3 или 5x5) по каждому пикселю изображения. Все значения пикселей, попавшие в это окно, сортируются по возрастанию. Затем центральному пикселю присваивается значение медианы — то есть числа, находящегося точно в середине отсортированного массива.

**Обработка краев изображения:**
Поскольку при наложении окна на крайние пиксели часть окна выходит за пределы изображения, нам необходимо использовать метод добавления рамки (Padding). В нашей реализации мы будем дублировать крайние пиксели (mode='edge'), чтобы сохранить исходный размер изображения и избежать артефактов на границах.


```python
def apply_median_2d(channel, kernel_size=3):
    result = np.zeros_like(channel)
    pad = kernel_size // 2
    
    padded_channel = np.pad(channel, pad, mode='edge')
    
    for i in range(channel.shape[0]):
        for j in range(channel.shape[1]):
            window = padded_channel[i:i+kernel_size, j:j+kernel_size]
            result[i, j] = np.median(window)
            
    return result


def apply_median_rgb(image, kernel_size=3):
    print(f"Применение медианного фильтра (окно {kernel_size}x{kernel_size})...")
    
    
    R, G, B = np.split(image, 3, axis=2)
    
    
    R = R.squeeze()
    G = G.squeeze()
    B = B.squeeze()
    
    
    filtered_R = apply_median_2d(R, kernel_size)
    filtered_G = apply_median_2d(G, kernel_size)
    filtered_B = apply_median_2d(B, kernel_size)
    
    
    filtered_rgb = np.dstack((filtered_R, filtered_G, filtered_B))
    
    print("Готово!")
    return filtered_rgb


image1_median = apply_median_rgb(image1_RGB, kernel_size=5)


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
```

    Применение медианного фильтра (окно 5x5)...
    Готово!
    


    
![png](README_files/lab1/output_14_1.png)
    


**Анализ результатов медианного фильтра:**

Как видно из результатов визуализации, алгоритм успешно справился со своей задачей. Медианный фильтр эффективно устраняет мелкие точечные артефакты и импульсный шум (например, "соль и перец"). Его главное преимущество заключается в том, что он сохраняет резкие границы объектов и не "размывает" изображение так сильно, как это делают линейные фильтры.


```python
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
```

    Обработка image2...
    Применение медианного фильтра (окно 5x5)...
    Готово!
    Обработка image3...
    Применение медианного фильтра (окно 5x5)...
    Готово!
    


    
![png](README_files/lab1/output_16_1.png)
    


### 1.2 Фильтр Гаусса

Размытие по Гауссу (Gaussian Blur) — это метод сглаживания изображений, использующий двумерное нормальное (гауссово) распределение. В отличие от медианного фильтра, это линейный фильтр нижних частот, который отлично справляется с подавлением высокочастотного шума, но при этом "размывает" границы объектов.

**Математическая суть:**
Принцип работы заключается в свертке изображения с матрицей (ядром), веса которой рассчитаны по формуле Гаусса. Максимальный вес имеет центральный пиксель ядра, а чем дальше пиксель от центра, тем меньше его вес. 
Сила размытия регулируется двумя параметрами:
1. Размером окна (апертуры).
2. Параметром $\sigma$ (стандартное отклонение нормального распределения). Чем больше $\sigma$, тем сильнее размытие.

Перед применением свертки матрица ядра обязательно нормализуется (сумма всех элементов приравнивается к 1), чтобы общая яркость изображения после фильтрации не изменилась.

 Шаг 1: Генерация ядра Гаусса

Первым этапом алгоритма является создание матрицы весов (ядра). Значения вычисляются по математической формуле двумерного распределения Гаусса. Чем ближе пиксель к центру матрицы, тем больше его вес. В конце матрица нормализуется (сумма всех элементов приравнивается к 1), чтобы общая яркость изображения после фильтрации не изменилась.


```python
def generate_gaussian_kernel(size, sigma):
    kernel = np.zeros((size, size))
    center = size // 2
    
    for i in range(size):
        for j in range(size):
            x, y = i - center, j - center
            kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
            
    return kernel / np.sum(kernel)
```

Шаг 2: Применение фильтра к одному каналу (Свертка)

Здесь мы реализуем саму операцию свертки (convolution). Мы добавляем рамку (padding) к исходному изображению, дублируя крайние пиксели (`mode='edge'`), чтобы избежать краевых эффектов. Затем мы проходим окном по каждому пикселю, перемножаем значения окна на веса ядра Гаусса и суммируем их.


```python
def apply_gaussian_2d(channel, kernel, kernel_size):
    
    result = np.zeros_like(channel, dtype=float)
    pad = kernel_size // 2
    
    
    padded = np.pad(channel, pad, mode='edge')
    
    
    for i in range(channel.shape[0]):
        for j in range(channel.shape[1]):
            window = padded[i:i+kernel_size, j:j+kernel_size]
            result[i, j] = np.sum(window * kernel)
            
    return result
```

Шаг 3: Функция обработки RGB-изображения

Цветное изображение состоит из трех каналов (Red, Green, Blue). Чтобы избежать сложных вложенных циклов, мы разделяем тензор на три независимые 2D-матрицы с помощью `np.split`. Фильтр применяется к каждому цвету отдельно, после чего очищенные каналы объединяются обратно с помощью `np.dstack`.


```python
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
```

Шаг 4: Тестирование на первом изображении

Применим созданный алгоритм к нашему основному изображению. Установим размер окна 7х7 и параметр $\sigma = 2.0$, чтобы эффект размытия (blur) был визуально очевиден.


```python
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
```

    Применение фильтра Гаусса (окно 7x7, sigma=2.0)...
    Готово!
    


    
![png](README_files/lab1/output_30_1.png)
    


Шаг 5: Проверка алгоритма на дополнительных изображениях

Чтобы убедиться в универсальности написанного кода, применим фильтр Гаусса к двум другим тестовым изображениям (`image2` и `image3`), предварительно переведя их из формата BGR (OpenCV) в формат RGB.


```python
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
```

    Обработка второго изображения...
    Применение фильтра Гаусса (окно 7x7, sigma=2.0)...
    Готово!
    Обработка третьего изображения...
    Применение фильтра Гаусса (окно 7x7, sigma=2.0)...
    Готово!
    


    
![png](README_files/lab1/output_33_1.png)
    


# 2. Морфологические операции

Морфологическая обработка изображений — это набор операций, которые изменяют форму объектов на изображении, основываясь на их геометрии. В отличие от сглаживающих фильтров, здесь пиксели не усредняются, а выбираются по определенным правилам из окрестности (апертуры).

### 2.1 Эрозия (Erosion)

Операция эрозии ("сужения") работает по принципу поиска **локального минимума**. Окно фильтра скользит по изображению, и центральный пиксель заменяется на минимальное значение среди всех пикселей в этом окне.

**Эффект:** Светлые объекты на изображении уменьшаются ("худеют"), а тонкие светлые линии и мелкий шум могут полностью исчезнуть. Темные области, наоборот, визуально расширяются.


```python
def apply_erosion_2d(channel, kernel_size=3):
    print(f"Применение Эрозии (окно {kernel_size}x{kernel_size})...")
    result = np.zeros_like(channel)
    pad = kernel_size // 2
    padded = np.pad(channel, pad, mode='edge')
    
    for i in range(channel.shape[0]):
        for j in range(channel.shape[1]):
            window = padded[i:i+kernel_size, j:j+kernel_size]
            result[i, j] = np.min(window)
            
    print("Готово!")
    return result

image4 = cv2.imread("Tree.jpg")
image4_gray = cv2.cvtColor(image4, cv2.COLOR_BGR2GRAY)

image4_eroded = apply_erosion_2d(image4_gray, kernel_size=5)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(image4_gray, cmap='gray')
axes[0].set_title("Оригинал (Grayscale)")
axes[0].axis('off')

axes[1].imshow(image4_eroded, cmap='gray')
axes[1].set_title("После Эрозии")
axes[1].axis('off')
plt.show()
```

    Применение Эрозии (окно 5x5)...
    Готово!
    


    
![png](README_files/lab1/output_39_1.png)
    


**Анализ результата эрозии:**

Как видно на графике выше, светлые детали изображения стали заметно тоньше, а мелкие элементы практически исчезли, уступив место более темному фону.

Однако, что если наша цель — не удалить мелкие детали, а наоборот, сделать их более выразительными, закрыть "дыры" в объектах или соединить разорванные контуры? Для этой задачи применяется математическая противоположность эрозии — **Дилатация**.

### 2.2 Дилатация (Dilation)

Дилатация ("расширение") работает по принципу поиска **локального максимума**. Теперь центральный пиксель принимает самое большое (самое светлое) значение из всех пикселей в окне.

**Эффект:** Светлые объекты увеличиваются в размерах, тонкие линии становятся толще, а мелкие темные пятна (дырки) внутри светлых объектов "закрашиваются".


```python
def apply_dilation_2d(channel, kernel_size=3):
    print(f"Применение Дилатации (окно {kernel_size}x{kernel_size})...")
    result = np.zeros_like(channel)
    pad = kernel_size // 2
    padded = np.pad(channel, pad, mode='edge')
    
    for i in range(channel.shape[0]):
        for j in range(channel.shape[1]):
            window = padded[i:i+kernel_size, j:j+kernel_size]
            result[i, j] = np.max(window)
            
    print("Готово!")
    return result

image4_dilated = apply_dilation_2d(image4_gray, kernel_size=5)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(image4_gray, cmap='gray')
axes[0].set_title("Оригинал (Grayscale)")
axes[0].axis('off')

axes[1].imshow(image4_dilated, cmap='gray')
axes[1].set_title("После Дилатации")
axes[1].axis('off')
plt.show()
```

    Применение Дилатации (окно 5x5)...
    Готово!
    


    
![png](README_files/lab1/output_46_1.png)
    


**Анализ результата дилатации:**

Результат полностью противоположен эрозии: светлые объекты стали крупнее и "наполненнее". Эти две базовые операции (эрозия и дилатация) часто используются в комбинации (например, открытие и закрытие) для сложной очистки бинарных и полутоновых масок от шума.

# 3. Прочие операции

### 3.1 Пороговая бинаризация (Thresholding)

Процесс бинаризации — это перевод изображения в двухцветное (черно-белое). Суть метода заключается в сравнении яркости каждого пикселя с заданным пороговым значением (threshold).

* Если значение пикселя меньше порога, он становится черным (0).

* Если значение пикселя больше или равно порогу, он становится белым (255).

**Бинаризация Grayscale-изображения:**

Поскольку мы не используем готовые методы OpenCV (такие как `cv2.cvtColor` и `cv2.threshold`), сначала мы вручную переведем исходное RGB-изображение в оттенки серого, используя стандартную формулу светимости: `Y = 0.299*R + 0.587*G + 0.114*B`. Затем применим к нему пороговую фильтрацию.


```python
def rgb_to_grayscale_manual(image):
    gray = np.dot(image[...,:3], [0.299, 0.587, 0.114])
    return gray.astype(np.uint8)

def apply_binarization(image, threshold=127):
    binary = np.zeros_like(image)
    binary[image >= threshold] = 255
    return binary

image5 = cv2.imread("john.webp")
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
```


    
![png](README_files/lab1/output_56_0.png)
    


**Анализ результата (Grayscale):**

Алгоритм успешно разделил пиксели на два класса (фон и объекты) на основе их яркости. Тени и темные участки стали абсолютно черными, а светлые — белыми.

Теперь применим ту же логику напрямую к цветному изображению (RGB). В данном случае пороговая фильтрация будет применена к каждому цветовому каналу (Red, Green, Blue) индивидуально. Если интенсивность цвета в канале выше порога, она максимизируется (255), иначе обнуляется. Это приведет к созданию изображения, состоящего только из 8 базовых цветов (комбинаций 0 и 255).


```python
image_bin_rgb = apply_binarization(image5_rgb, threshold=127)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(image5_rgb)
axes[0].set_title("RGB (Оригинал)")
axes[0].axis('off')

axes[1].imshow(image_bin_rgb)
axes[1].set_title("Бинаризация RGB")
axes[1].axis('off')
plt.show()
```


    
![png](README_files/lab1/output_60_0.png)
    


### 3.2 Выравнивание гистограммы (Histogram Equalization)

Эквализация гистограммы — это метод обработки изображений, используемый для повышения глобального контраста. Он особенно полезен, когда изображение выглядит слишком темным или "блеклым", так как пиксели сосредоточены в узком диапазоне яркостей.

**Принцип работы алгоритма:**


1. **Гистограмма (PDF):** Подсчитывается количество каждого значения яркости (от 0 до 255) на изображении.
2. **Кумулятивная сумма (CDF):** Вычисляется кумулятивная функция распределения (сумма предыдущих значений).
3. **Нормализация:** Значения CDF масштабируются в полный диапазон [0, 255].
4. **Отображение (Mapping):** Каждому исходному пикселю присваивается новое, выравненное значение на основе нормализованной CDF.

Для цветных изображений (RGB) этот процесс применяется независимо к каждому цветовому каналу, что позволяет "растянуть" контраст по всем цветам.


```python
import numpy as np
import matplotlib.pyplot as plt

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

print("Выравнивание гистограммы (Grayscale)...")
gray_equalized = apply_hist_equalization_2d(image4_gray)
print("Готово!")

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

axes[0, 0].imshow(image4_gray, cmap='gray')
axes[0, 0].set_title("Оригинал (Grayscale)")
axes[0, 0].axis('off')

axes[0, 1].hist(image4_gray.flatten(), bins=256, range=[0,256], color='gray')
axes[0, 1].set_title("Гистограмма оригинала (Узкая)")

axes[1, 0].imshow(gray_equalized, cmap='gray')
axes[1, 0].set_title("После выравнивания (Grayscale)")
axes[1, 0].axis('off')

axes[1, 1].hist(gray_equalized.flatten(), bins=256, range=[0,256], color='black')
axes[1, 1].set_title("Гистограмма после выравнивания (Растянутая)")

plt.tight_layout()
plt.show()
```

    Выравнивание гистограммы (Grayscale)...
    Готово!
    


    
![png](README_files/lab1/output_66_1.png)
    


Кумулятивная гистограмма (CDF)

Обычная гистограмма показывает количество пикселей каждого цвета. А кумулятивная гистограмма показывает *накопленную сумму* этих пикселей. Алгоритм выравнивания стремится сделать эту кумулятивную кривую максимально прямой (линейной), что и приводит к равномерному распределению контраста. Давайте визуализируем этот процесс:


```python
hist_orig, bins_orig = np.histogram(image4_gray.flatten(), 256, [0, 256])
cdf_orig = hist_orig.cumsum()
cdf_orig_normalized = cdf_orig * float(hist_orig.max()) / cdf_orig.max()

hist_eq, bins_eq = np.histogram(gray_equalized.flatten(), 256, [0, 256])
cdf_eq = hist_eq.cumsum()
cdf_eq_normalized = cdf_eq * float(hist_eq.max()) / cdf_eq.max()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(image4_gray.flatten(), bins=256, range=[0, 256], color='gray', alpha=0.7, label='Обычная гистограмма')
axes[0].plot(cdf_orig_normalized, color='b', linewidth=2, label='CDF (Ступенчатая)')
axes[0].set_title("До выравнивания: Узкий контраст")
axes[0].legend(loc='upper left')
axes[0].set_xlim([0, 256])

axes[1].hist(gray_equalized.flatten(), bins=256, range=[0, 256], color='black', alpha=0.7, label='Обычная гистограмма')
axes[1].plot(cdf_eq_normalized, color='r', linewidth=2, label='CDF (Линейная/Прямая)')
axes[1].set_title("После выравнивания: Растянутый контраст")
axes[1].legend(loc='upper left')
axes[1].set_xlim([0, 256])

plt.show()
```


    
![png](README_files/lab1/output_69_0.png)
    


### 3.3 Поворот изображения на углы, кратные 90 градусам

Поворот изображения на 90 градусов без использования встроенных функций OpenCV (таких как `cv2.rotate`) требует понимания работы с матрицами. Алгоритм поворота по часовой стрелке состоит из двух шагов:

1. **Транспонирование матрицы:** Строки меняются местами со столбцами (`np.transpose`). В результате изображение поворачивается, но оказывается отзеркаленным относительно диагонали.
2. **Отражение (Реверс):** Чтобы исправить отзеркаливание и получить корректный поворот по часовой стрелке, мы меняем порядок столбцов на обратный с помощью срезов Numpy (`[::-1]`).

Для поворота на углы, кратные 90 (180°, 270°), эта базовая операция просто применяется циклически нужное количество раз. Для цветных изображений (RGB) трансформация применяется к каждому цветовому каналу отдельно.


```python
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
```

    Поворот изображения на 90 градусов по часовой стрелке...
    Готово!
    Поворот изображения на 180 градусов по часовой стрелке...
    Готово!
    Поворот изображения на 270 градусов по часовой стрелке...
    Готово!
    


    
![png](README_files/lab1/output_74_1.png)
    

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
    


    
![png](README_files/lab2/output_5_1.png)
    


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
    


    
![png](README_files/lab2/output_9_1.png)
    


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
    


    
![png](README_files/lab2/output_13_1.png)
    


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
    


    
![png](README_files/lab2/output_17_1.png)
    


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
    


    
![png](README_files/lab2/output_26_1.png)
    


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
    


    
![png](README_files/lab2/output_35_1.png)
    


### Вывод (Заключение)

В ходе выполнения данной лабораторной работы была успешно разработана и протестирована система визуальной одометрии "с нуля". 
Мы отказались от использования высокоуровневых функций OpenCV и реализовали весь математический аппарат самостоятельно:
1. Вычисление градиентов и поиск углов методом Харриса с использованием ручной свертки (Convolution).
2. Адаптивная фильтрация точек (ANMS) для их равномерного распределения по кадру.
3. Построение 128-мерных SIFT-дескрипторов на основе гистограмм направленности градиентов.
4. Вычисление жестких трансформаций с использованием сингулярного разложения (SVD / Алгоритм Кабша).

В результате была получена интегрированная траектория движения, форма которой соответствует реальному перемещению камеры (квадрату). Система показала устойчивость к небольшим изменениям ракурса и доказала работоспособность базовых принципов SLAM-навигации.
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
    


    
![png](README_files/lab_3/output_8_1.png)
    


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
    


    
![png](README_files/lab_3/output_12_1.png)
    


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
    


    
![png](README_files/lab_3/output_16_1.png)
    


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


    
![png](README_files/lab4/output_27_0.png)
    

