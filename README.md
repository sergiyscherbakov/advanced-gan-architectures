# Advanced GAN Architectures: cGAN, WGAN, DCGAN

Проект демонструє три прогресивні архітектури Generative Adversarial Networks:
1. **Conditional GAN (cGAN)** - контрольована генерація з використанням міток класів
2. **Wasserstein GAN (WGAN)** - стабільне навчання з Wasserstein distance та gradient penalty
3. **Deep Convolutional GAN (DCGAN)** - класична convolutional архітектура для генерації зображень

## Автор
**Розробник:** Сергій Щербаков
**Email:** sergiyscherbakov@ukr.net
**Telegram:** @s_help_2010

### 💰 Підтримати розробку
Задонатити на каву USDT (BINANCE SMART CHAIN):
**`0xDFD0A23d2FEd7c1ab8A0F9A4a1F8386832B6f95A`**

---

## 📋 Зміст
- [Опис проекту](#опис-проекту)
- [Частина 1: Conditional GAN (cGAN)](#частина-1-conditional-gan-cgan)
- [Частина 2: Wasserstein GAN (WGAN)](#частина-2-wasserstein-gan-wgan)
- [Частина 3: Deep Convolutional GAN (DCGAN)](#частина-3-deep-convolutional-gan-dcgan)
- [Порівняння архітектур](#порівняння-архітектур)
- [Структура проекту](#структура-проекту)
- [Технічні вимоги](#технічні-вимоги)
- [Інструкції по запуску](#інструкції-по-запуску)
- [Результати](#результати)

---

## Опис проекту

Цей проект є комплексним дослідженням еволюції GAN архітектур від базової моделі до більш просунутих варіантів. Кожна архітектура вирішує специфічні проблеми попередніх версій:

- **cGAN**: Додає можливість контролю над генерацією через додаткові умови (labels)
- **WGAN**: Вирішує проблему нестабільності навчання через Wasserstein distance
- **DCGAN**: Використовує convolutional layers для покращення якості зображень

### Основні завдання:
Генерація рукописних цифр MNIST з різними підходами до архітектури та функції втрат.

---

## Частина 1: Conditional GAN (cGAN)

### Концепція

**Conditional GAN** розширює базову GAN, додаючи можливість контролю над процесом генерації через додаткову інформацію (умови). В нашому випадку - це мітки класів цифр (0-9).

**Формула cGAN:**
```
min_G max_D V(D,G) = E[log D(x|y)] + E[log(1 - D(G(z|y)))]
```

Де `y` - додаткова умова (label).

**Переваги:**
- Контрольована генерація (можна вибрати, яку цифру генерувати)
- Краща якість для специфічних класів
- Можливість навчання на структурованих даних

### Архітектура cGAN

#### Generator (Генератор)

```python
def make_generator():
    noise_input = layers.Input(shape=(noise_dim,))        # [None, 100]
    label_input = layers.Input(shape=(1,))                # [None, 1]

    # Embedding для міток
    label_embedding = layers.Embedding(num_classes, 50)(label_input)  # [None, 1, 50]
    label_embedding = layers.Flatten()(label_embedding)              # [None, 50]

    # Об'єднання шуму та embedding
    combined_input = layers.Concatenate()([noise_input, label_embedding])  # [None, 150]

    x = layers.Dense(7 * 7 * 256)(combined_input)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Reshape((7, 7, 256))(x)

    x = layers.Conv2DTranspose(128, 4, strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Conv2DTranspose(64, 4, strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Conv2D(1, 4, padding='same', activation='tanh')(x)  # [None, 28, 28, 1]

    model = models.Model([noise_input, label_input], x, name='generator')
    return model
```

**Ключові елементи:**

1. **Два входи:**
   - `noise_input`: Випадковий шум [100]
   - `label_input`: Мітка класу [1]

2. **Embedding Layer:**
   - Перетворює дискретну мітку в continuous vector
   - `Embedding(10, 50)`: 10 класів → 50-dimensional vectors
   - Дозволяє моделі навчитися представленню класів

3. **Concatenate:**
   - Об'єднує шум [100] + embedding [50] = [150]
   - Generator отримує інформацію про бажаний клас

4. **Architecture:**
   - Dense → 7×7×256
   - Conv2DTranspose → 14×14×128
   - Conv2DTranspose → 28×28×64
   - Conv2D → 28×28×1

#### Discriminator (Дискримінатор)

```python
def make_discriminator():
    image_input = layers.Input(shape=(28, 28, 1))
    label_input = layers.Input(shape=(1,))

    # Embedding для міток
    label_embedding = layers.Embedding(num_classes, 50)(label_input)
    label_embedding = layers.Flatten()(label_embedding)
    label_embedding = layers.Dense(28 * 28)(label_embedding)
    label_embedding = layers.Reshape((28, 28, 1))(label_embedding)

    # Конкатенація зображення та label embedding
    combined_input = layers.Concatenate()([image_input, label_embedding])  # [None, 28, 28, 2]

    x = layers.Conv2D(64, 4, strides=2, padding='same')(combined_input)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Conv2D(128, 4, strides=2, padding='same')(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(1, activation='sigmoid')(x)

    model = models.Model([image_input, label_input], x, name='discriminator')
    return model
```

**Ключові елементи:**

1. **Два входи:**
   - `image_input`: Зображення [28, 28, 1]
   - `label_input`: Мітка класу [1]

2. **Label Spatial Embedding:**
   - Embedding [50] → Dense [784] → Reshape [28, 28, 1]
   - Створює просторову карту для кожного класу
   - Дозволяє дискримінатору "бачити" очікуваний клас

3. **Channel Concatenation:**
   - Image [28, 28, 1] + Label [28, 28, 1] = [28, 28, 2]
   - Дискримінатор обробляє обидва канали одночасно

### Training Loop

```python
class CGAN(models.Model):
    def train_step(self, data):
        real_images, real_labels = data
        batch_size = tf.shape(real_images)[0]

        noise = tf.random.normal([batch_size, noise_dim])
        generated_images = self.generator([noise, real_labels], training=True)

        # Train Discriminator
        with tf.GradientTape() as disc_tape:
            real_output = self.discriminator([real_images, real_labels], training=True)
            fake_output = self.discriminator([generated_images, real_labels], training=True)

            disc_loss_real = self.loss_fn(tf.ones_like(real_output), real_output)
            disc_loss_fake = self.loss_fn(tf.zeros_like(fake_output), fake_output)
            disc_loss = disc_loss_real + disc_loss_fake

        disc_gradients = disc_tape.gradient(disc_loss, self.discriminator.trainable_variables)
        self.d_optimizer.apply_gradients(zip(disc_gradients, self.discriminator.trainable_variables))

        # Train Generator
        with tf.GradientTape() as gen_tape:
            generated_images = self.generator([noise, real_labels], training=True)
            fake_output = self.discriminator([generated_images, real_labels], training=True)
            gen_loss = self.loss_fn(tf.ones_like(fake_output), fake_output)

        gen_gradients = gen_tape.gradient(gen_loss, self.generator.trainable_variables)
        self.g_optimizer.apply_gradients(zip(gen_gradients, self.generator.trainable_variables))

        # Metrics
        disc_acc_real = tf.reduce_mean(tf.cast(real_output > 0.5, tf.float32))
        disc_acc_fake = tf.reduce_mean(tf.cast(fake_output < 0.5, tf.float32))
        disc_acc = (disc_acc_real + disc_acc_fake) / 2
        gen_acc = tf.reduce_mean(tf.cast(fake_output > 0.5, tf.float32))

        return {
            "disc_loss": disc_loss,
            "gen_loss": gen_loss,
            "disc_acc": disc_acc,
            "gen_acc": gen_acc
        }
```

**Відмінності від звичайної GAN:**
- Генератор і дискримінатор отримують labels як додатковий вхід
- Генерація відбувається з урахуванням бажаного класу
- Дискримінатор перевіряє відповідність зображення його label

### Параметри навчання

```python
EPOCHS = 5
BATCH_SIZE = 32
noise_dim = 100
num_classes = 10
gen_lr = 0.0002
disc_lr = 0.0001
```

**Особливості:**
- `disc_lr < gen_lr`: Дискримінатор навчається повільніше
- Різні learning rates допомагають збалансувати навчання
- Embedding dimension = 50 для представлення класів

---

## Частина 2: Wasserstein GAN (WGAN)

### Концепція

**Wasserstein GAN** вирішує фундаментальну проблему нестабільності навчання GAN, використовуючи Wasserstein distance (Earth Mover's Distance) замість Jensen-Shannon divergence.

**Ключові відмінності від звичайної GAN:**

1. **Loss Function:**
   - Vanilla GAN: Binary Cross-Entropy
   - WGAN: Wasserstein Distance

2. **Discriminator → Critic:**
   - Не використовує sigmoid на виході
   - Виводить "score" замість ймовірності

3. **Gradient Penalty:**
   - Забезпечує 1-Lipschitz constraint
   - Стабілізує навчання

**Математична формула:**
```
W(Pr, Pg) = inf_{γ∈Π(Pr,Pg)} E[(x,y)~γ] [||x - y||]
```

### Wasserstein Loss

```python
@tf.function
def train_step(images):
    noise = tf.random.normal([BATCH_SIZE, noise_dim])

    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        generated_images = generator(noise, training=True)

        real_output = discriminator(images, training=True)
        fake_output = discriminator(generated_images, training=True)

        # Wasserstein loss
        gen_loss = -tf.reduce_mean(fake_output)
        disc_loss = tf.reduce_mean(fake_output) - tf.reduce_mean(real_output)

        # Gradient penalty
        alpha = tf.random.uniform([BATCH_SIZE, 1, 1, 1], 0., 1.)
        interpolated = alpha * images + (1 - alpha) * generated_images

        with tf.GradientTape() as gp_tape:
            gp_tape.watch(interpolated)
            pred = discriminator(interpolated, training=True)

        grads = gp_tape.gradient(pred, [interpolated])[0]
        norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=[1, 2, 3]))
        gp = tf.reduce_mean((norm - 1.0) ** 2)

        disc_loss += 10.0 * gp  # λ = 10

    # Apply gradients
    ...
```

**Компоненти:**

1. **Generator Loss:**
   ```python
   gen_loss = -tf.reduce_mean(fake_output)
   ```
   - Generator намагається максимізувати critic score
   - Немає логарифму (як у BCE)
   - Простіша та стабільніша

2. **Discriminator (Critic) Loss:**
   ```python
   disc_loss = tf.reduce_mean(fake_output) - tf.reduce_mean(real_output)
   ```
   - Максимізує різницю між real та fake scores
   - Чим більша різниця, тим краще discriminator

3. **Gradient Penalty:**
   ```python
   gp = tf.reduce_mean((norm - 1.0) ** 2)
   disc_loss += 10.0 * gp
   ```
   - Забезпечує 1-Lipschitz constraint
   - Інтерполяція між real та fake зображеннями
   - Норма градієнтів має бути близькою до 1
   - λ = 10 - стандартне значення penalty weight

### Gradient Penalty (детально)

**Процес:**

1. **Interpolation:**
   ```python
   alpha = tf.random.uniform([BATCH_SIZE, 1, 1, 1], 0., 1.)
   interpolated = alpha * images + (1 - alpha) * generated_images
   ```
   - Створює "проміжні" зображення між real та fake
   - alpha ∈ [0, 1] - випадковий коефіцієнт

2. **Gradient Calculation:**
   ```python
   with tf.GradientTape() as gp_tape:
       gp_tape.watch(interpolated)
       pred = discriminator(interpolated, training=True)
   grads = gp_tape.gradient(pred, [interpolated])[0]
   ```
   - Обчислює градієнт critic відносно interpolated зображень

3. **Norm Computation:**
   ```python
   norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=[1, 2, 3]))
   gp = tf.reduce_mean((norm - 1.0) ** 2)
   ```
   - Обчислює L2 норму градієнтів
   - Штрафує відхилення від норми = 1

**Чому це важливо:**
- Без penalty, critic може стати занадто сильним
- 1-Lipschitz constraint забезпечує стабільність
- Gradient penalty є альтернативою weight clipping

### Архітектура WGAN

**Generator:**
- Ідентичний до DCGAN
- Conv2DTranspose layers з BatchNormalization
- Tanh activation на виході

**Discriminator (Critic):**
```python
def make_discriminator():
    model = keras.Sequential([
        layers.Conv2D(64, (5, 5), strides=(2, 2), padding='same', input_shape=[28, 28, 1]),
        layers.LeakyReLU(),
        layers.Dropout(0.3),

        layers.Conv2D(128, (5, 5), strides=(2, 2), padding='same'),
        layers.LeakyReLU(),
        layers.Dropout(0.3),

        layers.Flatten(),
        layers.Dense(1)  # БЕЗ sigmoid!
    ])
    return model
```

**Відмінності:**
- **Немає sigmoid activation** на виході
- Виводить "score" (може бути від -∞ до +∞)
- Називається "Critic" замість "Discriminator"

### Optimizers

```python
generator_optimizer = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)
discriminator_optimizer = tf.keras.optimizers.Adam(1e-4, beta_1=0.5)
```

**Параметри:**
- Generator LR = 2×10⁻⁴
- Discriminator LR = 1×10⁻⁴ (вдвічі менший)
- β₁ = 0.5 (замість стандартного 0.9)
- Нижчий β₁ зменшує momentum для стабільності

---

## Частина 3: Deep Convolutional GAN (DCGAN)

### Концепція

**DCGAN** є "золотим стандартом" convolutional GAN архітектури. Встановлює best practices для побудови stable GAN:

**Архітектурні принципи DCGAN:**

1. ✅ Використовувати Conv2DTranspose замість upsampling + Conv
2. ✅ Використовувати BatchNormalization (крім output G та input D)
3. ✅ Видалити fully connected hidden layers
4. ✅ Використовувати ReLU в Generator (крім output - Tanh)
5. ✅ Використовувати LeakyReLU в Discriminator
6. ❌ Не використовувати pooling - тільки strided convolutions

### Архітектура DCGAN

#### Generator

```python
def make_generator():
    model = models.Sequential([
        # Input: [None, 100]
        layers.Dense(7*7*256, use_bias=False, input_shape=(NOISE_DIM,)),
        layers.BatchNormalization(),
        layers.LeakyReLU(),

        layers.Reshape((7, 7, 256)),

        # 7x7x256 → 7x7x128
        layers.Conv2DTranspose(128, (5, 5), strides=(1, 1), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(),

        # 7x7x128 → 14x14x64
        layers.Conv2DTranspose(64, (5, 5), strides=(2, 2), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(),

        # 14x14x64 → 28x28x1
        layers.Conv2DTranspose(1, (5, 5), strides=(2, 2), padding='same', use_bias=False, activation='tanh')
    ])
    return model
```

**Шари:**

1. **Dense + BatchNorm:**
   - 100 → 7×7×256 = 12,544
   - `use_bias=False`: Batch norm компенсує bias
   - BatchNorm стабілізує навчання

2. **Reshape:**
   - [None, 12544] → [None, 7, 7, 256]
   - Перетворення в 2D feature map

3. **Conv2DTranspose Blocks:**
   - Кожен блок: Conv2DTranspose + BatchNorm + LeakyReLU
   - Поступове upsampling: 7×7 → 7×7 → 14×14 → 28×28
   - Зменшення channels: 256 → 128 → 64 → 1

4. **Output Layer:**
   - Tanh activation: вихід в [-1, 1]
   - Відповідає нормалізації даних

#### Discriminator

```python
def make_discriminator():
    model = models.Sequential([
        # Input: [None, 28, 28, 1]
        layers.Conv2D(64, (5, 5), strides=(2, 2), padding='same', input_shape=[28, 28, 1]),
        layers.LeakyReLU(),
        layers.Dropout(0.3),

        # 14x14x64 → 7x7x128
        layers.Conv2D(128, (5, 5), strides=(2, 2), padding='same'),
        layers.LeakyReLU(),
        layers.Dropout(0.3),

        layers.Flatten(),
        layers.Dense(1)
    ])
    return model
```

**Шари:**

1. **Conv2D Blocks:**
   - Strided convolutions для downsampling
   - Stride=2: зменшує розмір вдвічі
   - LeakyReLU(0.2): negative slope = 0.2
   - Dropout(0.3) для регуляризації

2. **No BatchNorm в Discriminator:**
   - DCGAN guidelines рекомендують не використовувати в D
   - Dropout достатній для регуляризації

3. **Output:**
   - Dense(1) без activation для BCEWithLogits
   - Або Sigmoid для BCE

### Loss Functions

```python
cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=True)

def discriminator_loss(real_output, fake_output):
    real_loss = cross_entropy(tf.ones_like(real_output), real_output)
    fake_loss = cross_entropy(tf.zeros_like(fake_output), fake_output)
    total_loss = real_loss + fake_loss
    return total_loss

def generator_loss(fake_output):
    return cross_entropy(tf.ones_like(fake_output), fake_output)
```

**Особливості:**
- `from_logits=True`: Loss приймає raw scores (без sigmoid)
- Більш numerically stable
- Standard BCE loss для DCGAN

### Training Step

```python
@tf.function
def train_step(images, generator, discriminator, generator_optimizer, discriminator_optimizer):
    noise = tf.random.normal([BATCH_SIZE, NOISE_DIM])

    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        generated_images = generator(noise, training=True)

        real_output = discriminator(images, training=True)
        fake_output = discriminator(generated_images, training=True)

        gen_loss = generator_loss(fake_output)
        disc_loss = discriminator_loss(real_output, fake_output)

        # Calculate accuracies
        real_accuracy = tf.reduce_mean(tf.cast(real_output > 0, tf.float32))
        fake_accuracy = tf.reduce_mean(tf.cast(fake_output < 0, tf.float32))
        disc_accuracy = (real_accuracy + fake_accuracy) / 2
        gen_accuracy = tf.reduce_mean(tf.cast(fake_output > 0, tf.float32))

    gradients_of_generator = gen_tape.gradient(gen_loss, generator.trainable_variables)
    gradients_of_discriminator = disc_tape.gradient(disc_loss, discriminator.trainable_variables)

    generator_optimizer.apply_gradients(zip(gradients_of_generator, generator.trainable_variables))
    discriminator_optimizer.apply_gradients(zip(gradients_of_discriminator, discriminator.trainable_variables))

    return gen_loss, disc_loss, gen_accuracy, disc_accuracy
```

**@tf.function decorator:**
- Компілює функцію в TensorFlow graph
- Значно прискорює виконання (10-50x)
- Автоматична оптимізація

### Параметри навчання

```python
EPOCHS = 5
BATCH_SIZE = 32
NOISE_DIM = 100
learning_rate_generator = 0.0002
learning_rate_discriminator = 0.0001
```

---

## Порівняння архітектур

| Характеристика | cGAN | WGAN | DCGAN |
|----------------|------|------|-------|
| **Основна ідея** | Контрольована генерація | Стабільне навчання | Convolutional architecture |
| **Loss Function** | Binary Cross-Entropy | Wasserstein Distance | Binary Cross-Entropy |
| **Discriminator Output** | Sigmoid (ймовірність) | Linear (score) | Linear/Sigmoid |
| **Gradient Penalty** | ❌ | ✅ | ❌ |
| **Conditional Input** | ✅ (labels) | ❌ | ❌ |
| **BatchNormalization** | ✅ G + D | ✅ G only | ✅ G only |
| **Learning Rate (G)** | 0.0002 | 0.0002 | 0.0002 |
| **Learning Rate (D)** | 0.0001 | 0.0001 | 0.0001 |
| **Stability** | Середня | Висока | Середня |
| **Якість зображень** | Хороша | Дуже хороша | Хороша |
| **Контроль генерації** | ✅ Так | ❌ Ні | ❌ Ні |
| **Складність реалізації** | Середня | Висока | Низька |

### Переваги та недоліки

#### cGAN
**Переваги:**
- ✅ Контрольована генерація (вибір класу)
- ✅ Краща якість для специфічних класів
- ✅ Можливість використання додаткової інформації

**Недоліки:**
- ❌ Більш складна архітектура
- ❌ Вимагає labeled data
- ❌ Більше параметрів для навчання

#### WGAN
**Переваги:**
- ✅ Стабільне навчання
- ✅ Осмислені метрики (Wasserstein distance)
- ✅ Менше схильна до mode collapse
- ✅ Не потребує балансування G та D

**Недоліки:**
- ❌ Повільніше навчання (gradient penalty)
- ❌ Більш складна імплементація
- ❌ Вимагає більше обчислень

#### DCGAN
**Переваги:**
- ✅ Проста та ефективна архітектура
- ✅ Швидке навчання
- ✅ Хороша якість зображень
- ✅ "Золотий стандарт" для CNN-based GAN

**Недоліки:**
- ❌ Може бути нестабільною
- ❌ Схильна до mode collapse
- ❌ Вимагає ретельного balancing G та D

---

## Структура проекту

```
8/
├── r_d_lesson_8_cGAN.ipynb         # Conditional GAN implementation
├── r_d_lesson_8_WGAN.ipynb         # Wasserstein GAN implementation
├── r-d-lesson-8 -DCGAN.ipynb       # Deep Convolutional GAN implementation
├── 8.py                            # Python script (DCGAN standalone)
├── 8.docx                          # Документація завдання
├── ТЗ-8.docx                       # Технічне завдання
├── Додатково.docx                  # Додаткові матеріали
├── lesson-8.pdf                    # PDF з лекційним матеріалом
├── README.md                       # Ця документація
└── .gitignore                      # Git ignore файл
```

---

## Технічні вимоги

### Python бібліотеки

```bash
tensorflow>=2.13.0
numpy>=1.24.0
matplotlib>=3.7.0
```

### Системні вимоги

- **Python**: 3.8+
- **GPU**: Рекомендується CUDA-compatible (значно прискорює навчання)
- **RAM**: Мінімум 8GB
- **Disk Space**: 3GB для датасетів та моделей

---

## Інструкції по запуску

### 1. Conditional GAN (cGAN)

```bash
jupyter notebook r_d_lesson_8_cGAN.ipynb
```

**Генерація специфічної цифри:**
```python
# Генерувати цифру "7"
noise = tf.random.normal([1, noise_dim])
label = tf.constant([[7]])
generated = generator([noise, label], training=False)
```

### 2. Wasserstein GAN (WGAN)

```bash
jupyter notebook r_d_lesson_8_WGAN.ipynb
```

**Моніторинг Wasserstein distance:**
```python
# Wasserstein distance = D_loss (негативне значення)
print(f"Wasserstein Distance: {-disc_loss:.4f}")
```

### 3. Deep Convolutional GAN (DCGAN)

```bash
# Jupyter notebook
jupyter notebook r-d-lesson-8\ -DCGAN.ipynb

# Або Python script
python 8.py
```

---

## Результати

### Метрики навчання

**Типові значення після 5 епох:**

| Модель | Generator Loss | Discriminator Loss | Generator Accuracy | Discriminator Accuracy |
|--------|----------------|--------------------|--------------------|------------------------|
| cGAN   | 0.6-0.8       | 1.0-1.2           | 0.4-0.6           | 0.6-0.7               |
| WGAN   | -0.5 to -1.5  | 0.5-1.5           | 0.4-0.6           | 0.6-0.7               |
| DCGAN  | 0.7-0.9       | 0.9-1.1           | 0.4-0.6           | 0.6-0.7               |

**Інтерпретація:**

**Generator Loss:**
- Нижче = краще для Vanilla/DCGAN
- Від'ємне для WGAN (чим більше негативне, тим краще)

**Discriminator Accuracy:**
- ~0.5: Ідеальний баланс (не може відрізнити fake від real)
- >0.9: Discriminator занадто сильний
- <0.5: Generator обдурює discriminator

### Якість зображень

**cGAN:**
- Чіткі зображення для всіх 10 класів
- Можливість контролю над генерацією
- Краща консистентність для специфічних цифр

**WGAN:**
- Найвища якість зображень
- Менше artifacts
- Стабільна генерація протягом навчання

**DCGAN:**
- Хороша якість для більшості цифр
- Швидше навчання
- Можливі artifacts при довгому навчанні

---

## Висновки

### Що було реалізовано:

1. **Conditional GAN**:
   - ✅ Контрольована генерація через labels
   - ✅ Embedding layers для представлення класів
   - ✅ Spatial concatenation в discriminator

2. **Wasserstein GAN**:
   - ✅ Wasserstein distance loss
   - ✅ Gradient penalty для 1-Lipschitz constraint
   - ✅ Critic замість discriminator
   - ✅ Стабільне навчання без mode collapse

3. **Deep Convolutional GAN**:
   - ✅ Best practices DCGAN architecture
   - ✅ Conv2DTranspose для upsampling
   - ✅ BatchNormalization в generator
   - ✅ Strided convolutions замість pooling

### Ключові концепції:

1. **Conditional Generation**: Контроль над процесом генерації
2. **Wasserstein Distance**: Альтернатива JS divergence для стабільності
3. **Gradient Penalty**: Забезпечення Lipschitz constraint
4. **Convolutional Architecture**: Покращення якості зображень
5. **Embedding Layers**: Представлення дискретних міток

---

## Ліцензія

Цей проект створено в навчальних цілях. Використовуйте на власний розсуд.

---

## Контакти

Для питань та пропозицій:
- **Email**: sergiyscherbakov@ukr.net
- **Telegram**: @s_help_2010

**Підтримати проект**: `0xDFD0A23d2FEd7c1ab8A0F9A4a1F8386832B6f95A` (USDT BEP20)
