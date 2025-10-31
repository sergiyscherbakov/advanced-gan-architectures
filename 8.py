import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models
import time

# Constants
EPOCHS = 5
BATCH_SIZE = 32
NOISE_DIM = 100
num_examples_to_generate = 16
learning_rate_generator = 0.0002
learning_rate_discriminator = 0.0001

# Load and preprocess MNIST dataset
def load_mnist():
    (train_images, _), (_, _) = tf.keras.datasets.mnist.load_data()
    train_images = train_images.reshape(train_images.shape[0], 28, 28, 1).astype('float32')
    train_images = (train_images - 127.5) / 127.5
    return train_images

# Generator model
def make_generator():
    model = models.Sequential([
        layers.Dense(7*7*256, use_bias=False, input_shape=(NOISE_DIM,)),
        layers.BatchNormalization(),
        layers.LeakyReLU(),
        
        layers.Reshape((7, 7, 256)),
        
        layers.Conv2DTranspose(128, (5, 5), strides=(1, 1), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(),
        
        layers.Conv2DTranspose(64, (5, 5), strides=(2, 2), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(),
        
        layers.Conv2DTranspose(1, (5, 5), strides=(2, 2), padding='same', use_bias=False, activation='tanh')
    ])
    return model

# Discriminator model
def make_discriminator():
    model = models.Sequential([
        layers.Conv2D(64, (5, 5), strides=(2, 2), padding='same', input_shape=[28, 28, 1]),
        layers.LeakyReLU(),
        layers.Dropout(0.3),
        
        layers.Conv2D(128, (5, 5), strides=(2, 2), padding='same'),
        layers.LeakyReLU(),
        layers.Dropout(0.3),
        
        layers.Flatten(),
        layers.Dense(1)
    ])
    return model

# Loss functions
cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=True)

def discriminator_loss(real_output, fake_output):
    real_loss = cross_entropy(tf.ones_like(real_output), real_output)
    fake_loss = cross_entropy(tf.zeros_like(fake_output), fake_output)
    total_loss = real_loss + fake_loss
    return total_loss

def generator_loss(fake_output):
    return cross_entropy(tf.ones_like(fake_output), fake_output)

# Training step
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

# Training loop
def train(dataset, generator, discriminator):
    generator_optimizer = tf.keras.optimizers.Adam(learning_rate_generator, beta_1=0.5)
    discriminator_optimizer = tf.keras.optimizers.Adam(learning_rate_discriminator, beta_1=0.5)
    
    gen_losses = []
    disc_losses = []
    gen_accuracies = []
    disc_accuracies = []
    
    for epoch in range(EPOCHS):
        start = time.time()
        
        for batch_idx, image_batch in enumerate(dataset):
            g_loss, d_loss, g_acc, d_acc = train_step(
                image_batch, generator, discriminator,
                generator_optimizer, discriminator_optimizer
            )
            
            gen_losses.append(g_loss.numpy())
            disc_losses.append(d_loss.numpy())
            gen_accuracies.append(g_acc.numpy())
            disc_accuracies.append(d_acc.numpy())
            
            if batch_idx % 50 == 0:
                print(f'Epoch {epoch + 1}, Batch {batch_idx}')
                print(f'Generator Loss: {g_loss:.4f}')
                print(f'Discriminator Loss: {d_loss:.4f}')
                print(f'Generator Accuracy: {g_acc:.4f}')
                print(f'Discriminator Accuracy: {d_acc:.4f}\n')
        
        print(f'Time for epoch {epoch + 1} is {time.time()-start} sec')
    
    return gen_losses, disc_losses, gen_accuracies, disc_accuracies

# Visualization functions
def plot_metrics(gen_losses, disc_losses, gen_accuracies, disc_accuracies):
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    ax1.plot(gen_losses)
    ax1.set_title('Generator Loss')
    ax1.set_xlabel('Batch')
    ax1.set_ylabel('Loss')
    
    ax2.plot(disc_losses)
    ax2.set_title('Discriminator Loss')
    ax2.set_xlabel('Batch')
    ax2.set_ylabel('Loss')
    
    ax3.plot(gen_accuracies)
    ax3.set_title('Generator Accuracy')
    ax3.set_xlabel('Batch')
    ax3.set_ylabel('Accuracy')
    
    ax4.plot(disc_accuracies)
    ax4.set_title('Discriminator Accuracy')
    ax4.set_xlabel('Batch')
    ax4.set_ylabel('Accuracy')
    
    plt.tight_layout()
    plt.show()

def generate_and_plot_images(generator, epoch):
    noise = tf.random.normal([16, NOISE_DIM])
    generated_images = generator(noise, training=False)
    
    fig = plt.figure(figsize=(4, 4))
    for i in range(16):
        plt.subplot(4, 4, i+1)
        plt.imshow(generated_images[i, :, :, 0] * 127.5 + 127.5, cmap='gray')
        plt.axis('off')
    plt.show()

# Main execution
def main():
    # Load dataset
    train_images = load_mnist()
    train_dataset = tf.data.Dataset.from_tensor_slices(train_images)\
        .shuffle(60000)\
        .batch(BATCH_SIZE)
    
    # Create models
    generator = make_generator()
    discriminator = make_discriminator()
    
    # Train models
    gen_losses, disc_losses, gen_accuracies, disc_accuracies = train(
        train_dataset, generator, discriminator
    )
    
    # Plot metrics
    plot_metrics(gen_losses, disc_losses, gen_accuracies, disc_accuracies)
    
    # Generate final images
    generate_and_plot_images(generator, EPOCHS)
    
    # Save models
    generator.save('generator_model')
    discriminator.save('discriminator_model')
    
    # Evaluate training results
    final_gen_loss = np.mean(gen_losses[-100:])
    final_disc_loss = np.mean(disc_losses[-100:])
    final_gen_acc = np.mean(gen_accuracies[-100:])
    final_disc_acc = np.mean(disc_accuracies[-100:])
    
    print("\nFinal Training Results:")
    print(f"Generator Loss: {final_gen_loss:.4f}")
    print(f"Discriminator Loss: {final_disc_loss:.4f}")
    print(f"Generator Accuracy: {final_gen_acc:.4f}")
    print(f"Discriminator Accuracy: {final_disc_acc:.4f}")
    
    # Evaluate model status
    if final_disc_acc > 0.9 and final_gen_acc < 0.2:
        print("\nModel Status: The discriminator is too strong - model may be underfitting")
    elif final_disc_acc < 0.6 and final_gen_acc > 0.8:
        print("\nModel Status: The generator is too strong - model may be overfitting")
    else:
        print("\nModel Status: The model appears to be well-balanced")

if __name__ == "__main__":
    main()