import tensorflow as tf
import random
import matplotlib.pyplot as plt
import logging
import sys
from datetime import datetime

class EpochLogger(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        logging.info(f"Starting Epoch {epoch + 1}/100")
    
    def on_epoch_end(self, epoch, logs=None):
        logging.info(f"Epoch {epoch + 1}/100 completed:")
        logging.info(f"  - Training Loss: {logs['loss']:.4f}")
        logging.info(f"  - Training Accuracy: {logs['accuracy']:.4f}")
        logging.info("-" * 50)

class HandwrittenDigits:
    def __init__(self):
        self.setup_logging()
        
        mnist = tf.keras.datasets.mnist
        (self.x_train, self.y_train), (self.x_test, self.y_test) = mnist.load_data()
        self.x_train, self.x_test = self.x_train / 255.0, self.x_test / 255.0
        
        logging.info("Dataset loaded and normalized")
    
    def setup_logging(self):
        # Create log filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = f"training_log_{timestamp}.txt"
        
        # Configure logging to write to both file and console
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_filename, encoding='utf-8'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        
        logging.info(f"Logging started - Log file: {log_filename}")
        logging.info("=" * 60)

    def get_train_data(self):
        return self.x_train, self.y_train

    def get_test_data(self):
        return self.x_test, self.y_test

    def show_images(self, images, title_texts):
        cols = 10
        rows = int(len(images) / cols) + 1
        plt.figure(figsize=(30,10))
        index = 1
        for x in zip(images, title_texts):
            image = x[0]
            title_text = x[1]
            plt.subplot(rows, cols, index)
            plt.imshow(image, cmap=plt.cm.gray)
            if (title_text != ''):
                plt.title(title_text, fontsize = 15);
            index += 1        
        plt.show()

    def print_some_samples(self):
        images_2_show = []
        titles_2_show = []
        for i in range(0, 10):
            r = random.randint(1, 60000)
            images_2_show.append(self.x_train[r])
            titles_2_show.append('[' + str(r) + '] = ' + str(self.y_train[r]))

        for i in range(0, 10):
            r = random.randint(1, 10000)
            images_2_show.append(self.x_test[r])
            titles_2_show.append('[' + str(r) + '] = ' + str(self.y_test[r]))

        self.show_images(images_2_show, titles_2_show)

    def train_model(self):
        logging.info("Building neural network model...")
        model = tf.keras.models.Sequential([
        tf.keras.layers.Flatten(input_shape=(28, 28)),
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dense(10, activation='softmax')
        ])

        model.compile(optimizer='adam',
                    loss='sparse_categorical_crossentropy',
                    metrics=['accuracy'])
        
        logging.info("Model compiled successfully")
        logging.info("Starting training...")

        # Custom callback for detailed epoch logging

        # Create callback instance
        logger_callback = EpochLogger()

        model.fit(self.x_train, self.y_train, epochs=100, 
                 callbacks=[logger_callback], verbose=1)
        
        logging.info("Training completed!")
        model.save('handwritten_digits.model')
        logging.info("Model saved as 'handwritten_digits.model'")

        return model
    
    def load_model(self):
        model = tf.keras.models.load_model('handwritten_digits.model')
        return model

if __name__ == "__main__":
    hd = HandwrittenDigits()
    model = hd.load_model()
    # hd.print_some_samples()
    # model = hd.train_model()
    
    x_test, y_test = hd.get_test_data()

    logging.info("Evaluating model on test data...")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)

    logging.info(f"Test Results:")
    logging.info(f"  - Test Loss: {test_loss:.4f}")
    logging.info(f"  - Test Accuracy: {test_acc:.4f}")
    logging.info("=" * 60)
    logging.info("Training session completed successfully!")

    # model = hd.load_model()
    # test_loss, test_acc = model.evaluate(hd.get_test_data())
    # logging.info(f'Test accuracy (loaded model): {test_acc:.4f}')