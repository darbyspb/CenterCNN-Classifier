import tensorflow as tf
from tensorflow.keras import layers, regularizers, Model

from config import IMAGE_SIZE, DROPOUT, L2_REG, LEARNING_RATE


def conv_block(x, filters):
    reg = regularizers.l2(L2_REG)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                      kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                      kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return x


def build_model():
    inputs = layers.Input((IMAGE_SIZE, IMAGE_SIZE, 1), name="matrix")

    x = conv_block(inputs, 16)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.10)(x)

    x = conv_block(x, 32)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.15)(x)

    x = conv_block(x, 64)
    x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(
        64, activation="relu",
        kernel_regularizer=regularizers.l2(L2_REG)
    )(x)
    x = layers.Dropout(DROPOUT)(x)

    output = layers.Dense(1, activation="sigmoid", name="united_probability")(x)

    model = Model(inputs, output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model
