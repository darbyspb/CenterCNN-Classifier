import tensorflow as tf
from tensorflow.keras import layers, regularizers, Model
from config import IMAGE_SIZE, DROPOUT, L2_REG, LEARNING_RATE

def block(x, filters, name):
    reg = regularizers.l2(L2_REG)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                      kernel_regularizer=reg, name=f"{name}_conv1")(x)
    x = layers.BatchNormalization(name=f"{name}_bn1")(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                      kernel_regularizer=reg, name=f"{name}_conv2")(x)
    x = layers.BatchNormalization(name=f"{name}_bn2")(x)
    return layers.Activation("relu")(x)

def build_model():
    inp = layers.Input((IMAGE_SIZE, IMAGE_SIZE, 1), name="matrix")
    s1 = block(inp, 16, "enc1")
    p1 = layers.MaxPooling2D()(s1)       # 32x32
    s2 = block(p1, 32, "enc2")
    p2 = layers.MaxPooling2D()(s2)       # 16x16
    s3 = block(p2, 64, "enc3")
    p3 = layers.MaxPooling2D()(s3)       # 8x8
    b = block(p3, 96, "bottleneck")

    # Global heads: class and object count.
    g = layers.GlobalAveragePooling2D()(b)
    g = layers.Dense(96, activation="relu",
                     kernel_regularizer=regularizers.l2(L2_REG))(g)
    g = layers.Dropout(DROPOUT)(g)
    class_out = layers.Dense(1, activation="sigmoid", name="class_output")(g)
    count_out = layers.Dense(4, activation="softmax", name="count_output")(g)

    # Spatial decoder for a 64x64 center heatmap.
    d = layers.UpSampling2D()(b)
    d = layers.Concatenate()([d, s3])
    d = block(d, 64, "dec3")
    d = layers.UpSampling2D()(d)
    d = layers.Concatenate()([d, s2])
    d = block(d, 32, "dec2")
    d = layers.UpSampling2D()(d)
    d = layers.Concatenate()([d, s1])
    d = block(d, 16, "dec1")
    heat = layers.Conv2D(1, 1, activation="sigmoid", name="heatmap_output")(d)

    model = Model(inp, {
        "class_output": class_out,
        "count_output": count_out,
        "heatmap_output": heat,
    })
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss={
            "class_output": "binary_crossentropy",
            "count_output": "sparse_categorical_crossentropy",
            "heatmap_output": "mse",
        },
        loss_weights={
            "class_output": 1.0,
            "count_output": 0.7,
            "heatmap_output": 8.0,
        },
        metrics={
            "class_output": [
                tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                tf.keras.metrics.AUC(name="auc"),
            ],
            "count_output": [tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
        },
    )
    return model
