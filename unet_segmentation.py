import tensorflow as tf

def build_unet(input_shape=(224,224,3)):

    inputs = tf.keras.Input(input_shape)

    # Encoder
    c1 = tf.keras.layers.Conv2D(32,3,activation='relu',padding='same')(inputs)
    p1 = tf.keras.layers.MaxPooling2D()(c1)

    c2 = tf.keras.layers.Conv2D(64,3,activation='relu',padding='same')(p1)
    p2 = tf.keras.layers.MaxPooling2D()(c2)

    # Bottleneck
    b = tf.keras.layers.Conv2D(128,3,activation='relu',padding='same')(p2)

    # Decoder
    u1 = tf.keras.layers.UpSampling2D()(b)
    u1 = tf.keras.layers.Concatenate()([u1, c2])

    u2 = tf.keras.layers.UpSampling2D()(u1)
    u2 = tf.keras.layers.Concatenate()([u2, c1])

    outputs = tf.keras.layers.Conv2D(1,1,activation='sigmoid')(u2)

    model = tf.keras.Model(inputs, outputs)
    return model