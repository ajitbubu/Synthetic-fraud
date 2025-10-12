# backend/biometrics/x_lstm.py
import tensorflow as tf
from tensorflow.keras.layers import Layer, LSTM, Dense, Concatenate

class X_LSTM(Layer):
    def __init__(self, units, return_sequences=False, **kwargs):
        super(X_LSTM, self).__init__(**kwargs)
        self.units = units
        self.return_sequences = return_sequences
        self.lstm_fwd = LSTM(units, return_sequences=return_sequences)
        self.lstm_bwd = LSTM(units, return_sequences=return_sequences, go_backwards=True)
        self.concat = Concatenate()

    def call(self, inputs):
        fwd = self.lstm_fwd(inputs)
        bwd = self.lstm_bwd(inputs)
        return self.concat([fwd, bwd])

class X_LSTM_Model(tf.keras.Model):
    def __init__(self, num_classes=2):
        super(X_LSTM_Model, self).__init__()
        self.x_lstm1 = X_LSTM(128, return_sequences=True)
        self.bn1 = tf.keras.layers.BatchNormalization()
        self.dropout1 = tf.keras.layers.Dropout(0.3)
        self.x_lstm2 = X_LSTM(64)
        self.bn2 = tf.keras.layers.BatchNormalization()
        self.dropout2 = tf.keras.layers.Dropout(0.3)
        self.dense = tf.keras.layers.Dense(num_classes, activation='softmax')
        
    def call(self, inputs, training=False):
        x = self.x_lstm1(inputs)
        x = self.bn1(x, training=training)
        x = self.dropout1(x, training=training)
        x = self.x_lstm2(x)
        x = self.bn2(x, training=training)
        x = self.dropout2(x, training=training)
        return self.dense(x)