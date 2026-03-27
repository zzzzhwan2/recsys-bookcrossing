import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error


users = pd.read_csv('/content/drive/MyDrive/추천/user(최종전처리완료).csv')
books = pd.read_csv('/content/drive/MyDrive/추천/book(최종전처리완료).csv')
ratings = pd.read_csv('/content/drive/MyDrive/추천/BX-Book-Ratings.csv')
ratings.columns = ['userID','ISBN','rating']
ratings.head()
# 암시적 평가인 0 분리
final_ratings = ratings[ratings['rating'] != 0]
final_ratings = final_ratings.merge(users, on='userID', how='inner')
final_ratings = final_ratings.merge(books, on='ISBN', how='inner')




# DeepFM 모델 정의
class DeepFM(tf.keras.Model):
    def __init__(self, feature_size, field_size, embedding_size=8, deep_layers=[32, 32], dropout_rate=0.5, l2_reg=1e-4):
        super(DeepFM, self).__init__()
        self.feature_size = feature_size
        self.field_size = field_size
        self.embedding_size = embedding_size
        self.l2_reg = l2_reg

        # FM Components
        self.feature_embeddings = tf.keras.layers.Embedding(
            input_dim=feature_size, output_dim=embedding_size,
            embeddings_regularizer=tf.keras.regularizers.l2(l2_reg)
        )
        self.feature_bias = tf.keras.layers.Embedding(
            input_dim=feature_size, output_dim=1,
            embeddings_regularizer=tf.keras.regularizers.l2(l2_reg)
        )

        # Deep Components
        self.deep_layers = [tf.keras.layers.Dense(units, activation='relu',
                                                  kernel_regularizer=tf.keras.regularizers.l2(l2_reg))
                            for units in deep_layers]
        self.dropout = tf.keras.layers.Dropout(dropout_rate)

        # Output Layer
        self.output_layer = tf.keras.layers.Dense(1, activation=None)

    def call(self, inputs):
    # Inputs: (feat_index, feat_value)
      feat_index, feat_value = inputs  # None * F, None * F

      # Embedding layer
      embeddings = self.feature_embeddings(feat_index)  # None * F * K
      feat_value = tf.cast(feat_value, tf.float32)  # 데이터 타입 변환 (int64 -> float32)
      feat_value = tf.expand_dims(feat_value, axis=-1)  # None * F * 1
      embeddings = embeddings * feat_value  # Feature-wise multiplication

      # First-order term
      first_order = tf.reduce_sum(self.feature_bias(feat_index) * feat_value, axis=1)  # None * 1

      # Second-order term
      summed_features_emb = tf.reduce_sum(embeddings, axis=1)  # None * K
      squared_sum_features_emb = tf.square(summed_features_emb)  # None * K
      squared_features_emb = tf.square(embeddings)
      sum_squared_features_emb = tf.reduce_sum(squared_features_emb, axis=1)  # None * K
      second_order = 0.5 * (squared_sum_features_emb - sum_squared_features_emb)  # None * K

      # Deep component
      y_deep = tf.reshape(embeddings, shape=(-1, self.field_size * self.embedding_size))  # None * (F*K)
      for layer in self.deep_layers:
          y_deep = layer(y_deep)
      y_deep = self.dropout(y_deep)

      # Concatenate FM and Deep components
      concat_input = tf.concat([first_order, second_order, y_deep], axis=1)
      output = self.output_layer(concat_input)
      return output



# RMSE 계산 함수
def calculate_rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


# 데이터 준비
# final_ratings 데이터 사용
# userID, ISBN(new), country, age, title, publisher, year, author -> feature
# rating -> label
features = ['userID', 'ISBN(new)', 'region_usa_state_europe_combine', 'age_region_usa_state_europe_combine', 'year']
label = 'rating'

# Label Encoding 및 전처리
encoders = {col: LabelEncoder() for col in features}
for col in features:
    final_ratings[col] = encoders[col].fit_transform(final_ratings[col])

# Train/Test Split (7:3 비율)
X = final_ratings[features]
y = final_ratings[label]
Xi_train, Xi_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Field Value 설정 (모든 값 1로 설정)
Xv_train = np.ones_like(Xi_train)
Xv_test = np.ones_like(Xi_test)

# Feature Size와 Field Size 정의
feature_size = X.max().max() + 1  # 고유 feature 개수
field_size = len(features)  # 필드 개수


# 모델 학습
model = DeepFM(feature_size, field_size)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss='mse')  # Mean Squared Error Loss 사용

# 학습 데이터 생성
batch_size = 256
train_data = tf.data.Dataset.from_tensor_slices(((Xi_train, Xv_train), y_train)).batch(batch_size)
test_data = tf.data.Dataset.from_tensor_slices(((Xi_test, Xv_test), y_test)).batch(batch_size)

# 모델 학습
epochs = 10
model.fit(train_data, epochs=epochs)

# 예측
y_pred = model.predict(test_data).flatten()

# 성능 평가 (RMSE)
rmse = calculate_rmse(y_test, y_pred)
print(f"RMSE: {rmse}")
