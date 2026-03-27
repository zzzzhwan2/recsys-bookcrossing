# 필요한 라이브러리 임포트
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, Flatten, Dense, Concatenate, Activation
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adamax
from tensorflow.keras.callbacks import ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# GPU 메모리 증가 활성화 (메모리 할당 오류 방지)
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

# CSV 파일 데이터 로드
df = pd.read_csv('/content/drive/MyDrive/recommendation2/project/bookcrossingdata/final_ratings.csv')

# 모델 학습용 column 선택
df = df[['userID', 'country', 'age', 'ISBN(new)', 'year', 'publisher', 'author', 'title', 'rating']]

# 범주형 변수 인코딩을 위한 LabelEncoder 초기화
le = LabelEncoder()

# 범주형 변수 인코딩
df['userID'] = le.fit_transform(df['userID'])
df['country'] = le.fit_transform(df['country'])
df['ISBN(new)'] = le.fit_transform(df['ISBN(new)'])
df['publisher'] = le.fit_transform(df['publisher'])
df['author'] = le.fit_transform(df['author'])
df['title'] = le.fit_transform(df['title'])

# 데이터를 훈련 세트와 테스트 세트로 분할
train_df, test_df = train_test_split(df, test_size=0.3, random_state=42)

# 모델 아키텍처를 위한 변수 초기화
N_USERS = df['userID'].nunique()
N_COUNTRIES = df['country'].nunique()
N_BOOKS = df['ISBN(new)'].nunique()
N_PUBLISHERS = df['publisher'].nunique()
N_AUTHORS = df['author'].nunique()
N_TITLES = df['title'].nunique()
K = 100  # 임베딩 차원
reg = 0.0001  # 정규화 파라미터
mu = train_df['rating'].mean()  # 훈련데이터 전체 평균 평점

# 입력 레이어 정의
user = Input(shape=(1,))
country = Input(shape=(1,))
age = Input(shape=(1,))
book = Input(shape=(1,))
year = Input(shape=(1,))
publisher = Input(shape=(1,))
author = Input(shape=(1,))
title = Input(shape=(1,))

# 임베딩 레이어 정의
user_embedding = Embedding(N_USERS, K, embeddings_regularizer=l2(reg))(user)
country_embedding = Embedding(N_COUNTRIES, K, embeddings_regularizer=l2(reg))(country)
book_embedding = Embedding(N_BOOKS, K, embeddings_regularizer=l2(reg))(book)
publisher_embedding = Embedding(N_PUBLISHERS, K, embeddings_regularizer=l2(reg))(publisher)
author_embedding = Embedding(N_AUTHORS, K, embeddings_regularizer=l2(reg))(author)
title_embedding = Embedding(N_TITLES, K, embeddings_regularizer=l2(reg))(title)

# 임베딩 레이어 평탄화
user_flat = Flatten()(user_embedding)
country_flat = Flatten()(country_embedding)
book_flat = Flatten()(book_embedding)
publisher_flat = Flatten()(publisher_embedding)
author_flat = Flatten()(author_embedding)
title_flat = Flatten()(title_embedding)

# 모델의 wide 부분 정의
wide_inputs = Concatenate()([user_flat, country_flat, book_flat, publisher_flat, author_flat, title_flat])
wide = Dense(32, activation='relu')(wide_inputs)

# 모델의 deep 부분 정의
deep_inputs = Concatenate()([user_flat, country_flat, book_flat, publisher_flat, author_flat, title_flat,
                             layers.Reshape((1,))(age), layers.Reshape((1,))(year)])
deep = Dense(256, activation='relu')(deep_inputs)
deep = Dense(128, activation='relu')(deep)
deep = Dense(64, activation='relu')(deep)

# wide와 deep 부분 결합
combined = Concatenate()([wide, deep])
output = Dense(1)(combined)

# 모델 정의 및 컴파일
with tf.device('/GPU:0'):  # GPU를 사용하여 모델 컴파일
    model = Model(inputs=[user, country, age, book, year, publisher, author, title], outputs=output)
    model.compile(loss='mean_squared_error', optimizer=Adamax(learning_rate=0.001), metrics=['mean_squared_error'])

# 모델 요약 출력
model.summary()

# 최상의 모델 저장을 위한 체크포인트 정의
checkpoint_path = 'CheckPoint.weights.h5'
checkpoint = ModelCheckpoint(checkpoint_path, save_best_only=True, save_weights_only=True,
                             monitor='val_mean_squared_error', verbose=1)

# 모델 훈련
with tf.device('/GPU:0'):  # GPU를 사용하여 모델 훈련
    result = model.fit(
        x=[train_df['userID'], train_df['country'], train_df['age'], train_df['ISBN(new)'],
           train_df['year'], train_df['publisher'], train_df['author'], train_df['title']],
        y=train_df['rating'] - mu,
        callbacks=[checkpoint],
        epochs=50, #에포크
        batch_size=128, #배치사이즈
        validation_data=( #검증데이터 설정
            [test_df['userID'], test_df['country'], test_df['age'], test_df['ISBN(new)'],
             test_df['year'], test_df['publisher'], test_df['author'], test_df['title']],
            test_df['rating'] - mu
        )
    )

# 평가를 위한 RMSE 함수 정의
def RMSE(y_true, y_pred):
    return np.sqrt(np.mean((np.array(y_true) - np.array(y_pred))**2))

# 최상의 모델 가중치 로드
model.load_weights(checkpoint_path)

# 테스트 세트에 대한 예측
with tf.device('/GPU:0'):  # GPU를 사용하여 예측
    y_pred = model.predict([test_df['userID'], test_df['country'], test_df['age'], test_df['ISBN(new)'],
                            test_df['year'], test_df['publisher'], test_df['author'], test_df['title']]) + mu #훈련데이터 평균 평점을 더해 de-normalize 수행
y_true = test_df['rating']

# RMSE 출력
print(f"RMSE: {RMSE(y_true, y_pred)}")