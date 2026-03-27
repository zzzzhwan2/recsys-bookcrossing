# -*- coding: utf-8 -*-
"""
Created on Sun Dec  1 16:07:08 2024

@author: JADEE
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")


users = pd.read_csv('./Data/user(최종전처리완료).csv')
books = pd.read_csv('./Data/book(최종전처리완료).csv')
ratings = pd.read_csv('./Data/BX-Book-Ratings.csv')

ratings.columns = ['userID','ISBN','rating']
#ratings.head()

final_ratings = ratings[ratings['rating'] != 0]
#final_ratings.head()

final_ratings = final_ratings.merge(users, on='userID', how='inner')
final_ratings = final_ratings.merge(books, on='ISBN', how='inner')

final_ratings.drop(columns='location',inplace=True)

# Train/Test 데이터 분리
train_df, test_df = train_test_split(final_ratings, test_size=0.3)

# 파생변수 생성 - 훈련 데이터
# 사용자별 평점 개수
ratingby_user = train_df.groupby('userID').rating.count().reset_index(name='num_of_ratings_by_user')
train_df = train_df.merge(ratingby_user, on='userID', how='inner')
# 사용자별 평균 평점
meanratingby_user = train_df.groupby('userID').rating.mean().reset_index(name='mean_of_ratings_by_user')
train_df = train_df.merge(meanratingby_user, on='userID', how='inner')
# 도서별 평균 평점
meanratingby_book = train_df.groupby('ISBN(new)').rating.mean().reset_index(name='mean_of_ratings_by_book')
train_df = train_df.merge(meanratingby_book, on='ISBN(new)', how='inner')

# 파생변수 추가 - 테스트 데이터 (훈련 데이터 기반)
test_df = test_df.merge(ratingby_user, on='userID', how='left')
test_df = test_df.merge(meanratingby_user, on='userID', how='left')
test_df = test_df.merge(meanratingby_book, on='ISBN(new)', how='left')

test_df['num_of_ratings_by_user'].fillna(0, inplace=True)
test_df['mean_of_ratings_by_user'].fillna(train_df['mean_of_ratings_by_user'].mean(), inplace=True)
test_df['mean_of_ratings_by_book'].fillna(train_df['mean_of_ratings_by_book'].mean(), inplace=True)



df = pd.concat([train_df, test_df])
df = df.rename(columns={'ISBN(new)': 'ISBN2'})

id_mapping = {}
col2ids = ['userID', 'ISBN2', 'title', 'author', 'publisher', "city", "state", "country", "country_usa_state",
           'region_usa_state_europe_combine','region_usa_state_combine_europe', 'region(usa_state_EU_both_combine)',
           'country_small_10','country_small_10_usa_combine']
for col in col2ids:
    id_mapper = LabelEncoder()
    df[col] = id_mapper.fit_transform(df[col])
    id_mapping[col] = id_mapper



df['age'] = (df['age']-train_df['age'].mode().iloc[0]) / train_df['age'].std()

# ========================FM

# User encoding
userID_dict = {}
for i in set(df['userID']):
    userID_dict[i] = len(userID_dict)
n_user = len(userID_dict)
# Item encoding
ISBN2_dict = {}
start_point = n_user
for i in set(df['ISBN2']):
    ISBN2_dict[i] = start_point + len(ISBN2_dict)
n_item = len(ISBN2_dict)
start_point += n_item
# year encoding
year_dict = {}
for i in set(df['year']):
    year_dict[i] = start_point + len(year_dict)
n_year = len(year_dict)
start_point += n_year
# title encoding
title_dict = {}
for i in set(df['title']):
    title_dict[i] = start_point + len(title_dict)
n_title = len(title_dict)
start_point += n_title
# author encoding
author_dict = {}
for i in set(df['author']):
    author_dict[i] = start_point + len(author_dict)
n_author = len(author_dict)
start_point += n_author
# publisher encoding
publisher_dict = {}
for i in set(df['publisher']):
    publisher_dict[i] = start_point + len(publisher_dict)
n_pub = len(publisher_dict)
start_point += n_pub
# city encoding
city_dict = {}
for i in set(df['city']):
    city_dict[i] = start_point + len(city_dict)
n_city = len(city_dict)
start_point += n_city
# state encoding
state_dict = {}
for i in set(df['state']):
    state_dict[i] = start_point + len(state_dict)
n_state = len(state_dict)
start_point += n_state
# region_usa_state_europe_combine encoding
region_usa_state_europe_combine_dict = {}
for i in set(df['region_usa_state_europe_combine']):
    region_usa_state_europe_combine_dict[i] = start_point + len(region_usa_state_europe_combine_dict)
n_state = len(region_usa_state_europe_combine_dict)
start_point += n_state

# region_usa_state_combine_europe encoding
region_usa_state_combine_europe_dict = {}
for i in set(df['region_usa_state_combine_europe']):
    region_usa_state_combine_europe_dict[i] = start_point + len(region_usa_state_combine_europe_dict)
n_state = len(region_usa_state_combine_europe_dict)
start_point += n_state

# region(usa_state_EU_both_combine) encoding
region_usa_state_EU_both_combine_dict = {}
for i in set(df['region(usa_state_EU_both_combine)']):
    region_usa_state_EU_both_combine_dict[i] = start_point + len(region_usa_state_EU_both_combine_dict)
n_state = len(region_usa_state_EU_both_combine_dict)
start_point += n_state

# country encoding
country_dict = {}
for i in set(df['country']):
    country_dict[i] = start_point + len(country_dict)
n_count = len(country_dict)
start_point += n_count

# country_usa_state encoding
country_usa_state_dict = {}
for i in set(df['country_usa_state']):
    country_usa_state_dict[i] = start_point + len(country_usa_state_dict)
n_count = len(country_usa_state_dict)
start_point += n_count

# country_small_10 encoding
country_small_10_dict = {}
for i in set(df['country_small_10']):
    country_small_10_dict[i] = start_point + len(country_small_10_dict)
n_count = len(country_small_10_dict)
start_point += n_count

# country_small_10_usa_combine encoding
country_small_10_usa_combine_dict = {}
for i in set(df['country_small_10_usa_combine']):
    country_small_10_usa_combine_dict[i] = start_point + len(country_small_10_usa_combine_dict)
n_count = len(country_small_10_usa_combine_dict)
start_point += n_count

age_index = start_point
start_point += 1
num_x = start_point

num_of_ratings_by_user_index = start_point
start_point += 1
num_x = start_point

mean_of_ratings_by_user_index = start_point
start_point += 1
num_x = start_point

mean_of_ratings_by_book_index = start_point
start_point += 1
num_x = start_point



# 실험 대상 경우의 수
feature_cases = [
#    ['userID', 'ISBN2', 'title', 'author', 'publisher', "city", "state", "country"],
#    ['userID', 'ISBN2', 'title', 'author', 'publisher', "city", "state", "country_usa_state"],
#    ['userID', 'ISBN2', 'title', 'author', 'publisher', "city", "state", 'region_usa_state_europe_combine'],
#    ['userID', 'ISBN2', 'title', 'author', 'publisher', "city", "state", 'region_usa_state_combine_europe'],
    ['userID', 'ISBN2', 'title', 'author', 'publisher', "city", "state", 'region(usa_state_EU_both_combine)'],
#    ['userID', 'ISBN2', 'title', 'author', 'publisher', "city", "state", 'country_small_10'],
#    ['userID', 'ISBN2', 'title', 'author', 'publisher', "city", "state", 'country_small_10_usa_combine']
]


# 각 feature에 대응하는 딕셔너리 정의
dict_mapping = {
    "userID": userID_dict,
    "ISBN2": ISBN2_dict,
    "title": title_dict,
    "author": author_dict,
    "publisher": publisher_dict,
    "city": city_dict,
    "state": state_dict,
    "country": country_dict,
    "country_usa_state": country_usa_state_dict,
    "region_usa_state_europe_combine": region_usa_state_europe_combine_dict,
    "region_usa_state_combine_europe": region_usa_state_combine_europe_dict,
    "region(usa_state_EU_both_combine)": region_usa_state_EU_both_combine_dict,
    "country_small_10": country_small_10_dict,
    "country_small_10_usa_combine": country_small_10_usa_combine_dict
}



def RMSE(gt, pred):
    return round(np.sqrt(np.mean((np.array(gt) - np.array(pred))**2)), 5)

class FM():
    def __init__(self, N, K, data, y, alpha, beta, train_ratio=0.7, iterations=100, tolerance=0.00001, l2_reg=True, verbose=True):
        self.K = K          # Number of latent factors
        self.N = N          # Number of x (variables)
        self.n_cases = len(data)            # N of observations
        self.alpha = alpha
        self.beta = beta
        self.iterations = iterations
        self.l2_reg = l2_reg
        self.tolerance = tolerance
        self.verbose = verbose
        # w 초기화
        self.w = np.random.normal(scale=0.01/self.N, size=(self.N))
        # v 초기화
        self.v = np.random.normal(scale=0.01/self.K, size=(self.N, self.K))
        
        # Train/Test 분리
        cutoff = int(train_ratio * len(data))
        self.train_x = data[:cutoff]
        self.test_x = data[cutoff:]
        self.train_y = y[:cutoff]
        self.test_y = y[cutoff:]
    
    def test(self, w0):  # 평균값을 인자로 추가
        best_RMSE = 10000
        best_iteration = 0
        training_process = []
        for i in range(self.iterations):
            rmse1 = self.sgd(self.train_x, self.train_y)  # SGD & Train RMSE 계산
            rmse2 = self.test_rmse(self.test_x, self.test_y, w0)  # Test RMSE 계산
            training_process.append((i, rmse1, rmse2))
            if self.verbose:
                if (i + 1) % 10 == 0:
                    print("Iteration: %d ; Train RMSE = %.6f ; Test RMSE = %.6f" % (i + 1, rmse1, rmse2))
            if best_RMSE > rmse2:
                best_RMSE = rmse2
                best_iteration = i
            elif (rmse2 - best_RMSE) > self.tolerance:
                break
        print(best_iteration, best_RMSE)
        return training_process


    # w, v 업데이트를 위한 Stochastic gradient descent
    def sgd(self, x_data, y_data):
        y_pred = []
        for data, y in zip(x_data, y_data):
            x_idx = data[0]
            x_0 = np.array(data[1])     # xi axis=0 [1, 2, 3]
            x_1 = x_0.reshape(-1, 1)    # xi axis=1 [[1], [2], [3]]

            # biases
            bias_score = np.sum(self.w[x_idx] * x_0)

            # score 계산
            vx = self.v[x_idx] * (x_1)          # v matrix * x
            sum_vx = np.sum(vx, axis=0)         # sigma(vx)
            sum_vx_2 = np.sum(vx * vx, axis=0)  # sigma(v^2 * x^2 )
            latent_score = 0.5 * np.sum(np.square(sum_vx) - sum_vx_2)

            # 예측값 계산
            y_hat = bias_score + latent_score
            y_pred.append(y_hat)
            error = y - y_hat
            # w, v 업데이트
            if self.l2_reg:     # regularization이 있는 경우
                self.w[x_idx] += error * self.alpha * (x_0 - self.beta * self.w[x_idx])
                self.v[x_idx] += error * self.alpha * ((x_1) * sum(vx) - (vx * x_1) - self.beta * self.v[x_idx])
            else:               # regularization이 없는 경우
                self.w[x_idx] += error * self.alpha * x_0
                self.v[x_idx] += error * self.alpha * ((x_1) * sum(vx) - (vx * x_1))
        return RMSE(y_data, y_pred)

    def test_rmse(self, x_data, y_data, w0):
        y_pred = []
        for data, y in zip(x_data, y_data):
            y_hat = self.predict(data[0], data[1], w0)  # 평균 복원된 y_hat
            y_pred.append(y_hat)
        return RMSE(y_data + w0, y_pred)  # 실제값도 평균 복원


    def predict(self, idx, x, w0):
        x_0 = np.array(x)
        x_1 = x_0.reshape(-1, 1)

        # biases
        bias_score = np.sum(self.w[idx] * x_0)

        # score 계산
        vx = self.v[idx] * (x_1)
        sum_vx = np.sum(vx, axis=0)
        sum_vx_2 = np.sum(vx * vx, axis=0)
        latent_score = 0.5 * np.sum(np.square(sum_vx) - sum_vx_2)

        # 예측값 계산
        y_hat = bias_score + latent_score + w0
        return y_hat


results_df = pd.DataFrame(columns=["Features","Iteration", "Train RMSE", "Test RMSE"])

for features in feature_cases:
    # 데이터 생성
    data = []
    y = []
    w0 = np.mean(train_df['rating'])
    for i in range(len(df)):
        case = df.iloc[i]
        x_index = []
        x_value = []
        for feature in features:
            feature_dict = dict_mapping[feature]
            x_index.append(feature_dict[case[feature]])
            x_value.append(1)
        x_index.append(age_index)
        x_value.append(case['age'])
        data.append([x_index, x_value])
        y.append(case['rating'] - w0)
        if (i % 10000) == 0:
            print('Encoding ', i, ' cases...')
    K = 140
    fm1 = FM(
        num_x, K, data, y, alpha=0.0001, beta=0.005, train_ratio=0.7, 
        iterations=500, tolerance=0.00001, l2_reg=True, verbose=True)
    result = fm1.test(w0=w0)
    best_result = min(result, key=lambda x: x[2])  # x[2]는 Test RMSE를 나타냄
    best_result
    best_result_df = pd.DataFrame([{
        "Features" : features,
        "Iteration": best_result[0],
        "Train RMSE": best_result[1],
        "Test RMSE": best_result[2]
    }])
    # 기존 results_df에 추가
    results_df = pd.concat([results_df, best_result_df], ignore_index=True)

results_df.to_csv("results_A_mode.csv", encoding='utf-8-sig')
