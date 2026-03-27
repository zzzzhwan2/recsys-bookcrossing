# 📚 개인화추천시스템: 지리적·문화적 특성을 반영한 도서 추천 시스템

**연세대학교 디지털애널리틱스융합협동과정 2024년 2학기 개인화추천시스템 프로젝트**

## 🎯 프로젝트 개요
다국적 사용자 및 다양한 도서 정보를 포함하는 Kaggle의 **Book-Crossing 데이터셋**을 활용하여, **지리적·문화적 차이에 따른 도서 선호도 차이를 효과적으로 반영하는 추천 알고리즘**을 개발하는 것을 목표로 합니다.

## 📊 데이터 전처리 (EDA & Preprocessing)
EDA 결과 사용자 지역 분포가 특정 국가(미국, 유럽 일부)에 편중되어 모델의 편향이 발생할 수 있음을 확인하고, 이를 완화하기 위해 맞춤형 전처리를 진행했습니다.

1. **지리적/문화적 파생 변수 생성**
   * **미국**: 주 단위 데이터를 기반으로 동부/서부/중서부/북서부 4개 권역으로 세분화했습니다.
   * **유럽**: 국가를 기준으로 동/서/중앙/남/북/영어권 등 5~6개 권역으로 군집화했습니다.
   * 이를 조합한 `region(usa_state_EU_both_combine)` 등의 파생 변수를 생성하여 데이터 불균형을 완화했습니다.
2. **나이(Age) 데이터 처리**
   * 10세 미만 및 80세 이상을 이상치로 간주하고, 해당 유저가 속한 세부 지역의 평균값 또는 중앙값으로 대체했습니다.
   * 모델 학습 시 최빈값을 기준으로 정규화(Standardization)를 적용했습니다.
3. **도서(Book) 데이터 처리**
   * 동일한 책에 여러 ISBN이 부여된 중복 데이터를 제거하고 출판 연도 이상치를 보정했습니다.

## 🧪 모델링 및 실험 (Modeling & Experiments)
사용자와 도서 간의 상호작용뿐만 아니라 지역별 특징을 효과적으로 포착하기 위해 5가지의 모델 후보군을 선정하여 성능을 비교했습니다.

* **실험 모델**: LightGBM, Factorization Machine(FM), DeepFM, Wide & Deep, Transformer Encoder.
* **평점 보정 기법**: 
   * 콜드 스타트(Cold Start) 문제 및 신규 사용자 대응을 위해 '예측 잔차 + 사용자/도서 평균 평점' 방식을 도입하여 평점을 산출했습니다.

### 🏆 최종 선정 모델: Factorization Machine (FM)
지속적인 피처 엔지니어링과 튜닝 결과, 다차원 희소 데이터에서 요인 간의 상호작용(Interaction)을 가장 잘 포착하는 **FM 모델**이 최고 성능을 기록했습니다.

* **사용 특성(Features)**: `userID`, `ISBN2`, `title`, `author`, `publisher`, `city`, `state`, `region(usa_state_EU_both_combine)`, 최빈값 정규화 `Age`.
* **최종 하이퍼파라미터**: `K(잠재요인)=140`, `alpha=0.0001`, `beta=0.005`, `iterations=500`.
* **최종 성능**: **Test RMSE 1.68943**.

## 📂 디렉토리 구조 및 파일 설명

```text
recsys-bookcrossing/
├── Codes/
│   ├── preprocess/
│   │   └── 0_preprocessing.ipynb           # 사용자(나이, 지역 군집화) 및 도서 데이터 전처리 코드
│   └── recsys_models/
│       ├── 1_LightGBM.ipynb                # LightGBM 기반 추천 모델 실험 코드
│       ├── 2_Factorization_Machine_(best_performance).py # [최종 모델] Custom SGD로 구현한 FM 모델
│       ├── 3_project_DeepFM.py             # TensorFlow 기반 DeepFM 모델 실험 코드
│       └── 4_wide_and_deep.py              # Wide & Deep 모델 실험 코드
├── Data/
│   ├── Preprocessed-Bookcrossing/          # 전처리가 완료된 학습용 csv 데이터셋
│   │   ├── book(preprocessed).csv
│   │   └── user(preprocessed).csv
├── Presentation-Materials/
│   └── Project-Reports.docx                # 최종 프로젝트 결과 보고서
└── README.md
```

## 🚀 실행 방법 (How to Run)
1. `Codes/preprocess/0_preprocessing.ipynb`를 실행하여 원본 Book-Crossing 데이터셋에서 전처리된 `user`, `book` CSV 파일을 생성합니다.
2. 최고 성능을 재현하려면 `Codes/recsys_models/2_Factorization_Machine_(best_performance).py`를 실행합니다. 
   * 스크립트 실행 시 사용자/도서/지역 정보에 대한 Label Encoding이 수행되며, SGD 기반의 FM 가중치 학습 과정 및 Iteration 별 RMSE가 출력됩니다.
3. 딥러닝 기반의 추가 모델 구조를 확인하고 싶다면 `3_project_DeepFM.py` 등의 파이썬 스크립트를 실행합니다.
