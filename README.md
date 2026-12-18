# KB 주간 아파트 매매가격지수 예측

2026-1학기 인공지능 수업 과제입니다. 서울 6개 구의 KB 주간 아파트 매매가격지수로 3주 뒤 지수를 예측하고, ARIMA와 순환 신경망(SimpleRNN·LSTM·GRU)의 예측 성능을 비교했습니다.

## 문제

- 입력: 6개 구의 과거 주간 매매가격지수와 파생 특성
- 출력: 다음 3주(H+1~H+3)의 구별 매매가격지수
- 주 평가 기준: 3주 뒤(H+3) 예측의 RMSE

## 데이터

- 출처: KB부동산 데이터허브 주간 아파트 매매가격지수 (`download_data.py`로 수집)
- 파일: `data/kb_apartment_index.csv`
- 기간: 2021-05-10 ~ 2026-05-04, 251주
- 대상: 노원구, 은평구, 서대문구, 서초구, 강남구, 송파구

## 방법

1. 탐색적 분석: 시계열 시각화, ADF 정상성 검정(원계열·1차·2차 차분), ACF/PACF, FFT 주기성 분석, 52주 주기 가법 계절 분해, 구 간 상관관계
2. 특성 공학: 1~16주 시차, 4·8·12주 이동평균·이동표준편차, 1·2차 차분, 52주 전년 대비 변화율, 주·월 주기 인코딩, 추세, 강남구-노원구 격차, 6개 구 평균
3. 비교 모델
   - ARIMA(p,1,q): 학습 구간에서 AIC로 차수 선택 후, 테스트 구간을 한 주씩 넘기며 실제 이력으로 3주 앞을 예측(walk-forward)
   - SimpleRNN, LSTM, GRU: 16주 입력 창으로 3주 누적 차분을 예측한 뒤 지수로 복원. 은닉 64, 입력 투영 32, 드롭아웃 0.2, 최대 150 에폭, 조기 종료 20
   - 나이브 기준 모델: 다음 주 값 = 이번 주 값 (`naive_baseline.py`)
4. 평가 지표: RMSE, MAE, 방향 정확도(DA, 마지막 관측값 대비 오르내림 방향 일치율). 6개 구 평균
5. 예측 구간(신뢰구간)은 계산하지 않았습니다.

`run_deep_analysis.py`는 KPSS·Zivot-Andrews 검정, Ljung-Box, ARCH 효과, Hurst 지수, Granger 인과 등 데이터 특성을 추가로 분석합니다.

## 결과

`output/model_comparison.csv`(기존 모델)와 `output/naive_baseline.csv`(나이브 기준 모델)의 6개 구 평균입니다.

| 모델 | H3 RMSE | H3 MAE | H3 DA(%) | RMSE | MAE | DA(%) |
|---|---|---|---|---|---|---|
| ARIMA | **0.4092** | **0.2984** | **98.64** | **0.2938** | **0.1975** | **98.53** |
| SimpleRNN | 0.5911 | 0.4664 | 82.50 | 0.4860 | 0.3722 | 76.53 |
| GRU | 0.6190 | 0.4901 | 96.67 | 0.4634 | 0.3434 | 87.08 |
| LSTM | 0.6951 | 0.5581 | 66.25 | 0.5080 | 0.3766 | 67.50 |
| 나이브 (다음 주 = 이번 주) | 0.8756 | 0.7408 | 해당 없음 | 0.6356 | 0.4940 | 해당 없음 |

- 같은 평가 구간(49개 창)에서 ARIMA의 H3 RMSE는 나이브 기준 모델(0.8756)보다 약 53% 낮았습니다.
- 순환 신경망 세 모델은 모두 ARIMA보다 오차가 컸습니다. 최종 예측에는 ARIMA를 채택했습니다.
- 나이브 모델은 오르내림을 예측하지 않으므로 방향 정확도를 표시하지 않았습니다.
- 평가 구간 차이: ARIMA와 나이브 모델은 2025-05-05 ~ 2026-05-04 테스트 구간의 49개 예측 창으로 평가했습니다. 순환 신경망은 특성 생성(52주 변화율)으로 앞부분이 빠진 데이터의 마지막 20%로 평가해, 예측 대상 주가 2025-07-07 ~ 2026-05-04인 40개 창입니다. 두 그룹의 수치는 같은 창에서 잰 값이 아닙니다.

## 실행 방법

```bash
pip install numpy pandas matplotlib seaborn scipy statsmodels scikit-learn torch python-docx nbformat requests
python download_data.py      # 데이터 수집 (data/kb_apartment_index.csv가 이미 있으면 생략 가능)
python run_analysis.py       # EDA, ARIMA·RNN 학습과 평가 → output/model_comparison.csv, output/results.json, 그림
python naive_baseline.py     # 나이브 기준 모델 → output/naive_baseline.csv
python run_deep_analysis.py  # 데이터 특성 심화 분석 (선택)
python make_visuals.py       # 요약 시각화 (선택, output/results.json 필요)
python make_report.py        # 보고서 docx 생성 (선택, output/results.json 필요)
```

`create_notebook.py`는 같은 분석을 `apartment_price_prediction.ipynb` 노트북으로 만듭니다.

## 파일 구조

```
data/kb_apartment_index.csv   주간 매매가격지수 (6개 구)
run_analysis.py               메인 분석과 모델 비교
naive_baseline.py             나이브 기준 모델 평가
run_deep_analysis.py          데이터 특성 심화 분석
make_visuals.py, make_report.py
output/                       결과 표, 그림, 보고서
output/archive_old_outputs/   이전 실행 결과
```
