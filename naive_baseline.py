"""
나이브 기준 모델 (Persistence: 다음 주 값 = 이번 주 값)
- run_analysis.py의 ARIMA walk-forward 평가와 같은 조건으로 계산
  - 데이터: data/kb_apartment_index.csv, 6개 구
  - 분할: TEST_RATIO = 0.20 → split = int(len(df) * 0.8)
  - 매 스텝 t에서 history = train + test[:t], 다음 3주(H=1~3)를 예측
  - 나이브 예측: 3주 모두 history[-1]
  - RMSE·MAE: 3개 horizon 전체를 펼쳐 계산, H3_*: t+3만 계산
  - DA: last_known 대비 방향 일치율 (ARIMA·NN과 같은 식)
- 결과는 output/naive_baseline.csv에 새로 저장 (기존 결과 파일은 건드리지 않음)
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.stdout.reconfigure(encoding='utf-8')

DISTRICTS = ['노원구', '은평구', '서대문구', '서초구', '강남구', '송파구']
FORECAST_HORIZON = 3
TEST_RATIO = 0.20

df = pd.read_csv('data/kb_apartment_index.csv', encoding='utf-8-sig', parse_dates=['날짜'], index_col='날짜')
split = int(len(df) * (1 - TEST_RATIO))

rows = []
for d in DISTRICTS:
    series = df[d].values
    train, test = series[:split], series[split:]
    preds, actuals, lasts = [], [], []
    for t in range(len(test) - FORECAST_HORIZON + 1):
        history = np.concatenate([train, test[:t]])
        preds.append(np.full(FORECAST_HORIZON, history[-1]))
        actuals.append(test[t:t + FORECAST_HORIZON])
        lasts.append(history[-1])
    preds, actuals, lasts = np.array(preds), np.array(actuals), np.array(lasts)

    da_vals = [np.mean(np.sign(actuals[:, h] - lasts) == np.sign(preds[:, h] - lasts))
               for h in range(FORECAST_HORIZON)]
    rows.append({
        '구': d,
        'H3_RMSE': np.sqrt(mean_squared_error(actuals[:, -1], preds[:, -1])),
        'H3_MAE': mean_absolute_error(actuals[:, -1], preds[:, -1]),
        'H3_DA': np.mean(np.sign(actuals[:, -1] - lasts) == np.sign(preds[:, -1] - lasts)) * 100,
        'RMSE': np.sqrt(mean_squared_error(actuals.flatten(), preds.flatten())),
        'MAE': mean_absolute_error(actuals.flatten(), preds.flatten()),
        'DA(%)': np.mean(da_vals) * 100,
        '평가창_수': len(preds),
    })

per = pd.DataFrame(rows).set_index('구')
avg = per.drop(columns='평가창_수').mean().round(4)
print(f'test 기간: {df.index[split].date()} ~ {df.index[-1].date()} ({len(df) - split}주), 평가창 {int(per["평가창_수"].iloc[0])}개')
print(per.round(4).to_string())
print('\n6개 구 평균 (model_comparison.csv와 같은 방식)')
print(avg.to_string())

out = pd.DataFrame([avg], index=pd.Index(['Naive(Persistence)'], name='모델'))
out.to_csv('output/naive_baseline.csv', encoding='utf-8-sig')
print('\n저장: output/naive_baseline.csv')
