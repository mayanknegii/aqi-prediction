"""Illustrative next-day AQI regression using previous-day observations."""
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FEATURES = ['aqi', 'temperature', 'humidity', 'wind_speed']

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='sample_aqi.csv')
    args = parser.parse_args()
    df = pd.read_csv(args.data, parse_dates=['date']).sort_values('date')
    if df['date'].duplicated().any():
        raise ValueError('Use one observation per date.')
    df['next_day_aqi'] = df['aqi'].shift(-1)
    gap = df['date'].shift(-1) - df['date']
    data = df.loc[gap.eq(pd.Timedelta(days=1))].dropna(subset=FEATURES+['next_day_aqi'])
    split = int(len(data)*0.8)
    if split < 5 or len(data)-split < 2:
        raise ValueError('Provide more consecutive daily observations.')
    train, test = data.iloc[:split], data.iloc[split:]
    model = LinearRegression().fit(train[FEATURES],train['next_day_aqi'])
    prediction = np.clip(model.predict(test[FEATURES]),0,500)
    baseline = np.clip(test['aqi'].to_numpy(),0,500)
    print(f'Test observations: {len(test)}')
    print(f'Mean absolute error: {mean_absolute_error(test.next_day_aqi,prediction):.2f}')
    print(f'Persistence baseline MAE: {mean_absolute_error(test.next_day_aqi,baseline):.2f}')
    print(f'R-squared: {r2_score(test.next_day_aqi,prediction):.3f}')
    plt.figure(figsize=(9,4))
    dates=test['date']+pd.Timedelta(days=1)
    plt.plot(dates,test.next_day_aqi,label='Observed AQI')
    plt.plot(dates,prediction,label='Predicted AQI')
    plt.xlabel('Date'); plt.ylabel('AQI'); plt.title('Next-day AQI: held-out observations')
    plt.legend(); plt.xticks(rotation=30); plt.tight_layout(); plt.savefig('predictions.png'); plt.close()
    print('Saved predictions.png')

if __name__ == '__main__':
    main()
