"""Create reproducible synthetic data for learning; not measured air quality."""
import numpy as np
import pandas as pd
rng=np.random.default_rng(42)
n=180
wind=rng.uniform(1,7,n)
humidity=rng.uniform(30,80,n)
temperature=25+5*np.sin(np.arange(n)/30)+rng.normal(0,2,n)
aqi=np.zeros(n); aqi[0]=120
for i in range(1,n):
    aqi[i]=np.clip(0.7*aqi[i-1]+45-4*wind[i-1]+0.2*humidity[i-1]+rng.normal(0,12),0,500)
pd.DataFrame({'date':pd.date_range('2025-01-01',periods=n),'aqi':aqi.round(2),'temperature':temperature.round(2),'humidity':humidity.round(2),'wind_speed':wind.round(2)}).to_csv('sample_aqi.csv',index=False)
