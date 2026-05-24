import pandas as pd
import numpy as np
import re


f = pd.read_csv('Fake.csv')
t = pd.read_csv('True.csv')
f = f[:1000]
t = t[:1000]

f = f.drop(['title', 'subject', 'date'], axis=1)
t = t.drop(['title', 'subject', 'date'], axis=1)

f['label'] = 'fake'
t['label'] = 'true'

df = pd.concat([f, t], ignore_index=True)
df.to_csv('news.csv', index=False)

print(df.head())
