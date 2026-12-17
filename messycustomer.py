import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv('/Users/elizavetakrupina/Downloads/dirty_customers-selected-columns.csv')
df = df.drop(columns = 'unused_flag')

df2 = df.drop_duplicates(keep='first').copy()

df2['full_name'] = df2['full_name'].str.strip()
df2['full_name'] = df2['full_name'].str.replace(r'\s+', ' ', regex = True)
df2['full_name'] = df2['full_name'].str.title()

df2['email'] = df2['email'].str.strip().str.lower()
df2['email'] = df2['email'].replace(['?','-', 'none'], np.nan)
pattern = r'[^\s@]+@[^\s@]+\.[^\s@]+'
valid_email = df2['email'].str.fullmatch(pattern, na = False)
df2.loc[~valid_email, 'email'] = np.nan

df2['age'] = pd.to_numeric(df2['age'], errors = 'coerce')
invalid_age = (df2['age'] > 150) | (df2['age'] < 0)
df2.loc[invalid_age, 'age'] = np.nan
df2['age'] = df2['age'].astype('Int64')

df2['order_amount'] = df2['order_amount'].str.replace(',', '.', regex=False)
df2['order_amount'] = pd.to_numeric(df2['order_amount'], errors='coerce')
df2['order_amount'] = df2['order_amount'].astype('float64')

df2['account_status'] = df2['account_status'].str.strip()
df2['account_status'] = df2['account_status'].str.title()

df2['country'] = df2['country'].str.strip().str.lower().str.replace(r'\s+', ' ', regex=True)
country_dict = {'uk':'UK', 'usa':'USA', 'united states': 'USA', 'u.s.a.':'USA', 'united kingdom':'UK'}
df2['country'] = df2['country'].replace(country_dict)

df2['signup_date'] = pd.to_datetime(df2['signup_date'], format = 'mixed', errors = 'coerce')

df2['notes'] = df2['notes'].str.replace(r'[\u200b\ufeff]', '', regex=True)
df2['notes'] = (df2['notes'].str.replace(r'\s+', ' ', regex=True).str.strip())
df2['notes'] = df2['notes'].replace(['', '?', '-', 'none', 'unknown', ],np.nan)

print('общая описательная статистика')
print(df2.describe())
print('количество пропусков')
print(df2.isna().sum())

print('статистические характеристики возраста')
print(df2['age'].mean())
print(df2['age'].median())
print(df2['age'].mode())
print(df2['age'].std())
print('статистические характеристики суммы заказа')
print(df2['order_amount'].mean())
print(df2['order_amount'].median())
print(df2['order_amount'].mode())
print(df2['order_amount'].std())

print('считаем выбросы для order_amount')
q1 = df2['order_amount'].quantile(0.25)
q3 = df2['order_amount'].quantile(0.75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr
outliers = (df2['order_amount'] < lower) | (df2['order_amount'] > upper)
print(outliers.sum())
print(df2.loc[outliers, 'order_amount'].value_counts())
df3 = df2.loc[df2['order_amount'].between(lower, upper)].copy()
print(df2['order_amount'].describe())
print(df3['order_amount'].describe())

print('распределение клиентов по странам')
print(df2['country'].value_counts())
print(df2['country'].value_counts(normalize=True) * 100)
print('распределение статусов клиентов')
print(df2['account_status'].value_counts())
print(df2['account_status'].value_counts(normalize=True) * 100)

print('группировка по странам')
print(df2.groupby('country')['order_amount'].agg(['mean', 'median', 'std']))
print('группировка по статусу аккаунта')
print(df2.groupby('account_status')['order_amount'].agg(['mean', 'median', 'std']))

print('корреляция возраста и суммы заказа с выбросами')
print(df2[['age', 'order_amount']].corr())
print('корреляция возраста и суммы заказа без выбросов')
print(df3[['age', 'order_amount']].corr())


plt.figure()
sns.histplot(data=df2, x='age', bins=20)
plt.title('Распределение возраста')

plt.figure()
sns.histplot(data=df3, x='order_amount', bins=30)
plt.title('Распределение суммы заказа')

plt.figure()
sns.boxplot(data=df2, x='order_amount')
plt.title('Выбросы суммы заказа')

plt.figure()
sns.countplot(data=df2, x='country')
plt.title('Количество клиентов по странам')

plt.figure()
sns.countplot(data=df2, x='account_status')
plt.title('Статусы аккаунтов')

plt.figure()
sns.scatterplot(data=df3, x='age', y='order_amount', alpha=0.4)
plt.title('Связь возраста и суммы заказа')
plt.show()
