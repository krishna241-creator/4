import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

HouseDf = pd.read_csv('USA_Housing.csv')

print(HouseDf.head())
print(HouseDf.info())
print(list(HouseDf.columns))

Numericdf = HouseDf.select_dtypes(include=[np.number])
sns.pairplot(Numericdf)
plt.show()

sns.heatmap(Numericdf.corr(), annot=True)
plt.show()
