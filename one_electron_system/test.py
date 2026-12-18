import pandas as pd

# Example data
dict1 = {'a': 1, 'b': 2, 'c': 3}
dict2 = {'a': 4, 'b': 5, 'c': 6}
list1 = [7, 8, 9]

# Combine into DataFrame
df = pd.DataFrame({
    'col1': list(dict1.values()),
    'col2': list(dict2.values()),
    'col3': list1
}, index=dict1.keys())

df.to_csv('output.csv')