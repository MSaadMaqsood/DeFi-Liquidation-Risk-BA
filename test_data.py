import pandas as pd
p = pd.read_csv("clean_ready/archetype_profiles.csv")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
print(p.T)