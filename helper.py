import pandas as pd, glob
bts = pd.concat(pd.read_parquet(f) for f in glob.glob("data/clean/*.parquet"))
top = bts["Origin"].value_counts().head(30).index
print("N =", len(bts), " M =", bts["Origin"].isin(top).sum())
print(bts[["FlightDate","Reporting_Airline","Tail_Number","Origin","Dest","CRSDepTime",
           "DepDelay","ArrDelay","ArrDel15","WeatherDelay","LateAircraftDelay"]]
      .dropna(subset=["WeatherDelay"]).head(5).to_markdown())
wx = pd.concat(pd.read_parquet(f) for f in glob.glob("data/weather/*.parquet"))
print("K =", len(wx))
print(wx.filter(regex="STATION|DATE|DryBulb|WindSpeed|Visibility|Precip|PresentWeather").head(5).to_markdown())