import sys, numpy as np, pandas as pd
d = sys.argv[1]
fl = pd.read_csv(f"{d}/file_list.csv", dtype={"id": str})
print("participants:", len(fl))
fl["group"] = fl["label"].map({0: "HC", 1: "PD", 2: "DD"})
print(fl["group"].value_counts().to_string())
print("\ncondition breakdown:\n", fl["condition"].value_counts().to_string())
print("\nage by group:\n", fl.groupby("group")["age"].agg(["count", "mean", "std", "min", "max"]).round(1).to_string())
print("\nsex by group:\n", pd.crosstab(fl["group"], fl["gender"]).to_string())
print("\nmissing per column:\n", fl.isna().sum()[fl.isna().sum() > 0].to_string())

tasks = ['Relaxed1','Relaxed2','RelaxedTask1','RelaxedTask2','StretchHold','HoldWeight',
         'DrinkGlas','CrossArms','TouchNose','Entrainment1','Entrainment2']
chan = []
for t in tasks:
    for w in ['LeftWrist','RightWrist']:
        for s in ['Accelerometer','Gyroscope']:
            for a in 'XYZ':
                chan.append(f"{t}_{w}_{s}_{a}")
print("\nexpected channels:", len(chan))
for pid in ["001","060","078","325"]:
    x = np.fromfile(f"{d}/{pid}_ml.bin", dtype=np.float32)
    n = x.size
    print(f"\n{pid}: values={n}, /132={n/132}")
    x = x.reshape(132, -1)
    print("  shape", x.shape, "NaN:", int(np.isnan(x).sum()), "Inf:", int(np.isinf(x).sum()))
    acc = np.array([i for i,c in enumerate(chan) if "Accelerometer" in c])
    gyr = np.array([i for i,c in enumerate(chan) if "Gyroscope" in c])
    print("  accel mean/std/min/max: %.4f %.4f %.3f %.3f" % (x[acc].mean(), x[acc].std(), x[acc].min(), x[acc].max()))
    print("  gyro  mean/std/min/max: %.4f %.4f %.3f %.3f" % (x[gyr].mean(), x[gyr].std(), x[gyr].min(), x[gyr].max()))
    row = fl[fl.id == pid].iloc[0]
    print("  label from file_list:", row["condition"], "| age", row["age"], row["gender"])
