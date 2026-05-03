import kagglehub
import os

# Download latest version
# This will download to a default cache folder (usually ~/.cache/kagglehub)
path = kagglehub.dataset_download("ammarkhanjadoon/chest-xray-14-dataset")

print("D:\Desktop\Project_1\data", path)

# Pro-Tip: Create a symlink to your project folder 
# so Antigravity and Claude can see the data easily.
local_data_path = "./data/chest_xray"
if not os.path.exists(local_data_path):
    os.makedirs("./data", exist_ok=True)
    os.symlink(path, local_data_path)
    print(f"Dataset linked to {local_data_path}")