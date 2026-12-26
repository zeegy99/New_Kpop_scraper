import os 
from pathlib import Path 
import csv 
import json
PROJECT_ROOT = Path(__file__).resolve().parents[2]

print(PROJECT_ROOT)
def get_group_members(group_name):
    directory = PROJECT_ROOT/"kpop_info"/"kpop_groups.json"
    with open(directory, mode='r', encoding="utf-8") as file:
        data = json.load(file)
        return data[group_name]
def create_directories(group_name, root_dir):
    members = get_group_members(group_name)
    Path(f"{root_dir}/{group_name}").mkdir(exist_ok=True)
    for member in members:
        Path(f"{root_dir}/{group_name}/{member}").mkdir(exist_ok=True)
    return -1

def create_in_reference_sorted(group_name):
    create_directories(group_name, "sorted_by_algorithm")
    create_directories(group_name, "reference_photos")

if __name__ == "__main__":
    create_in_reference_sorted("meovv")

