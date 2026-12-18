import json

with open("kpop_info/kpop_groups.json", "r", encoding="utf-8") as file:
    data = json.load(file)

print(data['kpop_groups'])  