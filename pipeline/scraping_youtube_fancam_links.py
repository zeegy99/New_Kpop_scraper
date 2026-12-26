import json
from utils.scraping_youtube_links import find_m2_fancams 
import csv 

with open("kpop_info/kpop_groups.json", "r", encoding="utf-8") as file:
    data = json.load(file)

def main():
    for group in data['kpop_groups']:
        for member in data[group]:
            fancams = []
            for title, url in find_m2_fancams(member, group, 10):
                fancams.append(url)

            
            with open("kpop_info/kpop_fancam.json", 'r', encoding="utf-8") as file:
                box = json.load(file)

            box[member + "_" + group] = fancams
            
            with open("kpop_info/kpop_fancam.json", 'w', newline="", encoding="utf-8") as file:
                json.dump(box, file, ensure_ascii=False, indent=2)

def new_group(group_name):
    if not data[group_name]:
        return "Spelling error"
    members = data[group_name]

    for member in members:
        fancams = []
        for title, url in find_m2_fancams(member, group_name, 10):
            fancams.append(url)

        
        with open("kpop_info/kpop_fancam.json", 'r', encoding="utf-8") as file:
            box = json.load(file)

        box[member + "_" + group_name] = fancams
        
        with open("kpop_info/kpop_fancam.json", 'w', newline="", encoding="utf-8") as file:
            json.dump(box, file, ensure_ascii=False, indent=2)

    return "finished"

if __name__ == "__main__":
    res = new_group("meovv")
    print(res)

        

