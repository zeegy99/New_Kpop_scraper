import json
from utils.scraping_youtube_links import find_m2_fancams 
import csv 

with open("kpop_info/kpop_groups.json", "r", encoding="utf-8") as file:
    data = json.load(file)

for group in data['kpop_groups']:
    for member in data[group]:
        fancams = []
        for title, url in find_m2_fancams(member, group, 10):
            fancams.append(url)

        print(fancams)
        
        with open("kpop_info/kpop_fancam.json", 'r', encoding="utf-8") as file:
            box = json.load(file)

        box[member + "_" + group] = fancams
        
        with open("kpop_info/kpop_fancam.json", 'w', newline="", encoding="utf-8") as file:
            json.dump(box, file, ensure_ascii=False, indent=2)
            
    
        

        

