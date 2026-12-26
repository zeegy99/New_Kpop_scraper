#Probably have to manual review these photos but its good to get a reference

import os
import requests

def get_group_photos(group):
    API_URL = "https://kpop.fandom.com/api.php"
    TARGET_PAGE = f"{group}/Gallery"  # Replace with any artist or gallery page
    OUTPUT_DIR = "kpop_wiki_photos"

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    headers = {"User-Agent": "KpopPhotoDownloader/1.0 (Personal Use)"}

    # 1. Fetch all file names embedded on the target page
    params = {
        "action": "query",
        "titles": TARGET_PAGE,
        "generator": "images",
        "gimlimit": "max",
        "prop": "imageinfo",
        "iiprop": "url",
        "format": "json"
    }

    response = requests.get(API_URL, params=params, headers=headers)
    response = response.json()


    pages = response.get("query", {}).get("pages", {})

    # 2. Download each full-resolution image
    for page_id, page_data in pages.items():
        title = page_data.get("title", "")
        # Skip site icons or non-photo assets if needed
        if not title.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            continue
            
        image_info = page_data.get("imageinfo", [])
        if image_info:
            img_url = image_info[0]["url"]
            # Strip Fandom's revision/scale parameters to ensure full quality
            clean_url = img_url.split("/revision/")[0]
            
            filename = title.replace("File:", "").replace("/", "_")
            filepath = os.path.join(OUTPUT_DIR, filename)
            
            print(f"Downloading {filename}...")
            img_data = requests.get(clean_url, headers=headers).content
            with open(filepath, "wb") as f:
                f.write(img_data)

    print("Done!")


