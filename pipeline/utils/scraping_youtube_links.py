import yt_dlp
import os
'''
Script that finds videos of Kpop idols. This probably was very unnecessary as you can 
manually find these videos but wtv.  
'''
import sys 

sys.stdout.reconfigure(encoding="utf-8")

def find_m2_fancams(idol_name: str, group_name: str, max_videos=50):
    url = f"https://www.youtube.com/@MnetM2/search?query={idol_name}"

    ydl_opts = {
        "quiet": True,
        "extract_flat": True,
        "ignoreerrors": True,
        "playlistend": max_videos,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    urls = []
    for entry in info.get("entries", []):
        if not entry:
            continue
        title = entry.get("title") or ""
        if idol_name.lower() in title.lower() and group_name.lower() in title.lower():
            urls.append((title, f"https://www.youtube.com/watch?v={entry['id']}"))
    return urls


if __name__ == "__main__":
    for title, u in find_m2_fancams("Stella" ,"hearts2hearts"):
        print(u, "|", title)