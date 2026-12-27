"""Additional CC0 clips set aside before training the PWSN model."""
from fetch_real import fetch
from v2.data import BASE, prepare

FRESH = BASE/"runs/pwsn/sources"
CLIPS = {
    "platform": ("川越站列车", "franck injapan", "4/47/Tokyo_-_Kawagoe_train_passing_by_platform.webm"),
    "turbine": ("西班牙风机", "MdeVicente", "f/f1/Escullar_aerogen.webm"),
    "rocks": ("河岸近景", "Chazzie1769", "7/7a/River_Bank-Closeup.webm"),
    "swim": ("游泳比赛", "Samson Ssemakadde", "9/9c/Swimming_competitions.webm"),
}

if __name__=="__main__":
    fetch(FRESH,CLIPS)
    prepare(FRESH)
