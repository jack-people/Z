"""Public CC0 videos reserved for final evaluation of the frozen V2 checkpoint."""
from fetch_real import fetch
from .data import TEST

HELD_OUT = {
    "stream": ("溪流", "BhotaRohit", "c/c9/Water_flowing_strem.webm"),
    "falls": ("圣安东尼瀑布", "Runner1928", "0/0b/Saint_Anthony_Falls_video.webm"),
    "flirt": ("渥太华轻轨", "Ahunt", "5/50/Stadler_FLIRT_train_C13_on_the_Trillium_Line.webm"),
    "wind": ("风电场", "Wikideas1", "c/cb/Wind_farm_video.webm"),
    "trimmer": ("修剪树木", "Wikideas1", "6/69/Tree_trimmer.webm"),
    "parrot": ("鹦鹉", "Nolanus", "e/e4/Video_2025-11-24_at_4.45.06_AM.webm"),
}

if __name__ == "__main__":
    fetch(TEST, HELD_OUT)
