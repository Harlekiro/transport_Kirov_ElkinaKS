"""После run.py фиксирует только пространственные входы для quick.py."""
import csv
import gzip
import shutil
from pathlib import Path

root = Path(__file__).resolve().parents[1]
src = root / "results/base"
out = root / "data/prepared"
out.mkdir(exist_ok=True)
for name in ("home.csv", "work.csv"):
    shutil.copyfile(src / name, out / name)
with (src / "pairs.csv").open(encoding="utf-8-sig") as file, \
        gzip.GzipFile(str(out/"paths.csv.gz"), mode="wb", mtime=0) as target:
    target.write(b"home,work,km,via_18715\n")
    for row in csv.DictReader(file):
        # Не сохраняем потоки и матрицы из полного запуска.
        line = f"{row['home']},{row['work']},{row['km']},{int(row['via_18715']=='True')}\n"
        target.write(line.encode("ascii"))
