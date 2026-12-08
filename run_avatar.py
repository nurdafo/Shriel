"""Одна команда: видео + мерки -> OBJ для CLO 3D, GLB, отчёт по меркам и наложения.

    .venv\Scripts\python.exe run_avatar.py --subject subjects/p01/subject.yaml
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", default="subjects/p01/subject.yaml", help="файл с видео и мерками человека")
    ap.add_argument("--config", default="config/default.yaml", help="параметры пайплайна")
    ap.add_argument("--out", default=None, help="папка результата (по умолчанию output/<id>)")
    ap.add_argument("--compare", action="store_true", help="прогнать все варианты подгонки и выбрать лучший")
    ap.add_argument("--method", default=None, help="вариант подгонки из config.variants (по умолчанию fit.method)")
    ap.add_argument("--skip-head", action="store_true", help="без уточнения головы и волос")
    ap.add_argument("--skip-texture", action="store_true", help="без текстур")
    ap.add_argument("--fast", action="store_true", help="быстрая проверка работоспособности (мало итераций)")
    a = ap.parse_args()
    from avatar.pipeline import run
    log_path = ROOT / "work" / "last_run.log"
    log_path.parent.mkdir(exist_ok=True)
    stream = open(log_path, "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        stream.write(msg + "\n")
        stream.flush()

    resolve = lambda p: Path(p) if Path(p).is_absolute() else ROOT / p
    rep = run(resolve(a.subject), resolve(a.config), None if a.out is None else resolve(a.out), a.compare, a.method,
              a.skip_head, a.skip_texture, a.fast, log)
    ok = rep["export"]["checks"]["passed"]
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
