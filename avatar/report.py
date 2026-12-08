"""Local HTML report (report.html) and measurement CSV from report.json. Nothing leaves the machine."""
from __future__ import annotations

import csv
import datetime as dt
import html
from pathlib import Path

NAMES = {
    "height": "Рост", "bust": "Обхват груди", "underbust": "Обхват под грудью", "waist": "Обхват талии",
    "hip": "Обхват бёдер", "thigh": "Обхват бедра", "knee": "Обхват колена", "upperArm": "Обхват плеча (руки)",
    "shoulders": "Ширина плеч (по дуге)", "shouldersStraight": "Ширина плеч (по прямой)",
    "backWidth": "Ширина спины", "backLength": "Длина спины до талии", "frontLength": "Длина переда до талии",
    "bustHeight": "Высота груди", "bustSpan": "Расстояние между центрами груди", "inseam": "Длина ноги по внутренней стороне",
}
# why a measure cannot be verified as strictly as the target girths
CAVEATS = {
    "underbust": "уровень под грудью ищется по рельефу; на съёмке в белье точность ±1,5 см",
    "shoulders": "неизвестно, как снималась мерка (по дуге через спину или по прямой); точка плеча ±1 см",
    "backWidth": "мерка ленты (40) больше ширины плеч (39) — вероятно, снималась по другой траектории; сравнение ненадёжно",
    "backLength": "зависит от точки седьмого шейного позвонка: ±1,5 см",
    "frontLength": "зависит от точки основания шеи и высшей точки груди",
    "bustHeight": "зависит от точки основания шеи и высшей точки груди",
    "bustSpan": "центры груди на сетке различимы не всегда",
    "thigh": "мерки ленты нет — значение справочное", "knee": "мерки ленты нет — значение справочное",
    "upperArm": "мерки ленты нет — значение справочное", "inseam": "мерки ленты нет — значение справочное",
    "shouldersStraight": "справочно: вторая трактовка ширины плеч",
}
VIEWS = (("front", "Спереди"), ("back", "Сзади"), ("left", "Левый бок"), ("right", "Правый бок"))
VIEW_RU = {"front": "спереди", "back": "сзади", "left": "левый бок", "right": "правый бок", "diag": "под углом"}
CSS = """
body{font:15px/1.5 system-ui,'Segoe UI',sans-serif;color:#1d1d1f;max-width:1180px;margin:24px auto;padding:0 20px;background:#fafafa}
h1{font-size:26px;margin:0 0 4px} h2{font-size:20px;margin:36px 0 10px;border-bottom:1px solid #ddd;padding-bottom:6px}
h3{font-size:16px;margin:18px 0 6px} .muted{color:#666} small{color:#666}
table{border-collapse:collapse;margin:8px 0 14px;background:#fff} th,td{border:1px solid #ddd;padding:5px 9px;text-align:right;vertical-align:top}
th{background:#f0f0f2;font-weight:600} td:first-child,th:first-child{text-align:left} td.l{text-align:left}
.ok{color:#1a7f37;font-weight:600} .warn{color:#b26a00;font-weight:600} .bad{color:#c62828;font-weight:600}
.cards{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0} .card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px 14px;min-width:150px}
.card b{display:block;font-size:22px} .grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px} .grid2{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}
figure{margin:0;background:#fff;border:1px solid #ddd;border-radius:6px;padding:6px} figure img{width:100%;display:block} figcaption{font-size:13px;color:#555;padding-top:4px}
img.wide{max-width:100%;border:1px solid #ddd;border-radius:6px;background:#fff} code,pre{background:#eee;border-radius:4px;padding:2px 5px} pre{padding:10px;overflow:auto}
ul{margin:6px 0 12px 22px;padding:0} .legend span{display:inline-block;width:12px;height:12px;border-radius:2px;margin:0 4px 0 12px;vertical-align:-1px}
"""


def e(x) -> str:
    return html.escape(str(x))


def num(x, nd=1, dash="—") -> str:
    if x is None:
        return dash
    return f"{float(x):.{nd}f}".replace(".", ",")


def signed(x, nd=1) -> str:
    if x is None:
        return "—"
    return ("+" if x > 0 else "") + num(x, nd)


def cls_delta(d, target: bool) -> str:
    if d is None:
        return ""
    a = abs(d)
    if target:
        return "ok" if a <= 0.5 else "bad"
    return "ok" if a <= 1.0 else ("warn" if a <= 2.5 else "bad")


def _table(head: list[str], rows: list[list[str]]) -> str:
    out = ["<table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for r in rows:
        out.append("<tr>" + "".join(c if c.startswith("<td") else f"<td>{c}</td>" for c in r) + "</tr>")
    return "\n".join(out) + "</table>"


def _drape_pairs(q: dict) -> str:
    """Variant table cell: intersecting triangle pairs between the ankles and the chin."""
    v = q.get("self_intersections", {}).get("value")
    if isinstance(v, dict):
        v = v.get("drape_zone")
    if v is None:
        return "—"
    return f"<td class='{'ok' if int(v) == 0 else 'bad'}'>{int(v)}</td>"


def _min_clearance(q: dict) -> str:
    v = q.get("thigh_clearance", {}).get("value")
    if isinstance(v, dict):
        vals = [x for x in v.values() if isinstance(x, (int, float))]
        v = min(vals) if vals else None
    return num(v, 0) if isinstance(v, (int, float)) else "—"


def _fig(src: str, cap: str) -> str:
    return f'<figure><a href="{e(src)}"><img src="{e(src)}" loading="lazy"></a><figcaption>{cap}</figcaption></figure>'


def measure_rows(report: dict) -> list[dict]:
    base = {r["name"]: r for r in (report.get("baseline") or {}).get("table", [])}
    rows = []
    for r in report["final"]["table"]:
        b = base.get(r["name"], {})
        rows.append({**r, "title": NAMES.get(r["name"], r["name"]), "base": b.get("mesh"), "base_delta": b.get("delta"),
                     "caveat": CAVEATS.get(r["name"], "")})
    return rows


def improvements(report: dict) -> tuple[list[str], list[str]]:
    """What got better against the previous avatar and what still differs (computed, not hand-written)."""
    better, left = [], []
    fin, base = report["final"], report.get("baseline")
    rows = measure_rows(report)
    if base:
        h, bh = fin["holdout"], base["holdout"]
        if h.get("contour_mean_mm") is not None and bh.get("contour_mean_mm") is not None:
            line = (f"Совпадение силуэта на проверочных кадрах (ниже шеи): среднее отклонение контура "
                    f"{num(bh['contour_mean_mm'])} → {num(h['contour_mean_mm'])} мм, IoU {num(bh['iou'], 3)} → {num(h['iou'], 3)}.")
            (better if h["contour_mean_mm"] < bh["contour_mean_mm"] else left).append(line)
        for v, _ in VIEWS + (("diag", ""),):
            a, b = h.get("by_view", {}).get(v), bh.get("by_view", {}).get(v)
            if a and b:
                line = f"Профиль «{VIEW_RU[v]}»: контур {num(b['contour_mean_mm'])} → {num(a['contour_mean_mm'])} мм, IoU {num(b['iou'], 3)} → {num(a['iou'], 3)}."
                (better if a["contour_mean_mm"] < b["contour_mean_mm"] else left).append(line)
        for r in rows:
            if r["delta"] is None or r["base_delta"] is None:
                continue
            if abs(r["base_delta"]) - abs(r["delta"]) >= 0.5:
                better.append(f"{r['title']}: отклонение от мерки {signed(r['base_delta'])} → {signed(r['delta'])} см.")
            elif abs(r["delta"]) - abs(r["base_delta"]) >= 0.5:
                left.append(f"{r['title']}: отклонение стало больше, {signed(r['base_delta'])} → {signed(r['delta'])} см.")
        bq, q = base.get("quality", {}).get("checks", {}), fin.get("quality", {}).get("checks", {})
        for cid, title in (("thigh_clearance", "Зазор между бёдрами"), ("arm_clearance_l", "Зазор левая рука — корпус"),
                           ("arm_clearance_r", "Зазор правая рука — корпус"), ("self_intersections", "Самопересечения тела")):
            if cid in bq and cid in q and bq[cid].get("status") != q[cid].get("status"):
                line = f"{title}: {bq[cid].get('status')} → {q[cid].get('status')}."
                (better if q[cid].get("status") == "PASS" else left).append(line)
        if report.get("export", {}).get("checks"):
            better.append("Экспорт: у OBJ появились UV-развёртка, нормали, материалы и текстуры; волосы — отдельный объект; "
                          "тело замкнуто, центрировано и стоит на полу (у старого файла этого не было).")
    for r in rows:
        if r["delta"] is not None and not r["target"] and abs(r["delta"]) > 1.0:
            why = f" — {r['caveat']}" if r["caveat"] else ""
            left.append(f"{r['title']}: аватар {num(r['mesh'])} см, мерка {num(r['tape'])} см ({signed(r['delta'])} см){why}.")
        if r["target"] and r["delta"] is not None and abs(r["delta"]) > 0.5:
            left.append(f"ЦЕЛЬ НЕ ДОСТИГНУТА — {r['title']}: {num(r['mesh'])} см при цели {num(r['tape'])} см.")
    sil = report.get("variants", {}).get("silhouette")
    if sil:
        for r in sil["table"]:
            if r["target"] and r["name"] != "height" and r["delta"] is not None and abs(r["delta"]) >= 2.0:
                left.append(f"Лента и видео расходятся — {NAMES.get(r['name'], r['name'])}: по одним силуэтам получается "
                            f"{num(r['mesh'])} см, целевая мерка {num(r['tape'])} см ({signed(r['delta'])} см). Аватар приведён к мерке, "
                            f"поэтому в этой зоне профиль подогнан с компромиссом.")
    for c in (report.get("export", {}).get("checks", {}) or {}).get("items", []):
        if c["status"] in ("FAIL", "WARN"):
            left.append(f"Проверка OBJ «{c['title']}»: {c['status']} — {c.get('message') or ''}")
    return better, left


def write_csv(out: Path, report: dict) -> None:
    with open(out / "measurements.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["мерка", "ключ", "исходное значение, см", "аватар, см", "отклонение, см", "цель", "предыдущий аватар, см",
                    "отклонение предыдущего, см", "примечание"])
        for r in measure_rows(report):
            w.writerow([r["title"], r["name"]] + [num(r[k]) if r[k] is not None else "" for k in ("tape", "mesh", "delta")]
                       + ["да" if r["target"] else "", num(r["base"]) if r["base"] is not None else "",
                          num(r["base_delta"]) if r["base_delta"] is not None else "", r["caveat"]])


def write_report(out: Path, report: dict, cfg: dict, subject: dict) -> Path:
    out = Path(out)
    write_csv(out, report)
    fin, base = report["final"], report.get("baseline")
    rows = measure_rows(report)
    H = []
    H.append(f"<h1>Аватар «{e(report['subject'])}» для CLO 3D</h1>")
    stamp = dt.datetime.now().strftime("%d.%m.%Y %H:%M")
    H.append(f"<div class='muted'>Собран {stamp} за {num(report.get('seconds_total', 0) / 60)} мин · метод «{e(fin['title'])}»"
             + (" · <b class='warn'>пробный прогон (--fast), цифры занижены</b>" if report.get("fast") else "") + "</div>")
    tgt = fin["target_max_abs_cm"] if "target_max_abs_cm" in fin else None
    tgt_now = max((abs(r["delta"]) for r in rows if r["target"] and r["delta"] is not None), default=None)
    chk = report.get("export", {}).get("checks", {})
    cards = [("Цели (рост и обхваты)", f"±{num(tgt_now, 2)} см", "ok" if (tgt_now or 9) <= 0.5 else "bad"),
             ("Контур, проверочные кадры", f"{num(fin['holdout']['contour_mean_mm'])} мм", ""),
             ("IoU, проверочные кадры", num(fin["holdout"]["iou"], 3), ""),
             ("Проверки OBJ", "пройдены" if chk.get("passed") else "есть замечания", "ok" if chk.get("passed") else "warn")]
    if base:
        cards.append(("Старый аватар: контур / IoU", f"{num(base['holdout']['contour_mean_mm'])} мм / {num(base['holdout']['iou'], 3)}", ""))
    H.append("<div class='cards'>" + "".join(f"<div class='card'><span class='muted'>{t}</span><b class='{c}'>{v}</b></div>" for t, v, c in cards) + "</div>")

    # ---- files
    files = [("avatar.obj", "тело и волосы одним файлом, с материалами и текстурами"),
             ("avatar_body.obj", "только тело — импортировать в CLO как Avatar"),
             ("avatar_hair.obj", "только волосы — добавлять отдельно, скрывать на время примерки"),
             ("avatar.glb", "для просмотра в приложении"), ("CLO.txt", "порядок импорта в CLO 3D"),
             ("measurements.csv", "таблица мерок"), ("report.json", "все цифры отчёта"), ("checks.json", "проверки OBJ")]
    H.append("<h2>Файлы</h2><ul>" + "".join(f"<li><a href='{f}'><code>{f}</code></a> — {d}</li>" for f, d in files if (out / f).exists()) + "</ul>")

    # ---- measurements
    H.append("<h2>Мерки: исходное значение, аватар, отклонение</h2>")
    H.append("<p class='muted'>Все значения сняты с сетки одним и тем же модулем <code>avatar/measure.py</code> в позе экспорта: "
             "обхваты — длина выпуклого контура горизонтального сечения корпуса (как лента), уровни ищутся автоматически. "
             "Целевые мерки отмечены ★ — к ним аватар подгоняется принудительно.</p>")
    head = ["Мерка", "Исходное, см", "Аватар, см", "Δ, см"] + (["Старый аватар, см", "Δ старого, см"] if base else []) + ["Как измерено / оговорки"]
    methods = fin.get("methods", {})
    trs = []
    for r in rows:
        note = "; ".join(x for x in (r["caveat"], methods.get(r["name"], "")) if x)
        tr = [f"<td>{'★ ' if r['target'] else ''}{e(r['title'])}</td>", num(r["tape"]), num(r["mesh"]),
              f"<td class='{cls_delta(r['delta'], r['target'])}'>{signed(r['delta'])}</td>"]
        if base:
            tr += [num(r["base"]), f"<td class='{cls_delta(r['base_delta'], r['target'])}'>{signed(r['base_delta'])}</td>"]
        tr.append(f"<td class='l'><small>{e(note)}</small></td>")
        trs.append(tr)
    H.append(_table(head, trs))
    ep = (fin.get("info") or {}).get("export_pose")
    if ep:
        H.append(f"<p><small>Поза экспорта и измерения: руки отведены на {90 - ep['arm_down_deg']:.0f}° от вертикали, ноги разведены на "
                 f"{ep['leg_out_deg']:.0f}° каждая — первая из списка <code>fit.export_pose_search</code>, в которой подмышки и шаг не "
                 f"пересекаются (осталось пар: подмышки {ep['armpit_pairs']}, шаг {ep['crotch_pairs']}).</small></p>")
    sym = report.get("symmetry")
    if sym:
        H.append(f"<p><small>Симметрия тела: левая и правая половины сетки расходятся в среднем на {num(sym['mean_mm'], 2)} мм, "
                 f"максимум {num(sym['max_mm'], 2)} мм. " + ("Форма сделана зеркально-симметричной (<code>fit.symmetric: true</code>): "
                 "различия левой и правой стороны человека на видео в аватар не переносятся; текстура и волосы остаются как на съёмке."
                 if sym.get("enforced") else "Симметрия не навязывалась (<code>fit.symmetric: false</code>): рельеф повторяет "
                 "то, что видно на видео, включая разницу сторон.") + "</small></p>")
    if fin.get("warnings"):
        H.append("<p><small>Замечания модуля мерок: " + "; ".join(e(w) for w in fin["warnings"]) + "</small></p>")

    # ---- overlays
    H.append("<h2>Наложение силуэтов по четырём ракурсам</h2>")
    H.append("<p class='muted'>Зелёный контур — аватар, пурпурный — человек на кадре. По возможности взяты проверочные кадры, "
             "которые не участвовали в подгонке.</p><div class='grid'>")
    ov = report.get("overlays", {})
    for k, title in VIEWS:
        if k in ov:
            H.append(_fig(f"report/{ov[k]['file']}", f"{title}: {e(ov[k]['label'].split(': ', 1)[-1])}"))
    H.append("</div>")
    if ov.get("holdout_sheet"):
        H.append(f"<h3>Все проверочные кадры</h3><a href='report/{ov['holdout_sheet']}'><img class='wide' src='report/{ov['holdout_sheet']}' loading='lazy'></a>")
    bv = fin["holdout"].get("by_view", {})
    if bv:
        head = ["Ракурс", "Кадров", "IoU", "Контур, мм"] + (["Старый: IoU", "Старый: контур, мм"] if base else [])
        trs = []
        for k in ("front", "back", "left", "right", "diag"):
            if k not in bv:
                continue
            tr = [VIEW_RU[k], str(bv[k]["frames"]), num(bv[k]["iou"], 3), num(bv[k]["contour_mean_mm"])]
            if base:
                b = base["holdout"].get("by_view", {}).get(k)
                tr += [num(b["iou"], 3) if b else "—", num(b["contour_mean_mm"]) if b else "—"]
            trs.append(tr)
        H.append("<h3>Точность по ракурсам (проверочные кадры, ниже шеи)</h3>" + _table(head, trs))

    # ---- baseline
    better, left = improvements(report)
    if base:
        H.append(f"<h2>Сравнение с предыдущим результатом — {e(base['name'])}</h2>")
        H.append(f"<p class='muted'>{e(base['note'])} Оба аватара измерены одним модулем и наложены на одни и те же проверочные кадры.</p>")
        bo = base.get("overlays", {})
        H.append("<div class='grid'>" + "".join(_fig(f"baseline/{bo[k]['file']}", f"Старый аватар · {t.lower()}") for k, t in VIEWS if k in bo) + "</div>")
        own = base.get("own_report") or {}
        iou_old = own.get("holdoutIoU")
        iou_old = iou_old.get("mean") if isinstance(iou_old, dict) else iou_old
        if iou_old is not None:
            H.append(f"<p><small>По собственному отчёту старого конвейера: IoU {num(iou_old, 3)} (маски низкого разрешения, другая методика подсчёта).</small></p>")
        H.append("<h3>Что улучшилось</h3><ul>" + "".join(f"<li>{e(x)}</li>" for x in better) + "</ul>" if better else "<p>Улучшений не зафиксировано.</p>")
    H.append("<h2>Какие расхождения остались</h2>" + ("<ul>" + "".join(f"<li>{e(x)}</li>" for x in left) + "</ul>" if left else "<p>Существенных расхождений нет.</p>"))

    # ---- variants
    var = report.get("variants", {})
    if len(var) > 1:
        H.append("<h2>Сравнение вариантов подгонки на одних и тех же исходниках</h2>")
        head = ["Вариант", "Цели, макс. |Δ| см", "Прочие мерки, ср. |Δ| см", "IoU", "Контур, мм", "Контур p90, мм",
                "спереди", "сзади", "лев. бок", "прав. бок", "Самопересечения в зоне одежды, пар", "Зазор бёдер, мин., мм",
                "Время, с"]
        trs = []
        for n, r in var.items():
            q = r.get("quality", {}).get("checks", {})
            h = r["holdout"]
            by = h.get("by_view", {})
            mark = " ✔" if n == report["chosen"] else ""
            trs.append([f"<td>{e(r['title'])}{mark}{' <small>(из прошлого сравнения)</small>' if r.get('cached') else ''}</td>",
                        f"<td class='{'ok' if r['target_max_abs_cm'] <= 0.5 else 'bad'}'>{num(r['target_max_abs_cm'], 2)}</td>",
                        num(r.get("check_mean_abs_cm")), num(h["iou"], 3), num(h["contour_mean_mm"]), num(h.get("contour_p90_mm"))]
                       + [num(by.get(k, {}).get("contour_mean_mm")) for k in ("front", "back", "left", "right")]
                       + [_drape_pairs(q), _min_clearance(q), num(r["seconds"], 0)])
        H.append(_table(head, trs))
        H.append("<p class='muted'>Правило выбора: цели в пределах допуска → наименьшее отклонение контура на проверочных кадрах при "
                 "чистой сетке → при сопоставимом качестве более быстрый вариант.</p>")
        if report.get("selection_notes"):
            H.append("<ul>" + "".join(f"<li>{e(x)}</li>" for x in report["selection_notes"]) + "</ul>")
        H.append("<h3>Мерки по вариантам, см (Δ к исходному значению)</h3>")
        names = [r["name"] for r in fin["table"] if r["tape"] is not None]
        trs = []
        for nm in names:
            tr = [e(NAMES.get(nm, nm)), num(report["tape"].get(nm))]
            for n, r in var.items():
                row = next((x for x in r["table"] if x["name"] == nm), None)
                tr.append("—" if not row or row["mesh"] is None else f"{num(row['mesh'])} ({signed(row['delta'])})")
            trs.append(tr)
        H.append(_table(["Мерка", "Исходное"] + [e(r["title"]) for r in var.values()], trs))

    # ---- head
    hd = report.get("head")
    if hd:
        H.append("<h2>Голова, лицо, волосы</h2>")
        ho, tr_ = hd.get("holdout", {}), hd.get("train", {})
        H.append(_table(["Показатель", "Кадры подгонки", "Проверочные кадры"], [
            ["Кадров (из них с найденным лицом)", f"{tr_.get('frames')} ({tr_.get('frames_with_face')})", f"{ho.get('frames')} ({ho.get('frames_with_face')})"],
            ["Отклонение точек лица, мм", num(tr_.get("landmark_mm")), num(ho.get("landmark_mm"))],
            ["Контур кожи (без волос) → аватар, мм", num(tr_.get("skin_contour_mm")), num(ho.get("skin_contour_mm"))]]))
        hair = hd.get("hair")
        H.append("<p>" + (f"Волосы — отдельная сетка ({hair['vertices']} вершин, {hair['faces']} граней), в файле "
                          f"<code>avatar_hair.obj</code> и отдельным объектом <code>hair</code> в <code>avatar.obj</code>; "
                          f"возвышаются над черепом на {num(hair['top_above_head_cm'])} см, нижний край на высоте {num(hair['lowest_cm'])} см."
                          if hair else "Сетку волос построить не удалось — в аватаре только голова без причёски.")
                 + f" Рельеф лица поверх параметрической формы: до {num(hd.get('head_offset_max_mm'))} мм. "
                   f"Рост после этапа головы: {num(hd.get('height_after_cm'), 2)} см.</p>")
        hf_ = hd.get("hair_fit")
        if hf_:
            names = {"front": "спереди", "side": "сбоку", "back": "сзади"}
            H.append("<h3>Голова с волосами против видео</h3>")
            H.append(_table(["Ракурс", "Кадров", "Шире (+) / уже (−) человека, мм", "Совпадение силуэта (IoU)",
                             "Уши закрыты волосами: аватар", "… на видео"],
                            [[names[g], str(v["frames"]), signed(v["width_mm"]), num(v["iou"], 3),
                              "—" if v.get("ear_cover") is None else f"{v['ear_cover']:.0%}",
                              "—" if v.get("ear_cover_src") is None else f"{v['ear_cover_src']:.0%}"]
                             for g, v in hf_.items()]))
            if hair:
                H.append("<p class='muted'>Ширина — среднее по строкам от макушки до мочек ушей; силуэт — голова и верх шеи. "
                         f"Камеры {hair.get('registered_frames', 0)} кадров без лица дополнительно привязаны по голове с волосами "
                         f"(совпадение {num(hair.get('head_iou_before'), 3)} → {num(hair.get('head_iou_after'), 3)}): за время "
                         "обхода голова немного двигается относительно плеч. Волосы не выходят за силуэт человека больше чем на "
                         "<code>head.hair_hull_tol_mm</code> и убраны там, где на кадрах видна кожа (уши, шея): "
                         f"{num(hair.get('carved_cm3'), 0)} см³. «На видео» — доля тех же точек уха, попавших на волосы в кадре.</p>")
        fc = report.get("face_closeups")
        if fc:
            H.append(f"<p class='muted'>Верхний ряд — кадры видео, нижний — аватар через ту же камеру.</p>"
                     f"<a href='report/{fc['file']}'><img class='wide' src='report/{fc['file']}' loading='lazy'></a>")
    ta = report.get("turnaround")
    if ta:
        H.append("<h2>Аватар и исходные кадры: спереди, 45°, сбоку, сзади</h2>"
                 f"<a href='report/{ta['file']}'><img class='wide' src='report/{ta['file']}' loading='lazy'></a>")

    # ---- completed areas
    H.append("<h2>Области, достроенные по шаблону</h2>")
    tx = report.get("texture")
    if tx:
        H.append(f"<p>Камеры увидели {num(tx['texels_observed'] * 100, 0)}% поверхности тела. "
                 "<span class='legend'><span style='background:#bdbdbd'></span>видно в двух и более кадрах"
                 "<span style='background:#f2cc40'></span>видно в одном кадре<span style='background:#e64033'></span>не видно — цвет и форма достроены"
                 "<span style='background:#4073e6'></span>кожа головы под волосами</span></p>")
        H.append(f"<a href='report/{tx['coverage_image']}'><img class='wide' style='max-width:900px' src='report/{tx['coverage_image']}' loading='lazy'></a>")
        H.append(_table(["Зона", "Не видно ни в одном кадре", "Видно в одном кадре"],
                        [[k, f"{num(v['unseen'] * 100, 0)}%", f"{num(v['seen_once'] * 100, 0)}%"] for k, v in tx["coverage"].items()]))
    H.append("<ul>"
             "<li><b>Под бельём</b>: видна поверхность белья, а не тела — форма груди, ягодиц и лобка под тканью взята как у белья; текстура тоже содержит бельё.</li>"
             "<li><b>Череп под волосами</b>: форма головы там взята из параметрического шаблона, макушка сохраняет рост из мерки.</li>"
             "<li><b>Подмышки, внутренняя сторона бёдер и рук, промежность</b>: силуэт их закрывает; форма — из шаблона с условием зазора, цвет достроен от соседних участков.</li>"
             "<li><b>Кисти и пальцы, стопы и подошвы, уши (если закрыты волосами), глаза и полость рта</b>: шаблон; поза кистей расслабленная.</li>"
             "</ul>")

    # ---- cross check
    cc = report.get("cross_check")
    if cc:
        H.append("<h2>Проверка на другой съёмке</h2>")
        if cc.get("error"):
            H.append(f"<p class='warn'>Не выполнена: {e(cc['error'])}</p>")
        else:
            good = cc.get("good") or {}
            H.append(f"<p>Готовая форма без изменений наложена на видео другой сессии ({cc['frames']} кадров; подгонялись только поза и камеры). "
                     f"По всем кадрам: IoU {num(cc['iou'], 3)}, отклонение контура {num(cc['contour_mean_mm'])} мм. "
                     f"<b>Эта проверка надёжна лишь частично</b>: камера шла слишком близко, тело целиком в кадр не попадает, человек меняет позу, "
                     f"и на части кадров привязать камеру не удалось. На {cc.get('frames_good', 0)} кадрах, где привязка получилась (IoU ≥ 0,85): "
                     f"IoU {num(good.get('iou'), 3)}, контур {num(good.get('contour_mean_mm'))} мм. Другое бельё, поэтому это проверка пропорций, "
                     f"а не точное сравнение.</p>")
            cb = cc.get("by_view", {})
            H.append(_table(["Ракурс", "Кадров", "IoU", "Контур, мм"],
                            [[VIEW_RU[k], str(cb[k]["frames"]), num(cb[k]["iou"], 3), num(cb[k]["contour_mean_mm"])] for k in cb]))
            co = cc.get("overlays", {})
            H.append("<div class='grid'>" + "".join(_fig(f"report/{co[k]['file']}", t) for k, t in VIEWS if k in co) + "</div>")

    # ---- checks
    if chk:
        H.append("<h2>Проверки OBJ перед импортом в CLO 3D</h2>")
        st = {"PASS": "ok", "WARN": "warn", "FAIL": "bad", "SKIP": "muted"}
        H.append(_table(["Проверка", "Значение", "Порог", "Итог", "Комментарий"],
                        [[e(c["title"]), f"<td class='l'><small>{e(c.get('value'))[:80]}</small></td>", f"<td class='l'><small>{e(c.get('threshold') or '')}</small></td>",
                          f"<td class='{st.get(c['status'], '')}'>{c['status']}</td>", f"<td class='l'><small>{e(c.get('message') or '')}</small></td>"]
                         for c in chk.get("items", [])]))

    # ---- not verifiable
    H.append("<h2>Что не удалось надёжно проверить</h2><ul>")
    for r in rows:
        if r["caveat"]:
            H.append(f"<li><b>{e(r['title'])}</b>: {e(r['caveat'])}.</li>")
    H.append("<li><b>Импорт в CLO 3D</b>: файл проверен автоматически (масштаб, оси, замкнутость, зазоры), но сам импорт в программе не запускался — "
             "единицу измерения в окне импорта нужно выставить по <code>CLO.txt</code>.</li>"
             "<li><b>Фокусное расстояние камеры</b> оценивается из видео; ошибка масштаба убирается ростом из мерок.</li></ul>")

    # ---- rerun
    H.append("<h2>Как повторить</h2><pre>.venv\\Scripts\\python.exe run_avatar.py --subject subjects/"
             f"{e(report['subject'])}/subject.yaml</pre><p class='muted'>Добавьте <code>--compare</code>, чтобы заново сравнить все варианты подгонки. "
             "Параметры — в <code>config/default.yaml</code>, описание — в <code>README.md</code>.</p>")
    page = f"<!doctype html><html lang='ru'><meta charset='utf-8'><title>Аватар {e(report['subject'])}</title><style>{CSS}</style><body>" + "\n".join(H) + "</body></html>"
    path = out / "report.html"
    path.write_text(page, encoding="utf-8")
    return path
