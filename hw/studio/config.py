"""⑧ Типові налаштування студії (config/studio.yaml перекриває будь-який ключ).

enabled — які розділи показувати і в якому порядку; sections — опис кожного розділу (kind — клас розділу).
Прибрати розділ — прибрати його з enabled; новий розділ «файли + команди» — лише опис з kind: workspace.
Шляхи — відносно кореня проєкту. Команди (jobs.args) — аргументи `python -m hw`.
"""
from __future__ import annotations

from ..core import config as C

IMAGES = ["jpg", "jpeg", "png", "tif", "tiff"]

STEPS = [
    {"id": "sheets", "title": "Заповнити шаблон і завантажити скани", "section": "template",
     "hint": "Надрукуйте template.pdf у масштабі 100 %, заповніть синьою ручкою, відскануйте (300 dpi, колір) "
             "і перетягніть файли в розділ «Шаблон».",
     "done": ["inputs/glyph_sheets/*.jpg", "inputs/glyph_sheets/*.jpeg", "inputs/glyph_sheets/*.png",
              "inputs/glyph_sheets/*.tif", "inputs/glyph_sheets/*.tiff", "glyphs/scan/index.json"]},
    {"id": "cut", "title": "Вирізати клітинки шаблону", "section": "template", "job": "template.cut",
     "hint": "Кнопка «Вирізати клітинки». Сторінки визначаються за маркерами в кутах.",
     "done": ["glyphs/scan/index.json"], "after": ["inputs/glyph_sheets/*.jpg", "inputs/glyph_sheets/*.jpeg",
                                                "inputs/glyph_sheets/*.png", "inputs/glyph_sheets/*.tif",
                                                "inputs/glyph_sheets/*.tiff"]},
    {"id": "derive", "title": "Обробити чорнило гліфів", "section": "template", "job": "template.derive",
     "hint": "Кнопка «Обробити чорнило»: з клітинок виділяється штрих (форма не змінюється).",
     "done": ["glyphs/derived/scan/index.json"], "after": ["glyphs/scan/index.json"]},
    {"id": "glyphs", "title": "Перевірити й поправити гліфи", "section": "glyphs",
     "hint": "Розділ «Гліфи»: виключіть зіпсовані варіанти, поправте відступи, базову лінію, точки з'єднань. "
             "Крок вважається пройденим після першого збереження правок.",
     "done": ["glyphs/overrides.yaml"], "check": "yaml_nonempty"},
    {"id": "samples", "title": "Завантажити фото свого зошита", "section": "samples",
     "hint": "5–10 фото сторінок, написаних вами (рівно, при денному світлі) — з них міряються відступи.",
     "done": ["inputs/samples/*.jpg", "inputs/samples/*.jpeg", "inputs/samples/*.png"]},
    {"id": "spacing", "title": "Виміряти відступи між символами", "section": "samples", "job": "samples.measure",
     "hint": "«Виміряти відступи» → «Таблиця з вимірів» → «Застосувати таблицю» (запише config/spacing.yaml).",
     "done": ["out/stage4/spacing_fit.yaml"], "after": ["inputs/samples/*.jpg", "inputs/samples/*.jpeg"]},
    {"id": "spacing_apply", "title": "Застосувати виміряні відступи", "section": "samples", "job": "samples.apply",
     "hint": "«Застосувати таблицю»: default, word і таблиця в config/spacing.yaml (стара — у config/backups/).",
     "done": ["config/spacing.yaml"], "after": ["out/stage4/spacing_fit.yaml"]},
    {"id": "backgrounds", "title": "Завантажити фото чистих сторінок зошита", "section": "backgrounds",
     "hint": "Фото порожніх сторінок (розворот видно цілком, без тіней) — на них пишуться сторінки.",
     "done": ["inputs/backgrounds/*.jpg", "inputs/backgrounds/*.jpeg", "inputs/backgrounds/*.png"]},
    {"id": "bg_analyze", "title": "Проаналізувати фони", "section": "backgrounds", "job": "backgrounds.analyze",
     "hint": "Лінії, поле, дірки й пружина знаходяться самі; перевірте контрольні картинки.",
     "done": ["inputs/backgrounds/*.json"], "after": ["inputs/backgrounds/*.jpg", "inputs/backgrounds/*.jpeg"]},
    {"id": "bg_prepare", "title": "Підготувати профілі фонів", "section": "backgrounds", "job": "backgrounds.prepare",
     "hint": "Розмиття кожного фону (щоб чорнило було таким же м'яким, як фото).",
     "done": ["inputs/backgrounds/*_profile.yaml"], "after": ["inputs/backgrounds/*.jpg", "inputs/backgrounds/*.jpeg"]},
    {"id": "settings", "title": "Налаштувати під себе", "section": "settings", "check": "info",
     "hint": "Заголовок і позначка на полі (Верстка → header_title, header_margin), темність чорнила, "
             "розмір почерку. Кожну зміну видно в прев'ю."},
    {"id": "solutions", "title": "Написати розв'язки", "section": "solutions",
     "hint": "Текст і $формули$ (формат — STYLE.md); один файл — одна задача.",
     "done": ["solutions/*.txt"]},
    {"id": "render", "title": "Згенерувати сторінки", "section": "solutions", "job": "solutions.render",
     "hint": "Кнопка «Згенерувати сторінки» → out/pages. Після будь-якої зміни — згенеруйте знову.",
     "done": ["out/pages/*.jpg"], "after": ["solutions/*.txt", "config/*.yaml", "glyphs/overrides.yaml"]},
]

SETTINGS_SOURCES = {
    "layout": "hw.layout.simple:DEFAULTS",
    "glyph_render": "hw.glyph_render.raw:DEFAULTS",
    "ink": "hw.render.page:DEFAULTS",
    "spacing": "hw.spacing.spacer:DEFAULTS",
    "joins": "hw.joins.joiner:DEFAULTS",
    "typeset": "hw.typeset.typesetter:DEFAULTS",
    "blur": "hw.photo.blur:DEFAULTS",
    "glyphs": "hw.glyphs.library:DEFAULTS",
    "paths": "hw.pipeline:PATHS_DEFAULTS",
    "derive": "hw.glyphs.derive:DEFAULTS",
    "background_analyze": "hw.background.analyzer:BackgroundAnalyzer.DEFAULTS",
    "glyph_edit": "hw.glyph_edit.editor:DEFAULTS",
    "studio": "hw.studio.config:DEFAULTS",
}

DEFAULTS = {
    "port": 8765,
    "open_browser": True,
    "seed": 42,
    "guide": "docs/GUIDE.md",           # інструкція (меню → «Інструкція»)
    "enabled": ["wizard", "template", "glyphs", "samples", "backgrounds", "settings", "solutions"],
    "sections": {
        "wizard": {"kind": "wizard", "title": "Старт", "icon": "🏁",
                   "hint": "Кроки налаштування по порядку: стан кожного визначається сам за файлами.",
                   "steps": STEPS},
        "glyphs": {"kind": "glyphs", "title": "Гліфи", "icon": "✍",
                   "hint": "Відступи, базова лінія, масштаб, точки з'єднань, обрізання, дріб і корінь."},
        "settings": {
            "kind": "settings", "title": "Налаштування", "icon": "⚙",
            "hint": "Усі параметри генератора. Зміни видно в прев'ю одразу; «Зберегти» записує у config/*.yaml "
                    "(коментарі лишаються, стара версія — у config/backups/).",
            "sources": SETTINGS_SOURCES,
            "titles": {
                "layout": "Верстка сторінок", "glyph_render": "Вигляд гліфів", "ink": "Чорнило",
                "spacing": "Відступи", "joins": "З'єднання літер", "typeset": "Формули", "blur": "Розмиття як на фото",
                "glyphs": "Бібліотека гліфів", "paths": "Фони сторінок", "derive": "Обробка чорнила гліфів",
                "background_analyze": "Аналіз фонів", "glyph_edit": "Редактор гліфів", "studio": "Студія",
            },
            "choices": {
                "glyphs.source": ["scan", "photo"],
                "spacing.mode": ["ink", "box"],
                "blur.source": ["measured", "manual"],
                "glyph_edit.default_scope": ["variant", "key"],
                "glyph_render.thickness.mode": ["uniform", "proportional"],
            },
            "hidden": ["studio.sections", "studio.enabled", "glyph_edit.params", "glyph_edit.param_tabs"],
            "preview_configs": ["paths", "glyphs", "glyph_render", "spacing", "layout", "ink", "joins", "typeset",
                                "blur"],
            "preview_text": r"Знайти: ймовірність $P(A)=\frac{3}{8}$, $M(X)=\sqrt{2}+x^2$",
            "preview_width": 1700,
            "preview_step": 110,
        },
        "template": {
            "kind": "workspace", "title": "Шаблон", "icon": "📄",
            "hint": "Шаблон гліфів: надрукувати, заповнити, завантажити скани, вирізати й обробити.",
            "intro": "1) Завантажте й надрукуйте шаблон (масштаб 100 %; шкала вгорі — рівно 50 мм). 2) Заповніть "
                     "синьою ручкою, як пишете в зошиті (інструкція — TEMPLATE_INSTRUCTIONS.md). 3) Відскануйте "
                     "300 dpi кольором і перетягніть файли нижче. 4) «Вирізати клітинки», потім «Обробити чорнило».",
            "downloads": [{"title": "Шаблон (кольоровий)", "path": "template.pdf"},
                          {"title": "Шаблон (для ч/б принтера)", "path": "template_mono.pdf"},
                          {"title": "Як заповнювати", "path": "TEMPLATE_INSTRUCTIONS.md"}],
            "slots": [{"id": "sheets", "title": "Скани заповненого шаблону", "dir": "inputs/glyph_sheets",
                       "types": IMAGES, "hint": "Усі сторінки шаблону; назви файлів — будь-які."}],
            "jobs": [{"id": "cut", "title": "Вирізати клітинки", "args": ["cut", "inputs/glyph_sheets", "glyphs/scan"],
                      "tags": ["glyphs"]},
                     {"id": "derive", "title": "Обробити чорнило", "args": ["derive", "--source", "scan"],
                      "tags": ["glyphs"]},
                     {"id": "anchors", "title": "Точки з'єднань (аркуш)", "args": ["anchors"], "tags": ["glyphs"]}],
            "galleries": [{"title": "Аркуш точок з'єднань", "glob": "out/anchors_sheet.png"}],
        },
        "samples": {
            "kind": "workspace", "title": "Фото зошита", "icon": "📷",
            "hint": "Ваші справжні сторінки: з них міряються відступи й геометрія дробів.",
            "intro": "Завантажте 5–10 фото сторінок, написаних вами. «Виміряти відступи» → «Таблиця з вимірів» → "
                     "«Застосувати таблицю» — і генератор ставить символи так само щільно, як ви. "
                     "«Прев'ю відступів» показує порівняння з фото.",
            "slots": [{"id": "samples", "title": "Фото ваших сторінок", "dir": "inputs/samples", "types": IMAGES,
                       "hide": ["*_zone.png"]}],
            "jobs": [{"id": "measure", "title": "Виміряти відступи", "args": ["spacing", "measure"]},
                     {"id": "fit", "title": "Таблиця з вимірів", "args": ["spacing", "fit"]},
                     {"id": "apply", "title": "Застосувати таблицю", "args": ["spacing", "apply"],
                      "tags": ["config"]},
                     {"id": "preview", "title": "Прев'ю відступів", "args": ["spacing", "preview"]},
                     {"id": "typeset", "title": "Прев'ю формул", "args": ["typeset", "preview"]}],
            "galleries": [{"title": "Відступи: прев'ю й порівняння", "glob": "out/stage4/spacing_preview.png"},
                          {"title": "Формули: прев'ю", "glob": "out/stage6/typeset_preview.png"}],
            "reports": [{"title": "Виміряна таблиця відступів", "path": "out/stage4/spacing_fit.yaml"}],
        },
        "backgrounds": {
            "kind": "workspace", "title": "Фони", "icon": "🖼",
            "hint": "Фото чистих сторінок зошита, на яких пишуться згенеровані сторінки.",
            "intro": "Завантажте фото порожніх сторінок (з пружиною ліворуч і праворуч). «Аналізувати» знаходить "
                     "лінії, поле, дірки й пружину — перевірте контрольні картинки. «Підготувати профілі» міряє "
                     "розмиття кожного фото. Порядок фонів — Налаштування → Фони сторінок.",
            "slots": [{"id": "bg", "title": "Фото чистих сторінок", "dir": "inputs/backgrounds", "types": IMAGES,
                       "hide": ["*_zone.png"], "hint": "Маски зони письма (*_zone.png) будує аналіз — їх тут не видно."}],
            "jobs": [{"id": "analyze", "title": "Аналізувати нові фони", "args": ["backgrounds", "analyze"]},
                     {"id": "analyze_all", "title": "Перерахувати всі", "args": ["backgrounds", "analyze", "--force"]},
                     {"id": "prepare", "title": "Підготувати профілі", "args": ["backgrounds", "prepare"]}],
            "galleries": [{"title": "Контроль аналізу (лінії, поле, дірки)", "glob": "debug/backgrounds/*.jpg"}],
        },
        "solutions": {
            "kind": "workspace", "title": "Розв'язки й сторінки", "icon": "📚",
            "hint": "Тексти розв'язків і готові сторінки зошита.",
            "intro": "Один файл — одна задача: текст і $формули$ LaTeX (формат — STYLE.md). «Згенерувати сторінки» "
                     "пише out/pages/page_XX.jpg. «Перевірити верстку» шукає налазення рядків.",
            "slots": [{"id": "solutions", "title": "Розв'язки", "dir": "solutions", "types": ["txt"], "edit": True}],
            "jobs": [{"id": "render", "title": "Згенерувати сторінки", "args": ["render", "solutions", "--out",
                                                                               "out/pages"]},
                     {"id": "check", "title": "Перевірити верстку", "args": ["layout", "check", "solutions"]}],
            "galleries": [{"title": "Готові сторінки", "glob": "out/pages/*.jpg"}],
        },
    },
}


def load_cfg(config_dir: str | None = None) -> dict:
    cfg = C.load("studio", DEFAULTS, config_dir)
    bad = [s for s in cfg["enabled"] if s not in cfg["sections"]]
    if bad:
        raise C.ConfigError(f"studio.enabled: немає опису розділів {bad} (є: {', '.join(cfg['sections'])})")
    return cfg
