<!-- Документація старого генератора hwgen (v1). Він не є еталоном і буде видалений після перенесення перевірених частин у hw/. -->

# hwgen (v1, застарілий — лишається до перенесення перевірених частин)

## hwgen — генератор «рукописних» сторінок зошита

Дослідницький проєкт: розмітка розв'язку (текст + підмножина LaTeX) → сторінки зошита на фото фонів,
написані гліфами почерку автора.

## Встановлення

```
python -m pip install -r requirements.txt
```

## Команди

```
python -m hwgen template [--mono]            # template.pdf (червона розмітка) / template_mono.pdf (сіра, для ч/б принтера)
python -m hwgen backgrounds                  # аналіз фонів → inputs/backgrounds/*.json + debug/bg_*.jpg
python -m hwgen extract                      # inputs/glyph_sheets/ → glyphs/ + glyphs/contact_sheet_XX.png
python -m hwgen extract --sheets inputs/samples/scan   # зі сканів шаблону (поточний набір гліфів)
python -m hwgen contact                      # перемалювати контрольний аркуш після правки glyphs/exclude.txt
python -m hwgen check solutions/             # синтаксис розмітки, відсутні гліфи, к-сть сторінок (без рендеру)
python -m hwgen render solutions/ --out out/ --seed 42
```

Допоміжне:

```
python tools/verify_solutions.py             # незалежна перевірка всіх чисел у розв'язках (sympy/scipy)
python tools/compare.py out/page_01.jpg inputs/samples/IMG_0430.JPG   # фрагменти поруч у тому ж масштабі
python tools/measure_samples.py              # вимірювання стилю зі зразків → debug/style_measurements.json
```

## Порядок роботи

1. `python -m hwgen template` → надрукувати, заповнити за `TEMPLATE_INSTRUCTIONS.md`, фото/скани → `inputs/glyph_sheets/`.
2. `python -m hwgen extract` → переглянути `glyphs/contact_sheet_*.png`, погані гліфи → `glyphs/exclude.txt`
   (ім'я з підпису під гліфом, напр. `u0430_v2`, або «а 2», або просто символ), `python -m hwgen contact`.
3. Розв'язки — `solutions/NN.txt` за `STYLE.md` (формат розмітки — розділ 12).
4. `python tools/verify_solutions.py` → усі числа мають збігтися.
5. `python -m hwgen render solutions/ --out out/ --seed 42` → `out/page_01.jpg …`.
6. Візуальна перевірка (`tools/compare.py`), за потреби — правка `config.yaml` і повторний рендер.

Повний цикл «умови → розв'язки → перевірка → фото» одним запитом — скіл `.claude/skills/hwgen-homework/SKILL.md`.

## Структура

| Файл | Що робить |
|---|---|
| `STYLE.md` | стиль запису розв'язків + вимірювання з фото + формат розмітки |
| `config.yaml` | усі параметри: імітація руки, верстка, штрихи, чорнило |
| `hwgen/charset.py` | інвентар гліфів шаблону (символи, кількість варіантів, банк слів) |
| `hwgen/template.py` | етап 1: A4-шаблон з ArUco, розкладка `hwgen/data/template_layout.json` |
| `hwgen/background.py` | етап 2: лінії розлиновки (поліноми), поле, дірки, пружина, робоча зона, локальний крок |
| `hwgen/extract.py` | етап 3: вирівнювання за ArUco, спектральне відділення чорнила в оптичній густині, PNG з м'якою альфою, вхід/вихід штриха, контрольний аркуш |
| `hwgen/solid.py` | суцільні штрихи гліфа: нормалізація, бліді ділянки → повна ширина, заливка білих смуг (петлі лишаються), містки через пропуски ручки, одна товщина пера |
| `hwgen/glyphcheck.py` | перевірка гліфа: напівпрозорість, дірки-смуги, перетяжки, пропуски, цятки, втрати й домальоване відносно оригіналу (`glyphs/src/`) |
| `hwgen/mathparse.py` | парсер підмножини LaTeX |
| `hwgen/boxes.py` | етап 4: box-модель (w, h, d), математика, пропис зі з'єднаннями |
| `hwgen/compose.py` | етапи 4/6: розмітка → рядки → сторінки (переноси, дірки, зіткнення за растром чорнила, чергування фонів) |
| `hwgen/render.py` | етап 5: гліфи за кривою лінії, рукописні штрихи, multiply-чорнило, розмиття/зерно/шум |
| `hwgen/glyphs.py` | набір гліфів: метрики, вибір варіантів без повторів, заміни |

## Нотатки

* Усе вимірюється в кроках ліній розлиновки, тому перспектива фону враховується автоматично: масштаб
  гліфа в кожному рядку = локальний крок / крок гліфа.
