# Архітектура генератора v2

Цей документ описує нову архітектуру генератора рукописних сторінок. Вона замінює поточний пакет `hwgen/`.
Старий код **не є еталоном**: він неправильно відображає гліфи (змінює символи замість того, щоб вставляти їх як написані). З нього беремо лише окремі перевірені частини та ідеї (розділ 9). Тести пишемо з нуля під кожен етап.

---

## 0. Що не так зараз (і чому «десь зламалось»)

| Проблема в `hwgen/` | Де | Наслідок |
|---|---|---|
| `GlyphSet.__init__` **непомітно змінює гліфи під час завантаження**: обрізає цятки й кінцеву пунктуацію, масштабує слова банку, перераховує entry/exit через `_band_points` | `glyphs.py:73–122` | Метрики в `index.json` ≠ метрики, з якими працює верстальник; зламатися може будь-що, і з даних цього не видно |
| Entry/exit обчислюються в **трьох місцях**: extract, `_band_points`, `mirrored()` | `extract.py`, `glyphs.py` | З'єднання залежать від того, яка версія спрацювала останньою |
| З'єднання літер **вшиті** в `Typesetter.word_box/_join` з магічними числами `0.10`, `0.012`, `0.3`, `0.05`, `0.85` | `boxes.py:199–248` | Окремо налаштувати не можна: міняєш з'єднання — ламаються відступи |
| Відступи розкидані: `gap` у тексті, `_spacing` у формулах, `word_space` у composer, константи `0.15/0.45` у `_pack` | `boxes.py`, `compose.py` | Немає одного місця, яке відповідає за «скільки між символами» |
| **Один RNG** на вибір варіантів, джитер відступів і розмітку | `Typesetter.rng`, `GlyphSet.rng` | Змінив один параметр — уся сторінка стала іншою, тож порівнювати «до/після» неможливо |
| Атрибути, яких немає в класі, додаються динамічно через `getattr` (`word_src`, `tall`, `_decimal`) | `boxes.py` | Мовчазні помилки, контракт атома ніде не описаний |
| Імітація руки розбита: інтервали — у верстальнику, поворот і масштаб — у рендері | `boxes.py:100`, `render.py:117` | Важко зрозуміти, звідки береться «тремтіння» |
| Один великий `config.yaml`, у якому параметри не належать конкретним модулям | — | Незрозуміло, який параметр що зачіпає |

---

## 1. Принципи

Ідеї, які залишаємо (код пишемо заново):

1. **Одиниця довжини — крок ліній розлиновки.** Перспектива враховується автоматично: масштаб = локальний крок / крок гліфа.
2. **Box-модель як у TeX** (`w`, `h`, `d`, y вгору) і **атоми** верхнього рівня з точками переносу.
3. **Фон як поліноми ліній** (`y(x)`, `step(x)`, `write_segments`) з `inputs/backgrounds/*.json`.
4. **Краї гліфів через SDF**: однакова різкість незалежно від скану й масштабу; одна товщина пера.
5. **Чорнило через multiply** на фото, потім розмиття, зерно й шум.
6. **Неруйнівне редагування**: `exclude/keep/quarantine` не чіпають PNG. У v2 цей принцип поширюється на **всі** правки гліфів.
7. **Банк слів**, гомогліфи, вибір варіантів без повторів підряд.
8. **Зіткнення перевіряються за растром чорнила**, а не за рамками боксів.

Нові принципи:

9. **Кожен модуль має свій конфіг, свій інтерфейс і свій прев'ю-режим.** Модуль можна налаштувати, не запускаючи весь рендер сторінки.
10. **Дані незмінні.** Модулі повертають нові об'єкти й не змінюють вхідні.
11. **Без магічних чисел у коді.** Кожен коефіцієнт є полем конфігу з коментарем.
12. **Окремий RNG на кожне призначення** (`variants`, `spacing`, `hand`, `ink`), виведений із `seed` і стабільного ключа. Зміна відступів не змінює вибір варіантів гліфів.

---

## 2. Модулі: загальна схема

```
                    ┌─────────────────────────── ДАНІ ГЛІФІВ ───────────────────────────┐
 template.pdf ─►  [extract] ─► glyphs/raw/  ──►  [glyph_edit] ─► glyphs/overrides.yaml
                   (етап 1)    PNG + index.json    (налаштування         (ручні правки)
                                                    й редагування)
                                       │                   │
                                       ▼                   ▼
                                  ┌──────────────────────────────┐
                                  │  glyphs  (Glyph Library)     │ ◄── єдине джерело метрик
                                  │  raw + overrides → GlyphRec  │
                                  └──────────────┬───────────────┘
                                                 │ GlyphRec (метрики, якорі, класи)
          ┌──────────────────────────────────────┼─────────────────────────────┐
          ▼                                      ▼                             ▼
   [spacing]                               [joins]                    [glyph_render]
   відступи між символами,                 з'єднання між              як гліф виглядає
   словами, знаками                        двома гліфами              на сторінці (SDF, перо)
          │                                      │                             │
          └───────────────┬──────────────────────┘                             │
                          ▼                                                    │
 solutions/*.txt ─► [markup] ─► AST ─► [typeset] ─► Box/Atom ─► [layout] ─► Page│
                                       (текст, формули)        (рядки,       │ │
                                                                сторінки)    ▼ ▼
                                                     [background] ─────► [render] ─► page_XX.jpg
                                                     геометрія фону       (hand + ink)
```

Пакет: `hw/` (новий, поряд зі старим `hwgen/`).

```
hw/
  core/            одиниці, типи геометрії, конфіг, RNG-потоки
  glyphs/          ① бібліотека гліфів: модель, сховище, вибір варіантів
  glyph_render/    ② відображення гліфа: режим raw (як написано), потім краї та товщина пера
  glyph_repair/    ремонт гліфів: пропуски, цятки — з diff відносно сирого
  joins/           ③ з'єднання між гліфами
  spacing/         ④ відступи
  glyph_edit/      ⑤ налаштування й редагування гліфів (CLI + локальний веб-редактор)
  studio/          ⑧ студія почерку: оболонка в браузері, розділи-класи (wizard, glyphs, settings, workspace),
                   ConfigSchema (форми всіх config/*.yaml з DEFAULTS модулів), JobRunner (команди hw у фоні)
  extract/         аркуші → сирі клітинки без обробки (зараз: hw/glyphs/cut.py)
  qa/              перевірки гліфів (glyphcheck, quality, карантин)
  markup/          розмітка рядків + парсер LaTeX
  typeset/         box-модель: текст, слова, математика
  layout/          рядки → сторінки: переноси, дірки, зіткнення
  background/      аналіз фонів → PageGeom
  render/          рендер сторінки: hand (імітація руки) + ink (чорнило)
  photo/           ⑦ фото-ефекти: blur — розмиття чорнила як у фото фону (config/blur.yaml)
  preview/         прев'ю окремих модулів (смужка слова, таблиця пар, сітка гліфів)
  cli.py
config/
  glyphs.yaml  glyph_render.yaml  joins.yaml  spacing.yaml
  typeset.yaml layout.yaml        hand.yaml   ink.yaml   paths.yaml
```

Правило залежностей: стрілки йдуть лише вниз. `glyphs` не знає про `joins` і `spacing`. `joins` і `spacing` не знають одне про одного й про `typeset`. `render` не знає про `markup`.

---

## 3. `core`: спільна основа

```python
# hw/core/types.py
@dataclass(frozen=True)
class Pt:  x: float; y: float                # одиниці кроку, y вгору від базової лінії

@dataclass(frozen=True)
class Affine: sx: float = 1; sy: float = 1; rot: float = 0; shear: float = 0

# hw/core/config.py
def load_section(name: str, schema: type[T]) -> T    # config/<name>.yaml → frozen dataclass з валідацією
                                                     # невідомий ключ = помилка (а не мовчазне ігнорування)
# hw/core/rng.py
class Rng:
    def __init__(self, seed: int)
    def stream(self, *key) -> random.Random          # stream("variants"), stream("spacing", page, line) …
```

---

## 4. ① `glyphs`: бібліотека гліфів

**Відповідає за:** знати, які гліфи є, їхні метрики та якорі, і вибрати варіант.
**Не відповідає за:** обробку зображень, з'єднання, відступи, малювання.

### Модель

```python
class GlyphClass(Enum):
    CYR_LOWER, CYR_UPPER, LAT_LOWER, LAT_UPPER, DIGIT, GREEK,
    OPERATOR, PUNCT, BRACKET, WORD, SYMBOL

@dataclass(frozen=True)
class Anchor:
    x: float; y: float                        # кроки від лівого краю / від базової лінії
    source: Literal["auto", "manual"]         # хто поставив

@dataclass(frozen=True)
class GlyphRec:
    id: str                 # «u0430_v2»: стабільний ідентифікатор варіанта
    key: str                # «а», «w:Знайти:», «(@2»
    cls: GlyphClass
    file: str               # PNG альфи (вже оброблений: див. нижче)
    step_px: float
    width: float; ascent: float; descent: float     # кроки
    bearing_l: float; bearing_r: float               # власні поля гліфа (для spacing)
    x_height: float | None
    entry: Anchor | None; exit: Anchor | None        # для joins
    joinable_in: bool; joinable_out: bool            # чи може приймати / віддавати з'єднання
    mirror: bool = False
    tags: frozenset[str] = frozenset()               # «kept_tail:.», «tall», …
```

### Звідки беруться дані (шари, без жодних прихованих змін)

```
glyphs/scan/index.json + *.png     ← extract: сирі клітинки зі сканів (основне джерело)
glyphs/photo/index.json + *.png    ← те саме з фото (запасне)
glyphs/derived/                    ← обчислене автоматично (альфа, якорі, bearings): кожен крок окремо, поверх сирих
glyphs/overrides.yaml              ← glyph_edit (людина: правки поверх автоматики)
glyphs/exclude.txt                 ← виключені варіанти
            │
            ▼  GlyphLibrary.load() = raw ⊕ overrides ⊕ exclude  (чиста функція, лише злиття)
       GlyphRec
```

Сирі клітинки ніколи не перезаписуються. Будь-яке автоматичне обчислення (відділення чорнила від паперу, якорі, bearings) — окремий крок, що пише в `glyphs/derived/` і має свій звіт. Після завантаження `GlyphRec` точно дорівнює тому, що записано на диску: жодних прихованих змін під час завантаження.

### Інтерфейс

```python
class GlyphLibrary:
    @classmethod
    def load(cls, root: Path, cfg: GlyphsCfg) -> "GlyphLibrary"
    def variants(self, key: str) -> list[GlyphRec]
    def resolve(self, key: str) -> tuple[str, bool] | None       # гомогліфи, дзеркало «}»←«{@3»
    def bank_words(self) -> list[str]                             # для typeset
    def alpha(self, rec: GlyphRec) -> np.ndarray                  # PNG → float32, кеш

class VariantPicker:                                              # окремо від бібліотеки
    def __init__(self, lib: GlyphLibrary, rng: random.Random, cfg: GlyphsCfg)
    def pick(self, key: str) -> GlyphRec | None                   # без повторів підряд; force_variant для тестів
    missing: set[str]
```

### `config/glyphs.yaml`

```yaml
root: glyphs
homoglyphs: {a: а, x: х, ...}          # заміни схожих символів — у конфігу, не в коді
no_repeat_window: 1                    # скільки останніх варіантів не повторювати
word_bank: {enabled: true, math_exclude: [sin, cos, arcsin, ln]}
```

---

## 5. ② `glyph_render`: відображення гліфа

**Відповідає за:** перетворення `GlyphRec` + афінного перетворення на альфа-патч сторінки.
**Не відповідає за:** розташування гліфа (це typeset/layout) і випадкові відхилення (це `render/hand`).

```python
class GlyphShape:                       # підготовка один раз на гліф, з кешем на диску (glyphs/cache/)
    def sdf(self, rec: GlyphRec) -> SDF          # поле відстаней + щільність натиску
    def pen_width(self) -> float                 # типова товщина пера (кроки)

class GlyphRasterizer:
    def __init__(self, shape: GlyphShape, cfg: GlyphRenderCfg)
    def patch(self, rec: GlyphRec, M: np.ndarray, out_size) -> np.ndarray   # альфа 0..1 у px сторінки
```

**Режим `raw` (етап 1).** Гліф вставляється точно як написаний: лише відділення чорнила від паперу, масштаб під крок лінії, нахил за лінією, ресемплінг з антиаліасингом. Жодних змін форми штриха.

**Ремонт (етап 2)** — окремі кроки, кожен вмикається явно й видає diff відносно сирого гліфа (скільки додано/прибрано і де); крок, що виходить за ліміт, для цього гліфа не застосовується:

```
raw alpha ─► [fill_gaps] ─► [drop_specks] ─► [pen_normalize] ─► [edge: alpha | sdf]
```

### `config/glyph_render.yaml`

```yaml
pipeline: []              # етап 1: порожньо = raw; етап 2: [fill_gaps, drop_specks, pen_normalize]
limits: {max_added_ratio: 0.08, max_removed_ratio: 0.02}
edge_mode: alpha          # alpha | sdf
edge_px: 1.0
sdf_threshold: 0.5
word_threshold: 0.3       # бліді ділянки слів банку
tube_fill: {enabled: true, width_ratio: 0.75, low_threshold: 0.06}
drop_specks: {enabled: true, min_area_ratio: 0.015, keep_for: "іїijё;:!?.,·%"}
pen_normalize: {enabled: true, max_shift_ratio: 0.4, min_width_ratio: 0.35}
pressure: {enabled: true, amount: 0.18}
```

**Прев'ю:** `hw preview glyph а` показує сітку всіх варіантів «а»: оригінал, SDF і результат на сторінці при 3 масштабах.

---

## 6. ③ `joins`: з'єднання між буквами

**Відповідає за:** дано лівий гліф (уже розміщений) і правий гліф. Вирішити, чи їх з'єднувати, куди поставити правий гліф і який штрих намалювати між ними.
**Не відповідає за:** відступи між незʼєднаними літерами (це spacing) і малювання штриха (це `render`).

```python
@dataclass(frozen=True)
class JoinResult:
    connected: bool
    dx: float                    # позиція лівого краю правого гліфа (кроки, від лівого краю лівого)
    dy: float                    # вертикальний зсув правого гліфа
    stroke: list[Pt] | None      # точки штриха з'єднання (або None)
    stroke_width: float          # множник товщини пера
    reason: str                  # «ok», «dy_too_big», «pair_blocked», «no_anchor»: для прев'ю й дебагу

class JoinRule(Protocol):                       # стратегія: можна мати кілька
    def join(self, left: Placed, right: GlyphRec, scale: float) -> JoinResult

class Joiner:
    def __init__(self, cfg: JoinsCfg)
    def join(self, left: PlacedGlyph, right: GlyphRec, scale: float) -> JoinResult
        # 1) policy:   чи дозволена пара (класи, whitelist/blacklist, joinable_in/out)
        # 2) anchors:  entry/exit з GlyphRec (ручні мають пріоритет над авто)
        # 3) geometry: вибрати стратегію (overlap | line | curve) за відстанню й різницею висот
        # 4) fallback: якщо не вийшло, повернути connected=False, і тоді відступ дає spacing
```

Стратегії (`hw/joins/strategies.py`):

| Стратегія | Коли | Що робить |
|---|---|---|
| `overlap` | entry/exit уже майже збігаються | Ставить гліф так, щоб якорі збіглися з перекриттям `overlap`, без штриха |
| `line` | різниця ≤ `line.max_dist` | Прямий штрих exit→entry |
| `curve` | більша відстань, але ≤ `curve.max_dist` | Кубічна Безьє з дотичними з напрямку хвостиків |
| `lift` | інакше | Відрив ручки: `connected=False`, маленький проміжок `lift_gap` |

### `config/joins.yaml`

```yaml
enabled: true
default_strategy: auto            # auto | overlap | line | curve | none
classes: {from: [CYR_LOWER], to: [CYR_LOWER]}   # які класи з'єднуються
block_pairs: ["о|о"]              # пари, які не з'єднувати («ліва|права»)
allow_pairs: []                   # примусово дозволити
max_dy_shift: 0.04                # max вертикальний зсув правої літери для підгонки (кроки × масштаб)
overlap: 0.012                    # наскільки правий гліф заходить на лівий
line:  {max_dist: 0.10, min_draw: 0.015, width: 0.85, slack: 0.3}
curve: {max_dist: 0.25, tension: 0.4, width: 0.85}
lift_gap: 0.05
anchor_band: {lo: -0.06, hi: 0.42} # смуга пошуку авто-якорів (кроки від базової лінії): параметр для extract
```

Усі числові параметри з'єднань — лише в цьому конфігу, у коді жодних магічних чисел.

**Прев'ю:** `hw preview joins` малює таблицю «ліва × права» для вибраних літер. У кожній клітинці буде пара зі з'єднанням, кольором позначено стратегію, підписано `reason`. `hw preview word "ймовірність"` показує слово з підсвіченими якорями та штрихами.

---

## 7. ④ `spacing`: відступи

**Відповідає за:** горизонтальний проміжок між двома сусідніми елементами рядка (символами, словами, знаками, атомами формул) і його випадкову варіацію.
**Не відповідає за:** з'єднані пари (там позицію дає joins), переноси й вирівнювання рядка (це layout), вертикальні зсуви індексів (це typeset).

Модель: таблиця «клас лівого × клас правого» → базовий проміжок. Поверх неї є кернінг для конкретних пар, потім множник контексту (текст/формула/скрипт) і джитер.

```python
class SpaceCls(Enum):
    LETTER, DIGIT, WORD, REL, BIN, PUNCT, DECIMAL, OPEN, CLOSE, FUNC, OP, SPACE

@dataclass(frozen=True)
class SpaceQuery:
    left: SpaceCls; right: SpaceCls
    left_key: str | None; right_key: str | None     # для кернінгу
    context: Literal["text", "math", "script", "frac"]
    scale: float

class Spacer:
    def __init__(self, cfg: SpacingCfg, rng: random.Random)
    def gap(self, q: SpaceQuery) -> float           # кроки (вже × scale, з джитером)
    def word_space(self, scale: float) -> float
    def classify(self, key: str, ctx) -> SpaceCls    # «,» між цифрами → DECIMAL; унарний мінус → LETTER
```

Відступ рахується **між чорнилом**, а не між рамками PNG: `gap` додається до `bearing_r` лівого та `bearing_l` правого (поля з `GlyphRec`). Так зникає залежність відступів від того, наскільки щільно extract обрізав клітинку.

### `config/spacing.yaml`

```yaml
mode: ink                  # ink — відступ між чорнилом (bearings); box — між рамками зображень
jitter_pct: 10.0           # випадкова варіація ±
base: 0.012                # за замовчуванням між символами
word: 0.32                 # між словами
table:                     # клас_лівого: {клас_правого: проміжок}; «*» = будь-який
  REL:     {"*": 0.055}
  "*":     {REL: 0.055, BIN: 0.045}
  BIN:     {"*": 0.045}
  PUNCT:   {"*": 0.09}
  DECIMAL: {"*": 0.007}
  "*|DECIMAL": 0.006
  FUNC:    {"*": 0.05}
  OPEN:    {"*": 0.005}
  "*|CLOSE": 0.005
kerning:                   # конкретні пари, додаються до table
  "Г|а": -0.03
  "1|1": 0.02
context_scale: {text: 1.0, math: 1.0, script: 0.8, frac: 0.9}
line:                      # використовує layout, але живе тут: усе про горизонтальні відступи разом
  first_indent: 0.15
  part_gap: word           # між частинами @center/@right
  overflow_tail: 0.45      # дописати «хвіст» за край зони замість переносу
  overflow_soft: 0.15
```

**Прев'ю:** `hw preview spacing "M(X) = 1,06 кг"` показує рядок із підписаними проміжками між кожною парою (значення + рядок таблиці, з якого воно взялося). Режим `--compare sample.jpg` ставить поруч кроп зі зразка в тому ж масштабі.

---

## 8. ⑤ `glyph_edit`: налаштування й редагування гліфів

**Відповідає за:** ручні правки гліфів поверх автоматики, без зміни PNG і `raw/index.json`.

### Що можна правити (на варіант або на весь ключ)

```yaml
# glyphs/overrides.yaml
u0430_v2:                     # конкретний варіант
  baseline: +0.02             # зсув базової лінії (кроки)
  entry: [0.05, 0.12]         # ручний якір (джерело стає manual)
  exit:  [0.41, 0.20]
  bearing_l: 0.01
  bearing_r: -0.01
  top: 0.45                   # верхня межа: висота над базовою лінією (кроки); без поля — авто (верх чорнила)
  scale: 0.97
  joinable_out: false
  tags: [+tall]
"а":                          # усі варіанти «а»
  cls: CYR_LOWER
  scale: 1.02
"w:Знайти:":
  exclude: true               # те саме, що exclude.txt, але з коментарем поруч
  note: "переписати в шаблоні"
```

Пріоритет: `variant` > `key` > `raw`. Кожне поле опційне.

### Інструменти

```python
class GlyphEditor:                                  # API, яким користуються і CLI, і веб-редактор
    def __init__(self, lib_root: Path)
    def get(self, glyph_id) -> GlyphRec              # із застосованими правками
    def set(self, target: str, **fields) -> None     # валідація + запис у overrides.yaml
    def reset(self, target: str, *fields) -> None
    def exclude(self, glyph_id, note="") / keep(glyph_id)
    def diff(self) -> list[Change]                    # що змінено відносно raw
    def auto_anchors(self, glyph_id) -> tuple[Anchor, Anchor]   # переобчислити авто-якорі (для порівняння)
```

CLI:

```
hw glyph list а                       # варіанти, метрики, прапорці, джерело якорів
hw glyph set u0430_v2 baseline=+0.02 exit=0.41,0.20
hw glyph reset u0430_v2 exit
hw glyph exclude u03c6_v2 --note "схожа на 4"
hw glyph diff                          # усі ручні правки
hw glyph sheet                         # контактний аркуш з позначками правок
```

Локальний веб-редактор (`hw glyph edit` запускає `http://localhost:8765`, файл `hw/glyph_edit/web/`):

* сітка гліфів із фільтром за ключем і класом; червоним позначено карантин і exclude;
* картка гліфа: перетягнути базову лінію, верхню межу (`top`), entry, exit, bearings; повзунок scale;
  кожне поле вкладки метрик — описувач у `web/metrics.js` (межі, ефективне значення, лінія, рух миші), на
  боці Python — група полів у `fields/` (`TopFields` — верхня межа); нове поле не зачіпає інших;
* панель «контекст»: вибраний гліф у живих словах (`ає`, `на`, `ма`…) через справжні `joins` і `spacing`, тож видно, як правка впливає на з'єднання й відступи;
* кнопка «Зберегти» робить `GlyphEditor.set(...)` і пише в `overrides.yaml`.
* вкладка «Обрізання» (`web/crop.js`, `fields/crop.py`, бібліотека — `glyphs/cutout.py` `ManualCut`): рамка гліфа
  в сирій клітинці (`crop`), підсилення чорнила всього гліфа (`gain`) і в прямокутниках (`boosts`) — для блідих
  частин, які автоматика відрізала чи стерла (крапка «і»). `GlyphLibrary.disk` — гліфи як на диску, `base` —
  disk ⊕ обрізання (інше зображення, точки зсунуті під нову рамку); `anchors.json` і кеш профілів чорнила
  рахуються на `disk`. Ручні точки редактор зсуває під час збереження рамки (`shift_points`); точки й рамку
  одного гліфа в одному пакеті не приймає.

Бекенд — простий HTTP-сервер на стандартній бібліотеці + JSON API над `GlyphEditor`. Рендер прев'ю робить той самий `preview`-модуль, що й CLI.

---

## 9. Що беремо зі старого коду

Старий код не є еталоном. Окремі частини, не пов'язані з відображенням гліфів, беремо **лише після перевірки** на реальних даних:

| Що | Звідки | Умова |
|---|---|---|
| Генерація шаблону з ArUco + розкладка клітинок | `template.py`, `data/template_layout.json` | Розкладку скопійовано в `hw/data/`, використовується в `hw/glyphs/cut.py` |
| Аналіз фонів (лінії, поле, дірки) → `PageGeom` | `background.py` | Перевірити, що лінії точно лягають на фон |
| Парсер LaTeX і розмітки рядків | `mathparse.py`, `compose.parse_markup_line` | Перевірити на `examples/all_constructs.txt` |
| Допоміжні інструменти | `tools/verify_solutions.py`, `compare.py`, `measure_samples.py` | Як є |

Пишемо з нуля: `glyphs`, `glyph_render`, `glyph_repair`, `joins`, `spacing`, `glyph_edit`, `typeset`, `layout`, `render`, `qa`.
Пакет `hwgen/` видаляємо, коли перевірені частини переїдуть у `hw/`.

### Приставлення за справжнім чорнилом і розтягування високих гліфів

* `typeset/attach.py` — `InkAttacher`: межі ∫/∑/підстановки, складні степені й індекси ставляться так, щоб між
  **справжнім** чорнилом (профілі без ручних bearings, `GlyphInkProfiles.fine`) був заданий проміжок
  (`sup_clear`/`sub_clear`, `scripts.gap`). Міра — ④ `InkGeometry` (`for_attach`: сітка `spacing.ink.attach_row_bin`,
  допуск по висоті з одного боку). Прості степені в рядку — те саме через `Piece.attach` у `Spacer.gap`.
  Відступи між звичайними символами (з bearings) не змінюються.
* `glyphs/stretch.py` — `StretchZoneFinder` (прямі ділянки штриха), `VerticalStretcher` (рядки поза ділянками 1:1,
  ділянки розтягуються лише по y), `StretchedGlyphs` (віртуальний `GlyphRec` з `origin`, альфа через
  `GlyphLibrary.add_virtual`). `typeset/tall.py` — `TallGlyphFitter`: гліф заданої висоти для дужок, ∫, риски
  підстановки; `stretch_mode: zones | uniform` у кожному розділі. Аркуш: `python -m hw typeset stretch`.
* Драбина високих знаків (`size: natural` у `int`, `sum`, `subst`, `fences`; `fixed` — як було, код у
  будівнику): `typeset/ladder.py` — `TallLadder` (ступені «∫» → «∫@2», «(» → «(@2», вибір за висотою, пороги
  `switch`), `typeset/sizing.py` — `NaturalSizer` (гліф у своєму розмірі; вищий ступінь або розтягування на
  різницю через `TallGlyphFitter.at_least`; без стискання, крім `fences.shrink`), `typeset/span.py` —
  `OperandSpan` (вираз біля знака до `ladder.stop`) і `InkHeights`. Висоту виразу міряє `Typesetter` у дві фази
  ряду (`_build_signs`): спершу сусіди, тоді знак; бік — `Builder.operand_side` (∫ — праворуч, «|ₐᵇ» — ліворуч),
  результат — `node.extra["span"]` (масштаб 1, переживає перебудову при переносі). Аркуш:
  `python -m hw typeset ladder`.
  Корінь (`builders/sqrt.py`, `size: natural`): знак як написаний; під високий вираз — `StretchedGlyphs` з
  `typeset.stretch ⊕ sqrt.long_stroke` (`zones: single`, `direction: along` — `StrokeDirection` зсуває нові рядки
  вбік за нахилом штриха; точки гліфа переносяться), засічка й перекладина — свого розміру.

### Контракт між typeset і render

Typeset видає лише дані, без зображень:

```python
@dataclass(frozen=True)
class GlyphItem:  rec: GlyphRec; at: Pt; sx: float; sy: float; nojit: bool = False
@dataclass(frozen=True)
class StrokeItem: pts: tuple[Pt, ...]; width: float; kind: Literal["frac","connect","sqrt","box","bracket"]
@dataclass(frozen=True)
class Box:  w: float; h: float; d: float; items: tuple[GlyphItem | StrokeItem, ...]
@dataclass(frozen=True)
class Atom: box: Box; cls: SpaceCls; gap: float; brk: str | None; src: Literal["bank","composed","punct",None]; tall: bool
```

---

## 10. Як модулі збираються (pipeline)

```python
def render(sources, cfgs, seed):
    rng   = Rng(seed)
    lib   = GlyphLibrary.load(cfgs.paths.glyphs, cfgs.glyphs)          # ① (+ ⑤ overrides)
    pick  = VariantPicker(lib, rng.stream("variants"), cfgs.glyphs)
    join  = Joiner(cfgs.joins)                                          # ③
    space = Spacer(cfgs.spacing, rng.stream("spacing"))                 # ④
    ts    = Typesetter(pick, join, space, cfgs.typeset)
    pages = Layout(ts, space, cfgs.layout, load_backgrounds(cfgs.paths)).run(parse(sources))
    raster = GlyphRasterizer(GlyphShape(lib, cfgs.glyph_render), cfgs.glyph_render)  # ②
    R = PageRenderer(raster, Hand(cfgs.hand, rng), Ink(cfgs.ink, rng))
    return [R.render(p) for p in pages]
```

---

## 11. Тестування

Старих тестів немає: вони видалені. Тести пишемо з нуля під кожен етап, на **справжніх** гліфах (`glyphs/scan/`). Етап закривається, коли тести проходять і ви прийняли результат візуально.

| Етап | Що перевіряємо |
|---|---|
| 0. Сирі клітинки | Кожна клітинка відповідає своєму місцю на скані; базова лінія збігається з пунктиром |
| 1. Сире відображення | Форма гліфа на сторінці = оригінал після масштабу; гліф стоїть на лінії; висота малої літери ≈ 0,45 кроку |
| 2. Ремонт | Пропуски закриті; додано/прибрано не більше ліміту, тобто символ не змінився |
| 3. З'єднання | Лінія починається й закінчується на чорнилі; заборонені пари не з'єднуються |
| 4. Відступи | Виміряні відступи збігаються з таблицею `spacing.yaml`; порівняння з вимірами зі зразків |
| 5. Редактор | `set → get → reset` повертає до вихідного стану; невалідні значення відхиляються |

Завдяки окремим RNG-потокам зміна параметрів одного модуля не змінює результат інших.

---

## 12. Етапи робіт

0. **Сирі клітинки** зі сканів і фото → `glyphs/scan/`, `glyphs/photo/` (зроблено: `python -m hw cut`).
1. **Сире відображення:** `core`, `glyphs`, `glyph_render` у режимі `raw`, `background`, мінімальний `preview`. Гліфи в рядку без з'єднань, з фіксованим відступом, точно як написані. Формат `overrides.yaml` закладаємо одразу (правка базової лінії).
2. ~~**Ремонт гліфів**~~ — **скасовано** (рішення користувача 2026-11-26): гліфи лишаються як написані — без заповнення пропусків, підсилення блідих штрихів, прибирання цяток і поправки символів. Погані варіанти — лише вручну через `glyphs/exclude.txt`. Модуль `glyph_repair` не пишемо.
3. **З'єднання між гліфами** (`joins`): якорі, правила пар, стратегії ліній, прев'ю пар.
   Зроблено (на перевірці): авто-точки (`joins/anchors.py`), правила й крива (`joins/joiner.py`),
   лінія — справжня рукописна рисочка «−»/«–», вигнута вздовж кривої (`joins/strips.py`, `joins/stroke.py`),
   короткий відступ прописних пар (`spacing/fixed.py`), аркуш пар `hw joins`.
4. **Відступи** (`spacing`): таблиця класів, кернінг, пробіли між словами, варіація.
   Зроблено (на перевірці): `spacing/classes.py` (класи + контекст), `table.py` (таблиця, кернінг, контекст),
   `jitter.py` (варіація), `ink.py` (міра «між чорнилом», профілі гліфів, кеш `ink_profiles.json`),
   `spacer.py` (фасад для верстки), `measure.py` + `recognize.py` + `fit.py` (виміри на фото → таблиця),
   `preview.py` (`hw spacing preview`). Замість bearings-чисел — профілі чорнила по висоті (косі штрихи);
   ручні `bearing_l/bearing_r` — добавка в overrides.yaml. Прописні пари теж ставить spacing (③ лише малює лінію).
5. **Редактор гліфів** (`glyph_edit`): CLI, потім локальний веб-редактор.
   Зроблено (на перевірці): `glyph_edit/store.py` (OverridesStore: атомарний запис, довідка, резервні копії),
   `fields/` (JoinFields, BearingFields, MetricFields — незалежні групи полів), `editor.py` (GlyphEditor: картки,
   пакетні зміни, рівні «символ/варіант», прев'ю з незбереженими змінами), `server.py` (JSON API), `web/`
   (app.js — спільне: список, виділення Shift/Ctrl, чернетка, скасування, прев'ю; metrics.js; points.js).
   Бібліотека тримає сирі записи (`GlyphLibrary.base`) і перезастосовує правки (`apply`); профілі чорнила
   кешуються для сирих гліфів і перераховуються точно під baseline/scale/bearings. CLI — за потреби.
6. **Далі:** формули (`typeset`), переноси й сторінки (`layout`), імітація руки й чорнило (`render`).
   6.1 зроблено (на перевірці): `markup/mathtree.py` (парсер LaTeX → дерево; перенесено зі старого коду після
   перевірки на всіх формулах), `typeset/box.py` (Box, GlyphItem, StrokeItem), `typeset/builders/` (frac, scripts,
   sqrt, bigop: int/sum/subst, fences, tables: cases/bracket/boxed (таблиць немає) — кожна конструкція окремим класом зі своїм
   розділом `config/typeset.yaml`), `typeset/typesetter.py` (формула → Piece/Compound для верстки, hlist з ④
   відступами), `typeset/ink.py` (чорнило й профіль боксу), `typeset/render.py` (рендер Compound, штрихи з довгих
   ліній), `typeset/measure.py` (дроби з фото), `typeset/preview.py`. Layout: `tall_lines` — просте правило місця.
   Лінії рукою — `typeset/handline.py` (HandLine: хвиля, тиск, початок/закінчення, загин; стиль на вид лінії).
   Товщина масштабованих гліфів — `glyph_render/thickness.py` (ThicknessCompensator: карта відстаней).
   6.3 зроблено (на перевірці): лише розмиття як у фото (імітацію руки скасовано автором) — пакет `photo/blur/`
   (`config/blur.yaml`): `probes.py` (виміри: краї аркуша/дірок, лінії розлиновки й поля, край чорнила),
   `fit.py` (підгонка профілів пачкою), `field.py` (BlurField: розфокус по зонах + спільне видовження/змаз),
   `estimator.py` (BlurEstimator, кеш `inputs/backgrounds/<фон>_blur.json`), `apply.py` (InkBlur: розмиття альфи
   на різницю «фон − власна м'якість чорнила», калібрування InkCalibration), `sheet.py` (прев'ю).
   Рендер: `render_page(..., blur=None)` — як без модуля.
   Профіль фону — `background/profile.py` (ProfileStore + ProfilePart): усе, що модулі міряють на фото фону,
   будується автоматично в `inputs/backgrounds/<фон>_profile.yaml` (частина перебудовується, коли змінилось фото
   або її налаштування); ручні правки фону — `<фон>_manual.yaml` (не перезаписується). Частина `blur` —
   `photo/blur/estimator.py: BlurPart`. Команда `python -m hw backgrounds prepare [--force]`.

Кожен етап — окреме погодження перед початком.
