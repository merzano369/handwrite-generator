"""⑥ Дах кореня з ваших ліній «|@2»: окремий елемент, який налаштовується незалежно від знака «√».

  anchors.py  автоматичні точки: вихід даху на «√» (кінець перекладини), вхід/вихід шматка лінії (кінці
              штриха); ручні — у редакторі гліфів (overrides.yaml, ті самі поля entry/exit, що й у літер)
  piece.py    LinePiece — шматок лінії між її entry та exit: довжина, середня лінія, маска обрізки
  builder.py  RoofBuilder — ланцюжок шматків над виразом: перший заходить у перекладину знака, наступні
              (інші варіанти) приєднуються стиком як лінія з'єднання літер ③, останній обрізається й згасає
Налаштування — розділ sqrt_roof у config/typeset.yaml (і в редакторі гліфів, з прев'ю).
"""
from .anchors import RoofAnchors
from .builder import ROOF_DEFAULTS, RoofBuilder
from .piece import LinePiece, axis_window

__all__ = ["ROOF_DEFAULTS", "LinePiece", "RoofAnchors", "RoofBuilder", "axis_window"]
