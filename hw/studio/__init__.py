"""⑧ Студія почерку: увесь шлях налаштування генератора в одному вікні браузера.

  python -m hw studio            → http://localhost:8765 (браузер відкривається сам)

Розділи (config/studio.yaml → enabled; кожен — окремий клас зі своїм розділом конфігу, прибрати = прибрати з enabled):
  wizard     WizardSection     майстер: кроки зі станом (визначається за файлами) і підказками
  glyphs     GlyphsSection     редактор гліфів (hw/glyph_edit) у студії
  settings   SettingsSection   усі параметри config/*.yaml формами, з прев'ю й записом без втрати коментарів
  workspace  WorkspaceSection  загальний розділ «файли + команди»: шаблон, фото зошита, фони, розв'язки
Команди генератора (cut, derive, render …) запускає JobRunner у фоні, по одній.
"""
