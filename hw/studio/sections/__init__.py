"""⑧ Розділи студії: kind → клас. Новий вид розділу — клас тут і kind у config/studio.yaml."""
from .glyphs import GlyphsSection
from .settings import SettingsSection
from .wizard import WizardSection
from .workspace import WorkspaceSection

KINDS = {c.kind: c for c in (WizardSection, GlyphsSection, SettingsSection, WorkspaceSection)}
