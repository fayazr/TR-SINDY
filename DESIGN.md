# Drishti Vision — Design System (FieldForge Daylight)

Drishti Vision (formerly Turbulence Realm SINDy) adopts the **FieldForge daylight design system** (Operate mode) in Godot 4.7 for desktop (Linux, Windows) and Android.

## Direction
- **World:** a daylight scientific instrument. White cards (`#FFFFFF`) float over a pale sky ground (`#EEF2F5`), ink is near-black (`#0E1116`), and readouts are large, tabular, and crisp.
- **Colour discipline:** colour is reserved strictly for physics — Turbo, RdBu_r, and inferno flow-field colormaps, quiver overlays, and status dots.
- **Retired:** the legacy PyQt6 dark/cream themes and `glass_background.py` blur effects are removed.

## Colour Tokens (`godot/scripts/UiTheme.gd`)

| Role | Token | Value |
|---|---|---|
| Sky ground | `BG` | `#EEF2F5` |
| Floating card | `PANEL` | `#FFFFFF` |
| Inset surface (KPI tiles, tab tracks, inputs) | `ELEVATED` | `#F3F5F7` |
| Hairline border | `BORDER` | `#E1E6EA` |
| Ink (primary pills, selection, slider fill, hover pill) | `ACCENT` / `TEXT` | `#0E1116` |
| Ink hover | `INK_SOFT` | `#2B3038` |
| Secondary text | `TEXT_2` | `#4B5562` |
| Muted text | `TEXT_3` | `#68717D` |
| Success / warning / error | `SUCCESS` / `WARNING` / `ERROR` | `#13855B` / `#A35F00` / `#C4352B` |
| Card shadow | `SHADOW` | `rgba(15, 23, 36, 0.07)`, blur 16, offset `(0, 4)` |
| Chart series | `SERIES` | `#0E1116`, `#8A949F`, `#2F6BD8`, `#D9480F`, `#0F8A6A` |

## Typography
- **Typeface:** Urbanist variable font (OFL, bundled in `godot/fonts/urbanist-latin.woff2` + `urbanist-latin-ext.woff2`) with tabular figures (`tnum`) enabled and system sans fallback for Greek/math symbols.
- **Monospace:** JetBrains Mono / Fira Code / DejaVu Sans Mono for discovered SINDy equations, cross-validation tables, and velocity data tables.
- **KPI readouts:** whole integer part rendered in ink (`#0E1116`), decimals and units rendered in muted (`#68717D`).

## Components & Plots
- **Native Godot charts (`LineChart.gd`):** monochrome line series with horizontal hairlines only, no outer frame, and an ink value pill on hover — used for frame speed, SINDy RMSE/MAE per frame, spatial/temporal energy spectra, POD cumulative energy, and ML training loss.
- **Field plots (`src/tr_sindy_app/bridge/plots.py`):** matplotlib rendered with matching daylight tokens (`#FFFFFF` background, `#0E1116` ink titles, `#E1E6EA` hairlines, Turbo/RdBu_r/inferno colormaps) and paired with the native 96-step `ColorLegend.gd` colorbar card.
- **Adaptive layout:** side-by-side floating cards (12 px gutter) on desktop; two-row top bar and stacked full-width cards (6 px gutter, touch-sized controls) on Android and narrow viewports (`TR_MOBILE=1`).

## Phone shell (Android, 3.0.6 / 4.1.4)

Built for portrait phones first (reference device: Galaxy S26 Ultra, 1440x3120, about 3.5 px per dp), rotating to landscape for plots. Desktop is unchanged; this applies on Android, or with `TR_MOBILE=1` for previews (`TR_UI_SCALE`, `TR_INSETS="top,bottom"` simulate density and system bars).

- **Units:** the window's content scale is the screen density (`MobileUi.apply_density`), so every size is in dp. Body text 15 dp, captions 13 dp, touch targets 48 dp, slider knob 26 dp, SpinBox step buttons 40 dp wide.
- **Edge to edge:** the APK draws behind the status and gesture bars; the shell pads by the safe-area insets (`MobileUi.insets`).
- **Material:** frosted glass. Cards are white at 62 % over a lit ground (pale sky `#EDF1F6` with soft fields of the site blue `#3A8DDE`, cyan and violet), with a 1 dp white edge and no shadow (a shadow would show through the glass). Inset tiles become a 5 % ink tint. Menus, dialogs and the More sheet stay opaque so text over content is always legible.
- **Structure:** one glass top bar (brand, Open, the single primary action: Run / Track, then pipeline steps or the Video / Controls / Telemetry switch, then status), one page that scrolls as a single column (`MobileUi.phone_flow`; results lead and controls follow), and a bottom navigation bar of five destinations with drawn 2 dp icons and an ink pill for the active one. In landscape the bar becomes a left rail and pages return to side-by-side.
- **More sheet:** secondary destinations (Drishti: Inference, Export, Settings, About; Gathi: Camera, Demo, Export data, About) as 52-60 dp rows over a scrim.
- **Back:** closes the sheet, then a dialog, then the Gathi Controls/Telemetry view, then returns to the first page, then quits.
- **Dialogs:** fitted to the phone width between the bars (`MobileUi.popup_fit`); the ROI dialog stacks its tools and coordinates in two columns.
