# 2026-12-24 — File names in Chinese and other writing systems

[GitHub issue #44](https://github.com/juansebsol/re-pixel/issues/44): a picture named 阳关三叠 showed as black squares.
Names in Japanese, Korean, Arabic, Hebrew, Thai and Hindi did too.

**Cause:** the window had only egui's fonts, which hold Latin, Cyrillic and Greek. The names were read correctly, but
nothing asked the computer for its fonts.

## Changed

- The window uses the computer's installed fonts for the writing systems egui's fonts lack. A font is read when a name
  on screen first needs it, so nothing is embedded and an English-only session reads none.
- Chinese, Japanese and Korean share characters that each writes in its own shape. The first of the user's system
  languages that uses them picks the shapes; without one, Simplified Chinese is tried first. The languages come from
  the system's settings (`sys-locale`, already in the graph), because an app opened from the Dock or the Start menu has
  no `LANG`.

## Limits

- A writing system without an installed font still shows squares. This is most likely on Linux, where installing Noto
  fonts fixes it.
- The interface itself stays in English.

## Tests

- Names in six writing systems have every character, for each one the computer has a font for.
- The first of the user's languages written with Chinese characters picks the font, also when English comes first.
