# File names in Han (and other scripts) draw instead of showing as black squares

A picture named with Han characters showed as black squares in the interface on macOS. The text was never an
encoding problem: egui draws a character only if an installed face has it, the interface stack had egui's faces
(Latin, Cyrillic, Greek) with no embedded craft-fonts faces, and no on-demand system-font candidates were
registered, so the Mac's own PingFang was never asked for.

The font stack now registers `SystemCandidates` on demand, as the other Craft apps do, with the OS locale ordering
the regional Han faces. A script's face is read the first time visible text needs it, so file and folder names in
Han, kana, Hangul, Arabic and the rest draw from the fonts the machine already has; nothing is embedded and the
English interface is unchanged.
