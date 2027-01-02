# 2027-01-01 — A clearer name for the AppImage's source download

The source of the program that starts the AppImage is now `RePixel-<version>-appimage-runtime-source.tar`. In 0.8.0 it is
`RePixel-0.8.0-appimage-starter-source.tar`. The AppImage project calls this program the runtime, so people who use AppImages know that
word. What is in the file, and the AppImage itself, are unchanged.

- **Changed:** the name in `packaging/linux/package.sh`, the check in `test-install.sh`, the notice inside the AppImage, `NOTICE`, the
  README, `packaging/README.md` and [decision 0010](../decisions/0010-appimage-starter.md).
- **0.8.0 keeps its name:** the notice inside that AppImage gives it.
- **Updates are not affected:** update tools look for the `.zsync` files, whose names did not change.

Checked on the Mac: the scripts' syntax, and that the file `package.sh` names is the one `test-install.sh` looks for and the notice
gives. The real build runs on GitHub's machines (the Installers workflow).
