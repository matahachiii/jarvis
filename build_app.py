"""
Build Jarvis.app: the icon for the Dock (Phase 7 step 5). The program itself: app/main.m.

Run:  python build_app.py            -> ~/Applications/Jarvis.app        (~20 s)
Again after a change in app/, or when the Jarvis folder has moved. macOS then asks the permissions once more: for macOS
it is a new app (it has no paid Apple certificate, only a local signature).

Needs Apple's command line tools (clang, codesign; they came with Homebrew) and Pillow (the icon). Nothing is
downloaded. Changes to Jarvis himself (Python) or to the HUD need no new build.
"""

import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from jarvis.core.config import PROJECT_ROOT
from jarvis.village import PORT

APP = Path.home() / "Applications" / "Jarvis.app"
SOURCE = PROJECT_ROOT / "app" / "main.m"
ICON = PROJECT_ROOT / "app" / "icon.png"
FRAMEWORKS = ("AVFoundation", "Cocoa", "WebKit")


def info_plist() -> dict:
    """What macOS must know about the app. The texts are shown when it asks for a permission; without the text of a
    permission macOS ends the program that needs it. Python runs inside this app, so its permissions are here too."""
    return {
        "CFBundleName": "Jarvis",
        "CFBundleDisplayName": "Jarvis",
        "CFBundleIdentifier": "local.jarvis.app",
        "CFBundleExecutable": "Jarvis",
        "CFBundleIconFile": "Jarvis",
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": "7.0",
        "CFBundleVersion": "1",
        "LSMinimumSystemVersion": "13.0",
        "NSHighResolutionCapable": True,
        "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},      # the HUD is http, on this Mac only
        "NSMicrophoneUsageDescription": "Jarvis listens for \"Hey Jarvis\" and your question. Nothing leaves this Mac.",
        "NSCalendarsUsageDescription": "Jarvis reads your calendar when you ask about it.",
        "NSCalendarsFullAccessUsageDescription": "Jarvis reads your calendar when you ask. He changes nothing.",
        "NSAppleEventsUsageDescription": "Jarvis opens and closes apps and controls Spotify when you ask.",
        "NSDesktopFolderUsageDescription": "The Jarvis folder is on your Desktop.",
        "NSDocumentsFolderUsageDescription": "Jarvis searches your files when you ask.",
        "NSDownloadsFolderUsageDescription": "Jarvis searches your files when you ask.",
        "JarvisFolder": str(PROJECT_ROOT),
        "JarvisHUD": f"http://127.0.0.1:{PORT}/hud",
    }


def run(*command: str) -> bool:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"FAILED: {' '.join(command[:3])} ...\n{(result.stderr or result.stdout).strip()[:4000]}")
    return result.returncode == 0


def build(target: Path) -> bool:
    (target / "Contents" / "MacOS").mkdir(parents=True)
    (target / "Contents" / "Resources").mkdir()
    (target / "Contents" / "Info.plist").write_bytes(plistlib.dumps(info_plist()))

    from PIL import Image
    Image.open(ICON).save(target / "Contents" / "Resources" / "Jarvis.icns")

    print("Compiling...", flush=True)
    frameworks = [word for name in FRAMEWORKS for word in ("-framework", name)]
    return (run("xcrun", "clang", "-O2", "-fobjc-arc", "-mmacosx-version-min=13.0", str(SOURCE), *frameworks,
                "-o", str(target / "Contents" / "MacOS" / "Jarvis"))
            and run("codesign", "--force", "--sign", "-", str(target)))


def main() -> int:
    if subprocess.run(["pgrep", "-x", "Jarvis"], capture_output=True).returncode == 0:
        print("Jarvis.app is running. Quit it first (Command+Q).")
        return 1
    with tempfile.TemporaryDirectory(prefix="jarvis_app_") as temp:
        fresh = Path(temp) / "Jarvis.app"
        if not build(fresh):
            print("\nNot built. The old app, if there is one, is still there.")
            return 1
        APP.parent.mkdir(exist_ok=True)
        if APP.exists():
            shutil.rmtree(APP)
        shutil.copytree(fresh, APP, symlinks=True)
    print(f"Built: {APP}\nOpen it:  open {APP}\nKeep it in the Dock: right-click its icon > Options > Keep in Dock.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
