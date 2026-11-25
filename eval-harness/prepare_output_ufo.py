"""Copy a reference UFO into a writable trace target."""

import plistlib
import shutil
import sys
from pathlib import Path


def prepare_output_ufo(reference: Path, output: Path) -> None:
    # Dereference both the reference itself and links within it so clearing
    # the trace target cannot modify any of the reference files.
    shutil.copytree(reference, output, symlinks=False)
    glyphs = output / "glyphs"
    for glif in glyphs.glob("*.glif"):
        glif.unlink()
    with (glyphs / "contents.plist").open("wb") as contents:
        plistlib.dump({}, contents)


if __name__ == "__main__":
    prepare_output_ufo(Path(sys.argv[1]), Path(sys.argv[2]))
