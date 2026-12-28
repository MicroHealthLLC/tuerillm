TueriLLM @VERSION@ for macOS (universal: Apple Silicon + Intel)
================================================================

1. Double-click "Install TueriLLM.pkg" and follow the installer.
   It installs the `tuerillm` command to /usr/local/bin and the
   TueriLLM launcher to /Applications.

2. Start TueriLLM:
     - open "TueriLLM" from Applications or Launchpad (opens Terminal), or
     - open Terminal and run:   tuerillm

   Useful commands:
     tuerillm                  interactive TUI Control Center
     tuerillm desktop status   detect GPU / RAM / disk and check model fit
     tuerillm desktop serve    OpenAI-compatible /v1/* API on 127.0.0.1:8080

The TueriLLM.app in this disk image is the same launcher the installer
places in /Applications; you can also drag it to the Applications folder
yourself. It needs the `tuerillm` command installed by the package.

If macOS says the package or app "cannot be opened because it is from an
unidentified developer" (unsigned builds), right-click (Control-click) it
and choose Open, or clear the quarantine flag in Terminal:

    xattr -d com.apple.quarantine ~/Downloads/TueriLLM-*.dmg

Uninstall:   sudo /usr/local/tuerillm/uninstall.sh

License: Apache License 2.0 (see LICENSE.txt)
https://github.com/MicroHealthLLC/tuerillm
