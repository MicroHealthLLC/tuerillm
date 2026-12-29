TueriLLM @VERSION@ for macOS (universal: Apple Silicon + Intel)
================================================================

Install by dragging TueriLLM.app into Applications. The app is completely
self-contained — open it from Applications or Launchpad and it launches
the TueriLLM interactive Control Center in Terminal.

Optional CLI installer:
  If you want `tuerillm` on your PATH and shell completions, install the
  companion TueriLLM-@VERSION@-macos-universal.pkg from the GitHub Release,
  or symlink the bundled binary yourself:

    sudo ln -sfn /Applications/TueriLLM.app/Contents/Resources/tuerillm /usr/local/bin/tuerillm

Useful commands:
  tuerillm                  interactive TUI Control Center
  tuerillm desktop status   detect GPU / RAM / disk and check model fit
  tuerillm desktop serve    OpenAI-compatible /v1/* API on 127.0.0.1:8080

If macOS says the app "cannot be opened because it is from an unidentified
developer" (unsigned builds), right-click (Control-click) it and choose Open,
or clear the quarantine flag in Terminal:

  xattr -d com.apple.quarantine /Applications/TueriLLM.app

License: Apache License 2.0
https://github.com/MicroHealthLLC/tuerillm
