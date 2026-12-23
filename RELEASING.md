# Releasing Periscope

A release is a GitHub release named after a version tag (`v0.2.0`) with three files:

| File | Built on | What it is |
|---|---|---|
| `Periscope-<version>-arm64.dmg` | macOS, Apple Silicon | The Mac app with the engine frozen by PyInstaller. Ad-hoc signed, not notarized. |
| `Periscope-<version>-win.zip` | Windows (see below for a Mac) | The Windows app. The engine ships as Python source and sets itself up on first launch. |
| `Periscope-<version>-win-setup.exe` | Windows | The same as the zip, as an installer. Left out if it doesn't build. |

Each of them contains the **graph helper**, `periscope-graph`: a small program built from llama.cpp, which the engine asks
what a model computes. Without it Periscope opens only the few model families it has its own code for, so a build
without it stops with an error.

- It is compiled for each system on that system by `engine/native/build.py`, from one fixed version of llama.cpp (`TAG`
  and `COMMIT` at the top of that file; to move to a newer llama.cpp, change both, and the version named in
  `engine/native/LICENSE-llama.cpp.txt`).
- That needs git, CMake 3.18 or newer (`python -m pip install cmake` will do) and a C++ compiler: Xcode's command line
  tools (`xcode-select --install`) on a Mac, Visual Studio 2022 or its Build Tools on Windows. It takes 2 to 5 minutes and
  downloads llama.cpp's source from GitHub.
- In the Mac app it is `Contents/Resources/engine/periscope-graph`, signed with the rest of the app; in the Windows app
  `resources\engine-src\native\build\periscope-graph.exe`. llama.cpp's licence lies next to it and has to stay there.
- `python app/scripts/check-engine.py <the .dmg or .zip>` unpacks a finished download into a folder with an odd name,
  opens a small model with it, and converts another one. The workflow does this for every build.

Next to it lies **llama.cpp's converter**, the folder `llama-convert`: the Python program that makes a GGUF of a model that
comes as `.safetensors`.

- `engine/native/build.py` copies it from the same llama.cpp source as the helper; there is nothing to compile. A build
  without it, or with one of another version, stops with an error.
- What it needs of other packages (`transformers`, `sentencepiece`, `protobuf`) is in `engine/requirements.txt`. In the Mac
  app these are frozen into the engine, without the parts of `transformers` that are the models themselves
  (`engine/periscope-engine.spec` says which): about 11 MB more in a download of some 290 MB (measured on Linux, December 2026).
- When you move to another llama.cpp or another `transformers`, let `check-engine.py` run on the result: what the
  converter imports is read from its source when the engine is frozen, but what `transformers` loads while it runs isn't.

Normally GitHub Actions builds and publishes all of it when you push the tag. If Actions isn't available, you can do
the same by hand on a Mac (see the end).

## With GitHub Actions

1. **Set the new version** in `app/package.json` and `app/package-lock.json`. This changes both:

   ```bash
   cd app
   npm version 0.2.0 --no-git-tag-version
   ```

2. **Write the release notes** in `.github/release_notes.md`: the download table (with the new file names), how to
   open the app on a Mac the first time, and "What's new in <version>". The first line,
   `<!-- title: Periscope 0.2.0: ... -->`, is the release's title. The workflow refuses to run if the notes don't
   mention the new version, and it adds "What changed since <previous tag>" (the commit list) by itself.

3. **Open a pull request** with those changes. Wait for CI to pass (Engine tests, Engine on Python 3.10, LoRA
   tests, App tests), then merge.

   A pull request that changes how the downloads are built (`app/package.json`, the icons in `app/build`, the graph
   helper in `engine/native`, `release.yml` and so on) also starts a **trial build** of the Release workflow. It builds
   and checks the Mac DMG and the Windows files the same way a release does, and publishes nothing. Its files are under
   **Actions** > the run > **Artifacts**, so you can try them before you tag. To start one by hand: **Actions** >
   **Release** > **Run workflow**, pick the branch, and leave the tag empty.

4. **Tag the merged commit and push the tag:**

   ```bash
   git checkout main
   git pull
   git tag v0.2.0
   git push origin v0.2.0
   ```

5. **The Release workflow runs** (`.github/workflows/release.yml`; watch it under **Actions** > **Release**):
   - **Check the version:** stops with a clear message if the tag isn't `v` + the version in `app/package.json`, if
     `app/package-lock.json` has another version, or if the notes don't mention it.
   - **Mac** (macos-15, Apple Silicon): `npm ci`, then `npm run dist:mac`, which compiles the graph helper, freezes the
     engine with PyInstaller and builds the DMG. It then checks that the app is ad-hoc signed and starts the bundled
     engine once to see it answer; that the helper is an arm64 program for macOS 12 and later that needs only what every
     Mac has; and that the app copied out of the DMG opens a small model through it and converts one.
   - **Windows** (windows-latest): the graph helper, the zip, then the installer. If only the installer fails, the
     release still goes out without the installer, and the run shows a warning with the end of the installer's log. It
     then unpacks the zip, installs what the app installs on first launch, and opens and converts a small model with the
     zip's engine.
   - **Publish:** creates the release for the tag with the notes and attaches the files. A release that already
     exists for the tag is deleted first, so running it again is safe.

6. **Find the files** on the release page: <https://github.com/gnubyte/periscope/releases> (for example
   `.../releases/tag/v0.2.0`). Each run also keeps them under **Actions** > the run > **Artifacts**
   (`Periscope-mac-v0.2.0` and `Periscope-windows-v0.2.0`), which is handy for trying a build before you share it.

### When a release fails

- **See why:** open the failed run. Each failed job ends with a "Show why it failed" step that puts the end of the
  failing output on the run's page as an error. If the job was cancelled or ran out of time, it is a warning
  instead. The long steps have their own time limits, so a step that hangs still gets this.
- **Nothing to change in the code** (a download failed, the runner hiccuped): click **Re-run failed jobs** on the
  run, or go to **Actions** > **Release** > **Run workflow** and type the tag (for example `v0.2.0`). Untick
  **Publish** there to build the files without publishing them.
- **The code needs a fix:** merge the fix, then either
  - release a new patch version (`0.2.1`: steps 1 to 4 again). Do this if anyone may already have downloaded the
    release; or
  - if the release never went out, move the tag to the fixed commit, which starts the workflow again:

    ```bash
    git checkout main && git pull
    git tag -f v0.2.0
    git push -f origin v0.2.0
    ```

- **The Mac build fails while signing:** the app is ad-hoc signed (`"identity": "-"` under `build.mac` in
  `app/package.json`). As a fallback, set it to `null` to build an unsigned app like 0.1.x. Then also delete the two
  signature checks in release.yml's "Check the app and its engine" step (`codesign --verify` and the
  `Signature=adhoc` check), or that step fails. macOS may then call the downloaded app "damaged" instead of offering
  **Open Anyway**; the `xattr` command in the notes still opens it, so put it first in the notes.

## By hand on a Mac

Use this if GitHub Actions is down or out of minutes. You need an Apple Silicon Mac with:

- Python 3.12 (`python3 --version`; from python.org or Homebrew),
- Xcode's command line tools (`xcode-select --install`), for the graph helper. CMake is fetched if you have none,
- Node 22 (`node --version`),
- the GitHub CLI, signed in (`gh auth login`), and push access to the repository.

1. **Get the release commit** (after steps 1 to 3 above: version set, notes written, merged):

   ```bash
   git clone https://github.com/gnubyte/periscope.git
   cd periscope
   git checkout main
   ```

2. **Build the Mac app.** The first build creates `engine/.venv`, installs PyTorch and PyInstaller into it and compiles
   the graph helper, which takes a while.

   The app must be ad-hoc signed, which puts no name in it. If your Mac has a signing certificate of your own (Xcode
   makes one, for example), electron-builder may sign with it instead, and your name and team ID would end up in
   the download. So build with an empty keychain, which has no certificates in it, and delete it afterwards:

   ```bash
   cd app
   npm ci
   security create-keychain -p periscope /tmp/periscope-empty.keychain
   CSC_KEYCHAIN=/tmp/periscope-empty.keychain npm run dist:mac
   security delete-keychain /tmp/periscope-empty.keychain
   ```

   The DMG lands in `app/dist/Periscope-0.2.0-arm64.dmg`, and the app itself in `app/dist/mac-arm64/Periscope.app`.
   Check it, and open it once:

   ```bash
   codesign --verify --deep --strict --verbose=2 dist/mac-arm64/Periscope.app
   codesign -dv dist/mac-arm64/Periscope.app 2>&1 | grep -E '^(Signature|TeamIdentifier|Authority)'
   open dist/mac-arm64/Periscope.app
   ```

   The second command must print `Signature=adhoc` and `TeamIdentifier=not set`, and no `Authority=` line. If it
   shows your name or a team ID, don't publish that build.

   Then let the DMG open a small model:

   ```bash
   python3 scripts/check-engine.py dist/Periscope-0.2.0-arm64.dmg
   ```

3. **Build the Windows zip.** Its graph helper, `periscope-graph.exe`, can only be compiled on Windows: a zip built on a Mac
   would be without it, so the build stops there until you put one in `engine/native/build`. (The installer needs Windows
   altogether.) Two ways to get it:

   - **A Windows PC** with git, CMake and Visual Studio 2022: run `python engine/native/build.py` there in the same commit.
     (Or build the zip itself there: after that, `npm ci` and `npm run dist:win:zip` in `app`.)
   - **An earlier Windows zip**, of the last release or of a trial build: take
     `resources/engine-src/native/build/periscope-graph.exe` out of it, but only if the helper hasn't changed since. It
     hasn't if this prints nothing (with that release's tag or that build's commit in place of `v0.1.1`):

     ```bash
     git diff --stat v0.1.1 HEAD -- engine/native
     ```

   Then, with the helper in `engine/native/build` (and `llama-convert` next to it: `python engine/native/build.py` on any
   computer makes it):

   ```bash
   npm run dist:win:zip
   ```

   It lands in `app/dist/Periscope-0.2.0-win.zip`. On a Windows PC with Python and `engine/requirements.txt` installed,
   `python app/scripts/check-engine.py` with that zip shows whether it works.

4. **Tag and publish** (from the repository's root folder):

   ```bash
   cd ..
   git tag v0.2.0
   git push origin v0.2.0

   grep -v '^ *<!--.*--> *$' .github/release_notes.md > /tmp/notes.md   # leave out the title and placeholder lines
   sed -i '' '/win-setup\.exe/d' /tmp/notes.md        # no installer in a release built by hand
   printf '\n## What changed since %s\n\n' v0.1.1 >> /tmp/notes.md
   git log --no-merges --no-decorate --pretty='- %h %s' v0.1.1..v0.2.0 >> /tmp/notes.md

   gh release create v0.2.0 \
     --title "Periscope 0.2.0: teach your own models" \
     --notes-file /tmp/notes.md \
     app/dist/Periscope-0.2.0-arm64.dmg \
     app/dist/Periscope-0.2.0-win.zip
   ```

   Use the previous release's tag in place of `v0.1.1`, and your release's title.

If Actions is working when you push the tag, the Release workflow also starts and replaces this release with its own
build when it finishes. That's fine. To keep yours, cancel the run under **Actions** > **Release**.

To replace the files of a release that already exists, add `--clobber`:

```bash
gh release upload v0.2.0 app/dist/Periscope-0.2.0-arm64.dmg --clobber
```
