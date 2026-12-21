# Releasing Periscope

A release is a GitHub release named after a version tag (`v0.2.0`) with three files:

| File | Built on | What it is |
|---|---|---|
| `Periscope-<version>-arm64.dmg` | macOS, Apple Silicon | The Mac app with the engine frozen by PyInstaller. Ad-hoc signed, not notarized. |
| `Periscope-<version>-win.zip` | Windows (or a Mac) | The Windows app. The engine ships as Python source and sets itself up on first launch. |
| `Periscope-<version>-win-setup.exe` | Windows | The same as the zip, as an installer. Left out if it doesn't build. |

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

   A pull request that changes how the downloads are built (`app/package.json`, the icons in `app/build`,
   `release.yml` and so on) also starts a **trial build** of the Release workflow. It builds and checks the Mac DMG
   and the Windows files the same way a release does, and publishes nothing. Its files are under **Actions** > the
   run > **Artifacts**, so you can try them before you tag. To start one by hand: **Actions** > **Release** > **Run
   workflow**, pick the branch, and leave the tag empty.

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
   - **Mac** (macos-15, Apple Silicon): `npm ci`, then `npm run dist:mac`, which freezes the engine with PyInstaller
     and builds the DMG. It then checks that the app is ad-hoc signed and starts the bundled engine once to see it
     answer.
   - **Windows** (windows-latest): the zip, then the installer. If only the installer fails, the release still goes
     out without the installer, and the run shows a warning with the end of the installer's log.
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
- Node 22 (`node --version`),
- the GitHub CLI, signed in (`gh auth login`), and push access to the repository.

1. **Get the release commit** (after steps 1 to 3 above: version set, notes written, merged):

   ```bash
   git clone https://github.com/gnubyte/periscope.git
   cd periscope
   git checkout main
   ```

2. **Build the Mac app.** The first build creates `engine/.venv` and installs PyTorch and PyInstaller into it, which
   takes a while.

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

3. **Build the Windows zip** (this works on a Mac; the installer needs Windows):

   ```bash
   npm run dist:win:zip
   ```

   It lands in `app/dist/Periscope-0.2.0-win.zip`.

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
