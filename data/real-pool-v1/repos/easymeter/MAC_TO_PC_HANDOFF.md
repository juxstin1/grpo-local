# Mac to PC handoff

EasyMeter uses the same source on macOS and Windows. GitHub is the handoff point: every pushed commit is built and tested on both platforms, and the Windows job produces a downloadable VST3, standalone executable, and commit manifest.

## Fastest path: download the Windows build

This path does not require a Windows compiler.

1. Push the finished Mac changes to GitHub.
2. Open the repository's **Actions** tab and select **Build + Mac-to-PC Handoff**.
3. Open the successful run for the commit you want to test.
4. Download the `EasyMeter-0.2.0-Windows-handoff` artifact.
5. Extract the artifact on the PC. It contains:
   - `EasyMeter-0.2.0-Windows-VST3-unsigned.zip`
   - `EasyMeter-0.2.0-Windows-Standalone-unsigned.zip`
   - `EasyMeter-0.2.0-Windows-handoff.json`
6. Confirm that the commit in the JSON manifest is the commit you intended to test.

The artifact is retained by GitHub Actions for 14 days. It is an unsigned development build, so Windows may display a SmartScreen warning.

## Install and test on Windows

1. Close the DAW before replacing an existing plug-in.
2. Extract `EasyMeter.vst3` from the VST3 archive.
3. Copy the complete bundle to:

   ```text
   C:\Program Files\Common Files\VST3\EasyMeter.vst3
   ```

4. Reopen the DAW and rescan VST3 plug-ins if EasyMeter does not appear automatically.
5. Insert EasyMeter after an instrument, on an audio track, or on the main output.
6. Test mono, stereo, silence, clipping, anti-phase material, resizing, session restore, and WAV export.

The standalone executable can be extracted anywhere you control and run without installing the VST3.

## Build the handoff locally on a PC

Install these prerequisites:

- Git
- CMake 3.22 or later
- Visual Studio 2022 with **Desktop development with C++**
- An internet connection for the first configure, when CMake fetches JUCE 9.0.0

Then open PowerShell and run:

```powershell
git clone https://github.com/bgivenb/EasyMeter.git
Set-Location EasyMeter
.\scripts\windows-handoff.ps1
```

The script configures the Release build, compiles VST3 and Standalone, runs the processor tests, and writes the same handoff package format to:

```text
Handoff\Windows\
```

For a Debug handoff:

```powershell
.\scripts\windows-handoff.ps1 -Configuration Debug
```

## Source handoff rules

- Commit source, tests, CMake files, documentation, and assets.
- Do not copy `Build/`, `.app`, `.component`, or other Mac build products to the PC.
- Keep the version in `CMakeLists.txt` and `EASYMETER_VERSION` in the GitHub workflow aligned.
- Treat GitHub Actions artifacts as development builds. Release distribution still requires Windows Authenticode signing and host compatibility testing.
- When reporting a PC issue, include the commit from the handoff manifest, Windows version, DAW/version, plug-in format, sample rate, and reproduction steps.
