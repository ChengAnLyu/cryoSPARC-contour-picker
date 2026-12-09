# SARU Picker 3.0.1 for Windows

For the current four-profile edition, close SARU Picker and run
**SARU-Picker-Setup-3.0.1-win64.exe** using the existing 3.0 installation folder.
Installed private models, the appearance profile and saved settings are retained.
Empty, point or straight-line manual contours now leave picking enabled for the
next stroke. The trained models and detector settings are unchanged.
See [current installation instructions](packaging/cryolo/README.md).

The following sections document the separate historical SAM-only edition.

## SARU Picker 2.9.0 for Windows

Install **SARU-Picker-Setup-2.9.0-win64.exe**, then open **SARU Picker** from the Start menu or desktop shortcut. This x64 CPU edition includes Python, its libraries, and the original SAM ViT-B checkpoint. No separate Python or model setup is needed. It upgrades the existing SARU Picker installation.

When the download includes a custom icon, first **extract the whole ZIP** so
`app-icon.png` and `app-icon.ico` are beside setup. The installer applies them
to the installed application, its EXE and its shortcuts. The setup EXE itself
uses the public geometric icon. Setup also works without the optional sidecars,
using that fallback for the installed app.

## Version 2.9.0: 160 examples and less repeated computation

The private appearance profile uses all 160 examples, including the newly confirmed large capsid picks in examples 121–160 and the same 43 confirmed blank images. Keep `capsid-profile.json` beside setup and choose **Advanced → Detection profile → capsid-learned**. The private guide identifies the exact profile and records its measured coverage, unwanted detections and runtime comparison.

The learned detector still scores the full screen selection and uses one SAM image encoding with at most 24 prompts. Prompt-point, surrounding-texture and mask-overlap calculations now operate on the relevant local regions instead of repeatedly traversing the full image. This preserves their mathematical results and avoids adding SAM passes. It does not make the search exhaustive or validate the exact biological boundary of every contour. The floating panel, manual mode, click pacing, navigation, carbon checks, minimum automatic area of 3,500 screen pixels, default capsid heuristic and SAM checkpoint retain their existing behavior.

## Version 2.8.0: training with confirmed blank examples

The private download combines examples 1–120 to update the learned appearance profile. Large-capsid markings are confirmed positives; the 43 confirmed blank images provide explicit negative supervision, including their carbon edges, debris and other unwanted structures. Other unmarked areas remain unknown. Keep `capsid-profile.json` beside setup during installation and choose **Advanced → Detection profile → capsid-learned**. The private guide contains the measured comparison and model identity.

The learned detector adds tight prompts around strongly scored cores that were previously merged with surrounding support. It also checks final contour size before overlap suppression, so an undersized fragment cannot hide a usable larger contour. This update preserves manual picking, the floating panel, repeated semi-auto selection, auto navigation, speed settings, carbon checks and the 3,500-screen-pixel minimum automatic contour area. The default `capsid` heuristic and the SAM checkpoint are unchanged. A negative training example means no wanted large-capsid picks in that image; it need not be visually empty.

## Version 2.7.2: repeated semi-auto selections

After each completed contour, the application hides other proposals whose grid positions are already covered by actual picks. Remaining proposals are checked independently, so two unpicked regions cannot suppress one another. If a selected contour has no new sites, the status explains why; the next valid contour remains selectable. When all selectable contours are finished, use **Next micrograph** or **Detect** as the status indicates. This update preserves the original manual interaction, pick spacing and speed, large-only automatic size filter and model weights.

The log now records raw grid sites, sites blocked by earlier picks, eligible sites and sent picks. These counts help distinguish a covered contour from a picking failure. The release checks include eight fresh selections and an intentionally covered selection after the fifth, using real Windows Tk surfaces and an in-memory target. The supplied panel screenshot alone does not establish the cause on the user's original micrograph.

## Version 2.7.1: skip small automatic capsids

Both automatic capsid profiles now discard connected regions smaller than **3,500 screen pixels** after contour refinement. Set **Advanced → Minimum capsid area (screen px²)** to adjust the cutoff; **0** disables this additional limit. This is screenshot area, so changing cryoSPARC zoom changes the apparent size. Cropping the selected screen rectangle does not change the absolute cutoff, although existing relative-area limits still apply. Manual drawing and explicit Box prompts remain available for intentional small targets. Blank results cause no picks; continuous auto then follows the existing next-micrograph behavior. The 80-example appearance weights and SAM checkpoint are unchanged.

## Version 2.7.0 update

The private download includes an updated appearance profile trained with examples 1–80. Keep `capsid-profile.json` beside setup while installing, then select **Advanced → Detection profile → capsid-learned**. Large-capsid detection and contour boundaries take priority in model selection. The learned prompt step also derives compact regions when attached support would otherwise prevent a capsid from receiving a SAM query. Manual mode, panel layout, picking speed and micrograph navigation retain their existing behavior. See the private release guide for measured results and remaining recognition limitations.

## Version 2.6.1 update

Both capsid detection modes add a shared carbon-boundary check. It uses a candidate’s relationship to a much longer image boundary instead of rejecting all straight sides or all material on one side of a line. The existing learned profile, manual interaction, compact panel and picking controls are retained.

## Version 2.6 update

Semi-auto contour presentations now use a fresh temporary annotation window after each completed selection. The persistent panel and original manual behavior remain. An optional `capsid-profile.json` supplied beside Setup is installed next to the SAM checkpoint and makes the experimental learned capsid appearance profile available through **Advanced → Detection profile → capsid-learned**. Extract the entire ZIP and retain that file and both custom-icon files beside Setup during installation. See [the capsid profile guide](CAPSID_PROFILE.md).

## Work directly over cryoSPARC

The normal application is the original compact floating control panel. cryoSPARC keeps its own layout and remains the live image viewer. The panel stays visible during drawing, detection and picking, and sizes itself to fit its controls and Windows text scaling. The terminate button has a reserved footer. Version 2.6 preserves the original manual gesture and spacing while retaining shared faster click pacing across all modes. A new manual stroke clears the previous outline before its new trace appears, with the panel retained.

| Mode | Screen interaction |
| --- | --- |
| manual | Uncheck Disable Picking, hold left mouse to trace a red contour, then release to fill it with picks. No ROI or model step. |
| semi-auto | Select screen area, Detect, then click and release inside one intended green contour to fill only that contour. Box prompt supports guided selection. Next micrograph sends Down, waits for a new stable image, and detects fresh contours without picking them. |
| auto | Select screen area, optionally Detect first, enable picking, and Start auto. It fills every contour, sends Down, waits for a new stable image, detects, and repeats. Limit (0=all) defaults to continuous operation. |

**Next micrograph** replaces Next alternative and works even with **Disable Picking** checked, so navigation and detection can be used for review. The selected screen area is retained. A new image receives a fresh set of contours and pick history.

In auto mode, **Limit (0=all)** accepts 0–1000. Zero continues until stopped or until another micrograph cannot be verified; a positive number includes the current image and images with no detections. Empty images are skipped. **Load (s)** is the maximum time to wait for a changed, stable image, default 10 seconds; the app continues sooner when loading completes. A navigation attempt sends Down once. An unchanged/end-of-list view, a recently repeated image, a loading timeout, or loss of target focus stops the cycle.

Manual, semi-auto and auto share a **0.01-second default click delay**. Set **0.00** for no added inter-click delay, or increase the value if the browser misses picks. Open settings using **Advanced…** in model modes, **F9** while the SARU panel has focus, or a right-click on the panel followed by **Picking speed…**. The manual panel layout stays compact.

Zero delay still yields between clicks, and per-click cancellation, focus/position checks and the mouse fail-safe remain active. Actual accepted-pick throughput depends on Windows and cryoSPARC; this setting does not speed up model inference or image loading. See [version 2.5 validation scope](VALIDATION.md#version-250-shared-picking-speed-and-manual-outline-cleanup). The earlier 2.4 synthetic timing results are retained as historical evidence.

Escape stops and disables picking. Space pauses/resumes an active auto run; F8 is an additional pause key. Keep cryoSPARC on the primary monitor and keep its micrograph zoom and position fixed during recognition and playback.

The earlier 2.0 default snapshot editor is now optional, available with --review. Screenshots are internal model input; manual mode takes no screenshots. Keep the control panel outside the selected model screen area. It remains visible throughout detection and picking.

## Installed data

The build verifies and includes sam_vit_b_01ec64.pth, 375,042,383 bytes, SHA-256:

`ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912`

The app finds this checkpoint independently of its working directory. Logs use %LOCALAPPDATA%\SARU_Picker. Installation is per user, with an uninstaller registered in Windows Settings. This test edition is unsigned.

## Build and verification

The build is defined by packaging/build.ps1 and .github/workflows/build-windows.yml. It downloads verified model weights from Meta's published URL, keeps those large weights out of Git, and collects dependency notices.

Before packaging, it runs source regressions and native Windows UI checks. The executable and installed copy then run image-processing, native torchvision, compact-panel, transparent-overlay, input-surface, and synthetic SAM inference checks. A successful run uploads the installer, checksums and reports as an Actions artifact.

Native UI checks create their own synthetic target window. They verify that annotation pixels are mouse-transparent, that the ROI input catcher receives interior selection, and that hiding the surfaces restores the target. Repeated semi-auto selections use real Tk canvas events and the background worker with an in-memory target; delayed pick markers are introduced before selection two. Navigation fixtures exercise the detect/pick/Down cycle and semi-auto navigation while picking is disabled. The tests also verify the small and large native icon handles. They send no operating-system input to cryoSPARC and do not test biological accuracy.

The installer uses a normal application folder so its model does not need to be unpacked each launch. It is built on Windows because [PyInstaller distributions are platform-specific](https://pyinstaller.org/en/stable/operating-mode.html).

The default **capsid** setting retains the earlier texture-based interior filter. The optional **capsid-learned** setting requires its installed sidecar and enables the experimental appearance model. Its development results include both recovered targets and missed or unwanted regions, so inspect it in semi-auto mode first. Both paths use polygon fitting after selecting image-supported regions. Faint targets, fragments and ambiguous material still need review, and the learned scores are not calibrated capsid probabilities. The fitted polygon mask drives both outline display and picking. Advanced settings retain a generic SAM profile for comparison. Both screen model modes use the manual spacing convention per contour and avoid crowding earlier picks. Live capture, hotkeys and click alignment must also be checked on the user's workstation.

The repairs introduced in version 2.3 remain: completed picks are recorded before restoring the next selectable contour, and their marker neighborhoods are excluded from scene-change checks. Completed worker callbacks are released on the GUI thread, polling remains alive after recoverable errors, and timers are cancelled during shutdown. Terminate requests cancellation immediately; if a native model calculation is still running, the panel shows a stopping message until it can close safely. Custom artwork is used for the installed application, shortcuts and uninstall entry.

For an unexpected exit, preserve `%LOCALAPPDATA%\SARU_Picker\saru_picker.log`, `startup.log` and `native_fault.log` before relaunching repeatedly. The last file can record native exceptions that an ordinary Python error handler cannot catch; it is normally empty.

See [the main guide](README.md) for operation and [maintainer instructions](packaging/README.md) for building.
