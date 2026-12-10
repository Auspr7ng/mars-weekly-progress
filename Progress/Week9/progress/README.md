# December 10 report with embedded videos

[Open the PowerPoint](Weekly_Progress_2026-12-10_Sim2Real_Arms_with_Videos.pptx).
It has seven editable slides. Click the video on slide 3 for the Xbox arm/hand
bench clip, and the video on slide 7 for the suspended rollout clip. Both
videos are embedded as H.264 MP4; they do not depend on a local file path during
playback.

## Sources and limits

- `media/IMG_0779_arm_control.mp4` is converted from the user-provided
  `IMG_0779.mov` (61 seconds). It shows an Xbox arm/hand bench test; it does not
  validate walking with continuously changing arm poses.
- `media/IMG_0790_rollout.mp4` is converted from the December 10 Photos export
  `IMG_0790.MOV` (12 seconds). The camera moves, so the clip alone cannot measure
  robot translation or foot contact.
- The still image in `../docs/xbox_controller_button_map_report_2026-12-10.png`
  is the user-provided hand-control map. The R26 simulation preview comes from
  `../../Week7/results/videos/r26_round4_checkpoint600_selected_preview_1.jpg`.
- The rollout figures on slide 7 are from the guarded 30-second Jetson log
  `r26_run_1796926753468848185.jsonl`: 12.24 seconds of forward input and a
  172-tick maximum right-knee goal-to-encoder lag. The robot was suspended;
  these numbers do not establish ground walking.

The original `IMG_0790.MOV` stays local to avoid duplicating the converted
video in Git. The two MP4 files and poster images under `media/` are the inputs
required to rebuild the deck.

## Rebuild

From this directory:

```bash
npm install
npm run build
```

The build uses `pptxgenjs` 4.0.1 and writes
`Weekly_Progress_2026-12-10_Sim2Real_Arms_with_Videos.pptx`. The slides contain
editable text and shapes. The video files are embedded, and their posters remain
visible in viewers that do not render video objects.
