const PptxGenJS = require('pptxgenjs');
const path = require('node:path');
const fs = require('node:fs');

const root = path.resolve(__dirname, '../../..');
const out = path.join(root, 'Progress/Week9/progress/Weekly_Progress_2026-12-10_Sim2Real_Arms_with_Videos.pptx');
const controller = path.join(root, 'Progress/Week9/docs/xbox_controller_button_map_report_2026-12-10.png');
const sim = path.join(root, 'Progress/Week7/results/videos/r26_round4_checkpoint600_selected_preview_1.jpg');
const media = path.join(root, 'Progress/Week9/progress/media');
const armVideo = path.join(media, 'IMG_0779_arm_control.mp4');
const armPoster = path.join(media, 'IMG_0779_arm_poster.jpg');
const rolloutVideo = path.join(media, 'IMG_0790_rollout.mp4');
const rolloutPoster = path.join(media, 'IMG_0790_rollout_poster.jpg');
const cover = (file) => 'data:image/jpeg;base64,' + fs.readFileSync(file).toString('base64');

const pptx = new PptxGenJS();
pptx.layout = 'LAYOUT_WIDE';
pptx.author = 'Yuchao Shen';
pptx.subject = 'MARS two-week progress, Xbox arm control and R26 sim-to-real';
pptx.title = 'MARS Two-Week Progress — Sim2Real and Arm Control';
pptx.lang = 'en-US';
pptx.theme = { headFontFace: 'Arial', bodyFontFace: 'Arial', lang: 'en-US' };
const C = { black: '111111', blue: '31708F', white: 'FFFFFF', border: '000000', gray: '555555' };
const W = 13.333, H = 7.5;

function text(slide, str, x, y, w, h, size = 18, opts = {}) {
  slide.addText(str, {
    x, y, w, h, fontFace: 'Arial', fontSize: size, color: opts.color || C.black,
    bold: !!opts.bold, margin: 0, breakLine: false, valign: 'mid',
    fit: 'shrink', ...opts,
  });
}
function base(title, number) {
  const slide = pptx.addSlide();
  slide.background = { color: C.white };
  text(slide, title, .55, .38, 12.0, .6, 30, { bold: true });
  text(slide, 'MARS · December 10, 2026', .55, 7.16, 5, .22, 10.5, { color: C.blue });
  text(slide, String(number), 12.45, 7.16, .35, .22, 10.5, { color: C.gray, align: 'right' });
  return slide;
}
function table(slide, headers, rows) {
  const xs = [.56, 3.12, 7.45], widths = [2.34, 4.0, 5.31];
  headers.forEach((v, j) => text(slide, v, xs[j], 1.77, widths[j], .32, 16.5, { bold: true }));
  rows.forEach((row, i) => {
    const y = 2.2 + i * .79;
    slide.addShape(pptx.ShapeType.rect, {
      x: .52, y, w: 12.24, h: .74,
      fill: { color: C.white }, line: { color: C.border, width: .7 },
    });
    row.forEach((v, j) => text(slide, v, xs[j], y + .09, widths[j], .56, j === 0 ? 15.5 : 15.0, { bold: j === 0 }));
  });
}

{
  const s = pptx.addSlide();
  s.background = { color: C.white };
  text(s, 'MARS · Two-week update', .65, .75, 11.6, .75, 38, { bold: true });
  text(s, 'Arm control · R26 · sim-to-real', .65, 1.8, 11.6, .55, 26);
  text(s, 'Late November – December 10, 2026', .65, 2.76, 10, .4, 20, { color: C.gray });
  text(s, 'Yuchao Shen', .65, 5.86, 6, .35, 19);
  text(s, 'Sunday A1  |  simulation + Jetson bench tests', .65, 6.43, 9.5, .29, 13, { color: C.blue });
  s.addNotes('Scope: Week 7 R26 simulation evidence, Week 8 Xbox hand tests, and December 10 guarded hardware rollout. The next-policy observation design is proposed and not yet trained.');
}

{
  const s = base('Two weeks: control → training → rollout', 2);
  s.addImage({ path: controller, x: .52, y: 1.3, w: 7.0, h: 4.67 });
  text(s, 'HANDS', 8.0, 1.50, 4, .35, 17, { color: C.blue, bold: true });
  text(s, 'Xbox left / right / both hands verified', 8.0, 1.90, 4.55, .65, 21, { bold: true });
  text(s, 'R26', 8.0, 3.15, 4, .35, 17, { color: C.blue, bold: true });
  text(s, 'Higher lift + speed + held arm poses', 8.0, 3.55, 4.55, .75, 21, { bold: true });
  text(s, 'HARDWARE', 8.0, 4.80, 4, .35, 17, { color: C.blue, bold: true });
  text(s, 'Forward command; no proven walking', 8.0, 5.20, 4.55, .75, 21, { bold: true });
  s.addNotes('Xbox hand control and walking policy are separate. Left/right/both hand open/close was observed on the suspended robot. R26 trained for higher foot lift, faster commanded forward walking, and held arm poses. Guarded rollout had forward input but no measured world displacement.');
}

{
  const s = base('Arm / hand control: Xbox bench video', 3);
  s.addImage({ path: armPoster, x: 8.25, y: 1.20, w: 3.25, h: 5.78 });
  s.addMedia({ type: 'video', path: armVideo, cover: cover(armPoster), x: 8.25, y: 1.20, w: 3.25, h: 5.78 });
  text(s, '61 s', .65, 1.52, 5, .95, 47, { color: C.blue, bold: true });
  text(s, 'Click the video to play', .65, 2.55, 6.7, .55, 22, { bold: true });
  text(s, 'Xbox-controlled arm / hand bench test', .65, 3.56, 6.8, .85, 23);
  text(s, 'Arm-pose policy validation remains separate', .65, 5.12, 6.7, .72, 19, { color: C.gray });
  s.addNotes('Embedded video: IMG_0779.mov, approximately 61 seconds, converted to H.264 MP4 for PowerPoint compatibility. This is the user-supplied arm/hand control clip. It should not be interpreted as validation of walking with continuously moving arms.');
}

{
  const s = base('R26 training: promising in simulation', 4);
  s.addImage({ path: sim, x: .55, y: 1.45, w: 7.2, h: 4.05 });
  text(s, 'R4 checkpoint 600', 8.15, 1.56, 4.5, .45, 23, { bold: true });
  text(s, '84 / 84', 8.15, 2.48, 4.5, .85, 45, { color: C.blue, bold: true });
  text(s, 'matched 20 s sim trials', 8.15, 3.35, 4.5, .4, 18.5);
  text(s, '510 inputs · 12 leg targets\n10 arm joints held at reference', 8.15, 4.28, 4.5, 1.0, 19.5);
  text(s, 'Simulation ≠ hardware validation', .55, 6.26, 11.8, .45, 20, { color: C.blue, bold: true });
  s.addNotes('R26 Round 4 checkpoint 600 passed 84/84 matched 20-second simulation trials. Selected Home fast simulation achieved 0.1814 m/s for a 0.20 m/s requested command. Seven fixed held arm poses passed matched matrices; continuous arm motion untested. Source: Progress/Week7/progress/README.md and actor_contract.json.');
}

{
  const s = base('Current R26: simulation vs Jetson', 5);
  text(s, '510 actor inputs = 5 frames × (92 core + 10 arm references)', .56, 1.13, 12.2, .4, 20, { color: C.blue, bold: true });
  table(s, ['Per frame', 'Simulation training', 'Real rollout'], [
    ['Body velocity (3)', 'True simulated body speed', 'Guarded run: fixed zero; earlier mode: joystick command'],
    ['IMU + heading (8)', 'True angular rate, gravity, heading error', 'LSM6 gyro / gravity + integrated yaw'],
    ['Joint state (54)', '27 true joint q + dq', '22 encoder joints + 5 fixed head/finger defaults'],
    ['Walk command (3)', 'Desired velocity / turn', 'Xbox LEFT stick → filtered command'],
    ['History + arms (34)', 'Previous action, phase, 10 held arm refs', 'Software history; arm refs held at Home in rollout'],
  ]);
  text(s, 'Requested walking speed is not measured body speed.', .56, 6.52, 12.0, .4, 19, { color: C.blue, bold: true });
  s.addNotes('Current actor observation is 510 inputs: five term-major frames of 3 angular velocity, 3 projected gravity, 3 command, 27 positions, 27 velocities, 22 previous raw actions, 2 phase, 2 heading error, 3 body linear velocity and 10 arm references. The guarded real run supplied fixed zero for body velocity. Earlier command mode substituted joystick command for speed. Neither measures real body speed. Four finger-slide and one head observation channel are fixed defaults on the real runner.');
}

{
  const s = base('Next training: only real-available actor inputs', 6);
  text(s, 'LEFT stick → walk     RIGHT stick → arm height / spread → 10 refs (planned)', .56, 1.13, 12.2, .4, 19, { color: C.blue, bold: true });
  table(s, ['Input group', 'Proposed simulation actor', 'Corresponding real source'], [
    ['Speed + 5 unmeasured', 'Remove from actor observation', 'No new sensor needed'],
    ['IMU + heading (8)', 'Train with noise, bias and delay', 'Existing LSM6 gyro / gravity / relative yaw'],
    ['22 joint q + dq (44)', 'Quantize and delay as encoders do', 'Existing 22 motor encoders'],
    ['Xbox walk command (3)', 'Use identical deadzone / slew mapping', 'LEFT stick → desired velocity / turn'],
    ['History + arm refs (34)', 'Train arm pose changes, not just fixed holds', 'Planned RIGHT stick → 10 refs; software action / phase'],
  ]);
  text(s, 'Proposed: 5 × 89 = 445 inputs. Sim truth may guide rewards, not the actor.', .56, 6.52, 12.0, .4, 18, { color: C.blue, bold: true });
  s.addNotes('Proposed vNext, not yet trained. Remove body linear velocity and ten q/dq channels for the four finger slides and head rotation. Retain existing LSM6 angular velocity, gravity and relative yaw; 22 encoder q/dq; left-stick walk command; previous action, phase and ten arm references. Right stick height/spread requests must map through the same joint-reference function in sim and Jetson. No new hardware sensor. Before training, verify observation parity, Home, IMU frame, 50 Hz timing and servo dynamics from existing logs.');
}

{
  const s = base('Hardware rollout: video replaces still frame', 7);
  s.addImage({ path: rolloutPoster, x: .74, y: 1.25, w: 3.14, h: 5.58 });
  s.addMedia({ type: 'video', path: rolloutVideo, cover: cover(rolloutPoster), x: .74, y: 1.25, w: 3.14, h: 5.58 });
  text(s, '12.24 s', 5.02, 1.48, 6.0, .62, 36, { color: C.blue, bold: true });
  text(s, 'forward input in the 30 s test', 5.02, 2.10, 6.5, .35, 18.5);
  text(s, '172 ticks', 5.02, 3.11, 6.0, .62, 36, { color: C.blue, bold: true });
  text(s, 'maximum right-knee goal lag', 5.02, 3.73, 6.5, .35, 18.5);
  text(s, 'No travel measured', 5.02, 4.80, 6.9, .65, 28, { bold: true });
  text(s, 'Click the 12 s video to play', 5.02, 5.61, 6.9, .35, 18, { color: C.gray });
  s.addNotes('Embedded video replaces the earlier static photo: IMG_0790.MOV, 11.73 seconds, exported from Mac Photos and converted to H.264 MP4. The camera pans, so the clip does not establish world translation or support force. The 30-second guarded run logged 12.24 seconds of forward input, 1,495 policy cycles and maximum right-knee goal-to-encoder lag of 172 ticks. Model-based left-sole lift relative to torso was approximately 1.2 cm, not directly measured by video. All 22 motor torques were confirmed off afterward.');
}

pptx.writeFile({ fileName: out }).catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
