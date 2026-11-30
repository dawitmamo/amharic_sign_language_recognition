# Motion Lab: a stronger science-fair experiment

Launch the existing desktop app with the new panel:

```powershell
python ethio_sign_bridge.py --motion-lab
```

You can also click **Motion Lab** beside the five recognition modes. Closing the
panel restores the original recognition modes. While the panel is open, the
original frame-by-frame recognizers do not trigger speech. Motion Lab speech is
explicit: click **Speak accepted label** after an accepted prediction.

## First demonstration

1. Enter a participant code such as `P01` and a session code such as `S01`.
2. In **Teach**, enter a label for a custom gesture. Click **Record take**. There
   is a one-second countdown followed by a two-second capture window.
3. Record 3–5 independent takes per gesture. Enroll at least two distinct gestures;
   start with three. Use consistent framing and perform the complete movement
   within the capture window. Each successful enrollment take saves automatically.
4. Choose **Try** and perform a fresh gesture. See the predicted label, nearest
   alternatives, distance, decision margin, matching latency, and wrist path.
   Try does not save recordings or contribute to measured results.
5. Try an unfamiliar gesture. The system can abstain when the closest template is
   too far away or when two classes are too similar. Rejection is heuristic and
   will not catch every unknown gesture.

The lab recognizes user-enrolled gestures. Calling them signs of a particular
language requires validation by qualified signers. Enrollment supplies labels;
it does not discover meaning or translate a sentence.

For continuous main-camera use, click **Use this study in live camera** after enrollment. See [INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md) for that workflow and zone calibration.

## Research question

**Does temporal alignment outperform a temporal-mean template baseline on fresh
gesture recordings, especially when signing speed changes?**

The baseline averages the same 90-dimensional features over time. DTW preserves
their sequence and allows bounded timing differences. Both methods use the same
enrollment takes, test takes, absolute-distance cutoff and relative-margin cutoff.
This is a simple ablation of temporal matching, not a comparison with the legacy
Random Forest or a separately optimized baseline.

Before collecting study data, follow the participant approval and language
review steps in [SCIENCE_FAIR_PLAN.md](SCIENCE_FAIR_PLAN.md). Freeze your gesture
list, planned conditions, number of takes, and analysis before the test session.
Use a pilot study to decide settings; start a separate study for the final test.
Do not tune the system after looking at that test's results.

## Collect and report evidence

- Record all enrollment takes first. The first saved **Test** take freezes
  enrollment, including when that take fails tracking quality. A fresh test take
  must have an expected label from the enrolled vocabulary.
- Record every planned test take. Quality failures count as abstentions, not as
  removed errors. Deliberately cancelled takes are not logged; document any
  cancellations in your experiment notebook. Recording failure due to invalid
  metadata or a storage error is not a measured test.
- Reuse `P01 / S01` for same-session tests. Use `P01 / S02` for later-session
  tests. A new participant code produces an unseen-signer group. The software
  trusts the codes: it cannot verify elapsed time or participant identity.
- Collect every enrolled gesture in every planned condition. Balanced accuracy
  is unavailable for a group missing a class. Macro-F1 uses the complete frozen
  vocabulary, with zero F1 for unsupported classes.
- Click **Export measured results**. Find the timestamped folder under
  `motion_studies/reports`. It contains `REPORT.md`, `results.json`, and
  `predictions.csv`. No external service receives recordings.
- Compare DTW and mean-baseline accuracy, macro-F1, balanced accuracy, abstention
  rate, and per-class confusion matrices. JSON also includes condition and
  participant breakdowns, individual decisions, runtime versions, thresholds,
  and a SHA-256 hash of the input study. Matching latency excludes camera capture,
  MediaPipe inference, preprocessing, and speech.

New Study preserves previous files. Open saved study resumes a JSON study.
There is no delete or re-enroll action within a frozen study. Exact normalized
duplicate sequences are rejected across both splits, but the software cannot
detect a re-recording of the same source video or dishonest participant codes.

The local study contains normalized hand landmarks and user-entered codes, not
video, face landmarks, microphone audio, or original camera images. Landmark
records are still body data and are **not anonymous**. The files are not encrypted;
apply the storage and retention rules in your approved protocol. This project is
inside a OneDrive folder, so operating-system sync may copy saved study files.
To keep study data off cloud sync, run a project copy from an unsynced folder.

## How the recognizer works

1. **Consistent hand slots:** MediaPipe handedness on mirrored webcam frames maps
   anatomical Left and Right to fixed slots. Low-confidence or unlabelled hands
   remain missing instead of being guessed from detector list order.
2. **Capture quality:** require at least eight frames, 0.6 seconds, hands visible
   in at least 70% of frames, no internal all-hand tracking gap over 0.45 seconds,
   and no more than 25% of visible hand observations near the image edges.
3. **Normalization:** subtract each wrist for local handshape; divide by the
   clip's median wrist-to-middle-knuckle distance. Wrist motion retains a common
   initial anchor, including relative two-hand placement. New personal studies also include image position (`position_weight=1`) to preserve head/chest distinctions. Keep camera framing fixed. `Settings(position_weight=0)` removes global translation for a planned ablation; older studies retain that behavior. Neither setting removes rotation or reflection.
4. **Features:** per hand, 42 local coordinates + 2 trajectory coordinates + a
   presence feature = 45; two hands give 90. Short internal tracking gaps get
   interpolated coordinates but retain a missing-hand presence flag.
5. **Temporal matching:** resample to 32 time points, then use an eight-frame DTW
   band. Compare to the nearest enrollment example for each label. This is
   nearest-template learning, not neural-network training.
6. **Abstention:** accept only if distance is at most `0.45` and the relative
   separation from the runner-up is at least `0.12`. These defaults are uncalibrated
   engineering choices; neither distance nor margin is a confidence probability.

The desktop compares sequences in a worker thread so matching and reporting do
not block camera/UI updates. Studies are bounded to 64 gesture labels, 12
enrollment takes per label, 1000 stored clips, and 200 rejected test takes.

This is manually segmented, isolated-gesture recognition. It omits automatic body-relative
sign location normalization, facial grammar, continuous signing and grammatical translation.
Keeping only two-dimensional hand features also limits view robustness. Different
speed, occlusion, hand dominance, camera placement and signers require experiments;
they are not solved merely by using DTW.

## Verification and scientific claims

```powershell
python verify_project.py
```

The regression suite tests normalization, time alignment, direction sensitivity,
unknown/ambiguous rejection, hand slots, metrics, split isolation, study persistence,
failed-test accounting, and the desktop teach/try/test/export workflow. It uses
synthetic inputs and temporary files, with camera/audio/model initialization
mocked in desktop tests. Passing it is software evidence, **not recognition
accuracy on human signers**. No participant performance result is supplied with
this upgrade.

Useful methodological references:

- [Jackknife, University of Central Florida](https://cs.ucf.edu/icerc/isuelab/research/jackknife/): DTW techniques for gesture customization. This project is a simpler independent implementation, not a reproduction of Jackknife.
- [scikit-learn classification metrics](https://scikit-learn.org/stable/modules/model_evaluation.html): macro-F1 and balanced-accuracy definitions. Abstentions here are explicit false negatives for their true class.

For judges, show a fresh prediction, a rejected ambiguous take, and your held-out
results together. Explain the failures and compare against the baseline. The
strong claim is what your experiment actually measures; no feature guarantees a
competition win.
