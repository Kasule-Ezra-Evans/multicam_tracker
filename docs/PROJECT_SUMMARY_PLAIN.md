# The Multi-Camera Tracker: What We Did, in Plain Words

*Covers the work from 12 to 16 November 2026. Technical terms appear in brackets for readers who want them; you can skip them and still follow the story.*

---

## 1. What the system does

The system watches recordings from several security cameras and answers one question: **"Where did this person go?"** You point at someone in one camera, and it follows them through that camera and then finds them again when they appear in another camera. It runs entirely on an ordinary laptop, without sending any footage to the internet.

To do this, the system does three jobs one after the other. First, it **spots people** in every video frame and draws a box around each one (this is called *detection*). Second, it **follows each box from frame to frame** inside one camera, so that a person walking across the screen keeps the same label (*tracking*). Third, and hardest, it **recognises the same person in a different camera**, where the angle, lighting and size are all different (*re-identification*, or *Re-ID*). For this third job the system turns each picture of a person into a list of numbers that describes their appearance, like a fingerprint made from their clothes, build and colours (*an embedding*). Two pictures whose number lists are close together are probably the same person (*a small distance*); far apart means probably different people.

Most of the effort in this project went into that third job, because that is where the system made its worst mistakes.

---

## 2. Where we started

When we began, a man selected in one camera ended up with his label on a woman a few minutes later. When we measured what was going on, the picture was clear: almost 14,000 pieces of people's paths had been squeezed into only 104 "people", and one of those "people" was built from 330 pieces. In other words, the system was gluing strangers together. Half of its decisions were close to a coin toss.

We found five causes. It was using the smallest and weakest recognition model available. It threw away the original picture of the selected person after a few matches, so one wrong match let a stranger's appearance creep in, which then attracted more strangers (we called this *snowballing*). It made decisions after seeing someone for barely half a second. It never said "I'm not sure". And it used one fixed cut-off for "same person" for every model, even though each model measures distance on its own scale.

---

## 3. Step 1: making the basics reliable

**A better eye.** We tested nine versions of the person-spotting model on 140 frames. The old one was accurate about what it found but **missed almost half of the people**, and every missed person breaks a path, which is exactly where labels get swapped. The chosen model (*YOLO11m at 960 pixels*) finds about **94% of people large enough to recognise**. A useful lesson: giving the model a sharper picture mattered more than using a bigger model.

**A better recogniser.** We compared nine recognition models on our own footage. The winner was a model published by Intel (*person-reidentification-retail-0277*, "Intel 0277" below). With the old model and the old cut-off, **17% of pairs of different people were wrongly treated as the same person**; with Intel 0277 and properly measured cut-offs, none were. Each model now has its own cut-offs, measured on our footage (*calibrated thresholds*).

**Careful rules.** We added common-sense rules so the system only makes a decision when the evidence is good. It only uses clean pictures where nobody else is overlapping the person. The original picture of the selected person is never thrown away (*anchors*). Every match is now one of three levels: **strong** (confident), **possible** (shown to a human as "Is this the same person?"), or **new person**. Only strong matches are allowed to teach the system what someone looks like, so a guess can never snowball. Someone already visible in another camera at this very moment can only take a strong match, because "one person in two places at once" is the classic mistake. A red top and a blue top can never be a strong match. And the selected person's path is re-checked every second to catch the moment the tracker jumps to a neighbour in a crowd.

The cost was speed: the analysis now runs at about a third of real time, so a 35-minute, 7-camera recording takes about 1¾ hours. We accepted this because correct results come first.

---

## 4. Building an answer key (labelling)

To know whether the system is right, you need the right answers to compare against (*ground truth*, or *labels*). Nobody had those for our footage, so we made them.

The plaza recording (7 cameras over one public square) was cut into short, clean pieces where only one person is visible (*tracklets*). The app then asked a human one simple question at a time: "Are these two pieces the same person?" Over the project the user answered several thousand of these questions.

Three safeguards made the labels trustworthy. A **second look** re-asked every decision that joined two groups of people, because those are the answers that can glue two people together; this caught 8 mistakes in the first batch. A **lookalike check** compared similar-looking people across different minutes. And a **leak check** made sure nobody appearing in the training material also appears in the exam material; 75 people were removed from the exams because of this. A model that has already seen the exam people would score unfairly well.

Later we found that chaining "same" answers together (if A is B and B is C, then A is C) let one wrong click spread: one chain had joined 34 groups into a single "person". We replaced chaining with a method that picks the grouping that disagrees with the fewest answers (*correlation clustering*). Only 3% of the answers disagreed with the best grouping, so the human answers were 97% consistent. Those 3% were asked again first. The same method also told us which questions were already settled, which **cut the remaining questions from 2,006 to 487** without lowering quality.

The recording was split by time into three parts with gaps between them: **training** (material the models learn from), **validation** (used to make choices, like which training round was best), and **test** (scored only once at the end, never used for any choice). The gaps and the leak check make sure the test people are truly new to the model.

---

## 5. How we measure, in plain words

**Precision** answers "when the system says two sightings are the same person, how often is it right?" **Recall** answers "of all the real matches, how many did it find?" A careful system has high precision but may miss things; a greedy one finds a lot but makes mistakes. We value precision more, because a wrong match (two people shown as one) misleads the user, while a missed match only means the person appears under two labels.

For the recogniser on its own we use three scores. **Rank-1**: if you show it a picture, is the closest match in the collection the right person? **mAP** (*mean average precision*): are all of that person's pictures near the top of the list, not just the first one? Both go from 0 to 1, where 1 is perfect. **d′** (*d-prime*) measures how far apart "same person" and "different people" are; there is no upper limit. It is easiest to read as an error rate: at d′ = 1.5 about 23% of yes/no decisions would be wrong, at 3 about 7%, at 4 about 2%, at 5 about 0.6%.

We learned to be wary of one trap, the **winner's curse**: if you try eight options and keep the one that looks best on a small validation set, part of its lead is luck. One option looked 0.058 better on validation and only 0.003 better on the test. That is why the test exists and is used once.

---

## 6. Teaching the model our cameras (training rounds 1 and 2)

Intel 0277 cannot be retrained (it is published for use only), so we trained an open model of a similar kind (*OSNet-AIN*, about 2.2 million adjustable numbers) on our labelled people, using free graphics cards in Google Colab (*a GPU*; the laptop is 50–100 times too slow for this).

**Round 1** looked good on validation and then did **worse on the test than before training**. The model had memorised our 175 training people and forgotten much of what it knew about people in general (*overfitting* and *forgetting*). We also tried training a small extra layer on top of Intel 0277 instead. It improved picture matching slightly, but it moved one pair of strangers closer together, which made the app's safety cut-off much stricter and **cut cross-camera matches from 42 to 12**. We dropped it, and learned that a cut-off set by a single worst pair is fragile.

**Round 2** used more labelled people (263) and a technique that tells the model "learn our cameras but stay close to what you already knew" (*distillation*). This fixed the forgetting: for the first time the trained model beat its own starting point (test mAP 0.827 → 0.839). Automatically made labels, without a human, made results worse, which proved the human labelling time was worth it. Round 2 was still a little behind Intel 0277 on its own.

---

## 7. Using where and when, joining split labels, and two models together

**Where and when (camera geometry).** Because the plaza cameras overlap, we taught the system how a spot on the ground in one camera corresponds to the same spot in another (*homographies*, learned from moments when one labelled person is seen by two cameras at once). The system can then reason: "these two sightings stand on the same spot at the same moment, so they are probably one person", or "this would need someone to walk impossibly fast, so probably not". On our development material this followed people across noticeably more cameras. On the final test it was neutral, so we report it as **not proven** and leave it on as decided.

**Joining split labels after a run.** Sometimes one person ends up with two labels. After each run the system now joins two labels when they look very alike and were never seen in two places at the same moment. It is a small but safe improvement.

**Two models together (an ensemble).** Our round-2 model and Intel 0277 make *different* mistakes, so we combined them, giving each an equal say. On the plaza test people this beat Intel 0277 alone on every score (Rank-1 0.921 → 0.947, mAP 0.933 → 0.940, d′ 3.46 → 3.65). **This combination became the app's default** after it also won on a completely new site (next section).

---

## 8. The honest check on a new site

The user provided footage from a different place: two cameras that do not overlap (Old Gate 1 and Pilkington Parking). It was labelled as a **test-only** set and analysed on a separate copy of the app on port 8005 that cannot learn from it, so the model can never memorise it. The rule for what would count as a win was written down before the scores were seen.

On this new site the combined model was better on every measure: it found **6 of 9 real cross-camera crossings instead of 4**, with no wrong ones, and every label it created belonged to exactly one real person (*purity 100%*), at the same speed.

We also improved how results are shown. The exported video now shows **one camera at a time**, full screen, even when cameras overlap, with a caption like "same moment, view 2 of 3", so the person can always be followed easily.

---

## 9. Crowds: the remaining weakness

On the plaza's busiest minutes, the system still finds well under half of the cross-camera matches. The problem is appearance: in a crowd, pictures of people are partly hidden and look more alike, and the recogniser cannot tell them apart well enough.

The user decided that their own new footage stays **test-only**, and that we should train on **free public crowded datasets** instead. We used two. **WILDTRACK** (*research use*) is 7 overlapping cameras over a dense square; about 30% of its people were kept aside, never trained on, as a **crowded exam**. **MOT20** (*CC BY-NC-SA 3.0*) is four very crowded videos from a station, a stadium exit and a square at night. Both allow **non-commercial use only**, so any model trained on them carries that limit.

Getting this to run took patience. Colab's free GPU allowance ran out, and the first run was stopped by hand. Then a 6.8 GB download failed with "Bad magic number". That turned out to be a known flaw in very large zip files made on a Mac, which store file positions wrongly past 4 GB; we wrote a repair, tested it, and it worked. We moved training to **Kaggle**, another free GPU service. One small code file was missing from the first Kaggle package, which was quickly fixed. We also measured training on a CPU: about **140 hours** instead of about 1 hour on a GPU, so that option was dropped. Along the way the training script learned to show progress and to save every few minutes, so an interruption loses minutes, not hours.

**Before training, the crowded exam showed the size of the problem.** Today's default scored Rank-1 0.598, mAP 0.343, d′ 1.37 there, against d′ 5.0 on our plaza. In plain words, in a dense crowd about a quarter of its same-or-different decisions would be wrong.

**Round 3** trained on our plaza plus both crowd datasets (2,489 people, 61,413 pictures). It improved on the crowded exam (ensemble mAP 0.343 → 0.359, d′ 1.37 → 1.50), but it became slightly worse on our own plaza, and on the new site it made **two wrong cross-camera joins**. Our plaza had gone from all of the training pictures to only 37% of them, and the model drifted toward the public scenes. **Not adopted.**

**Round 3b** made every training batch half our plaza people and half crowd people (*balanced sampling*). It kept the plaza scores but gave back most of the crowd gain: it landed between round 2 and round 3. We also added a second, independent crowded exam from **MOT17** (public street videos from places none of the training data covers; 427 people). On it, all the combined models scored within about 0.01 of each other. Because the exams showed no clear win, we deliberately **did not use up the new-site test** on round 3b. **Not adopted.**

**The lesson after three rounds:** fine-tuning the same small model moves crowd scores by only a few hundredths. To make a real jump we need a **stronger kind of model**, not more of the same recipe.

---

## 10. Trying stronger models

We looked for stronger, freely available recognition models that need no training from us.

**CLIP-ReID** is a large model (*a vision transformer, about 86 million adjustable numbers*) trained on a small single-campus dataset (*Market-1501*). It did poorly on our cameras (plaza mAP about 0.65 against 0.98 for our default; crowded exam mAP 0.157). A model trained on one small campus does not carry over to our footage. **Rejected.**

**SOLIDER** (*Swin-Small, about 49 million adjustable numbers, trained on the large MSMT17 dataset; MIT licence*) is published with a score of about 0.77 mAP on its own benchmark, against roughly 0.53 for our kind of model. Converting it to the format our app uses required running the authors' code, which the user approved. The authors' code dates from 2021, so it needed four small compatibility fixes, including two places where it had a fixed number of pictures per batch built in. After the fixes, the converted model gives the same answers as the original to five decimal places at every batch size. It also needed full-precision numbers on the laptop's graphics chip (*f32*), because the chip's faster, lighter mode crashed on it.

**What SOLIDER showed.** On its own it is the best single model we have ever measured on our plaza (mAP 0.977), without ever having seen our footage. In crowds, though, it was no better than Intel 0277. Combined with Intel 0277 and our round-2 model (*a three-model ensemble*), it was at least as good as today's default on all three test sets, but the crowd gains were small: about 5 more correct answers out of 400 on WILDTRACK. It is also about 18 times slower per picture than Intel 0277. **Not adopted**, and we did not use up the new-site test on it.

**The bigger lesson.** Every model we tried, trained or ready-made, small or large, ends up at about the same level in dense crowds (d′ around 1.4, against a target of 2.0). That tells us the main problem is not how clever the recogniser is, but **the quality of the pictures it receives**: in a crowd, people are partly hidden, and their boxes are cut off or include parts of other people. The next step is therefore to improve what goes into the recogniser, and how the system combines many sightings, rather than to swap the recogniser again.

---

## 11. Where we stand, and what we are aiming for

| What it shows | Target | Now |
|---|---|---|
| Recogniser on our plaza: Rank-1 / mAP / d′ | ≥ 0.95 / ≥ 0.90 / ≥ 3.5 | **1.00 / 0.98 / 5.0** (met) |
| Recogniser in a dense crowd (WILDTRACK exam): Rank-1 / mAP / d′ | ≥ 0.75 / ≥ 0.50 / ≥ 2.0 | 0.60 / 0.34 / 1.37 |
| Whole app, new site: share of its cross-camera joins that are right | ≥ 0.98 | **1.00** (met) |
| Whole app, new site: share of real crossings it finds | ≥ 0.80 | 0.67 |
| Whole app, new site: same camera minutes apart, right / found | ≥ 0.90 / ≥ 0.70 | 0.75 / 0.50 |
| Each label is one real person (purity) | ≥ 0.98 | **1.00** (met) |

In short: **the system is now careful and honest**. When it joins two sightings it is almost always right, and it says "I'm not sure" instead of guessing. On ordinary footage it recognises people very well. Its remaining weakness is **finding people again in dense crowds and after longer gaps**, where it still misses too many matches.

**Next steps.** Work on the quality of what the recogniser sees in crowds: pick the least-hidden pictures of each person, notice when only part of a body is visible, and combine many sightings of a person more cleverly, together with the where-and-when evidence. Keep the user's four-camera footage completely unused until there is a substantial result, then use it as a fresh exam. Later, look at speed for live use.

**A note on licences.** The app's default today uses Intel 0277 (*Apache-2.0*) and our own round-2 model (*MIT*), fine-tuned on the public plaza footage from public starting weights that were pre-trained on MSMT17 (a research dataset, so use outside research needs checking). The person detector, YOLO11, is *AGPL-3.0*. Every model trained on WILDTRACK, MOT20 or MSMT17, and SOLIDER itself, is for **research and non-commercial use only** unless the dataset owners agree otherwise.

---

*The full technical record, with every number, setting and decision, is in `docs/ACCURACY_LOG.md` (Measurements 1–17).*
