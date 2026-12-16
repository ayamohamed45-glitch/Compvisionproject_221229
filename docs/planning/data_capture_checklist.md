# Data Capture Checklist

This is everything the portfolio needs from you in the real world: photos, video, measurements and printing. Ordered by the proposed roadmap.

## General rules for all photos and video

- Use the phone's **main (1×) camera**. Don't zoom, don't switch lenses, and turn off beauty/AI enhancement filters.
- **Keep the original files.** Upload them as they are, not through WhatsApp, which recompresses and strips the EXIF data. P10 and P11 need the EXIF.
- **Write down anything measured** (distances, diameters, sizes) in a text file next to the photos.
- Avoid faces and licence plates where you can. Where they can't be avoided (P16), I'll blur them before anything is committed.
- **Never photograph real ID cards or real exam papers.** Use the mock templates I'll generate.
- Name folders by project: `p01/`, `p03/`, and so on. I'll tell you where to upload them when we reach each project.

Items marked 🖨️ need something printed, which I'll generate as a PDF when we reach that project.

---

### P01 · Document & ID Scanner — 30–50 photos
- [ ] 10 pages photographed straight on but slightly rotated (e.g. lecture notes, a printed handout, an Arabic printed page).
- [ ] 10 photos at strong angles (30–60° tilt), from the side and from below.
- [ ] 8 photos with a **shadow** across the page (your hand or phone), in yellow indoor light, and by a window.
- [ ] 6 photos on **busy backgrounds** (wood desk, patterned cloth, a bed).
- [ ] 4 photos with one **page corner outside the frame** or covered by a finger (to test the Hough fallback).
- [ ] 6 photos of a 🖨️ **mock ID card**, which I'll generate (no real IDs).
- [ ] 2–3 **multi-page sets** of 3–4 pages each (to test the batch PDF feature).
- 📏 Use at least some A4 pages (210 × 297 mm), so the aspect-ratio check works.

### P05 · Bubble-Sheet Exam Grader — start early
- [ ] 🖨️ Print **20 copies** of the bubble sheet I'll design (A4, 4 corner markers, student-ID bubbles, about 30 questions).
- [ ] Have **10–20 volunteers** fill them in. Each volunteer also writes their *intended* answers on a separate paper; this is the ground truth.
- [ ] Include on purpose: 2–3 sheets in pencil, 2–3 with **double marks**, 2–3 with **erased/changed answers**, 2 with **lightly or half filled** bubbles, and some blank questions.
- [ ] Photograph every sheet with a phone (and scan some on a scanner if available), varying the angle and light a little.
- [ ] Write down the answer key you used.

### P04 · Egyptian Coin Counter
- [ ] Gather **at least 3 of each** denomination you have (e.g. 1 pound, 50 piastres, 25 piastres; old and new designs if you have both).
- [ ] 📏 **Measure each denomination's diameter with a ruler or caliper** and write it down. I won't guess these values.
- [ ] 🖨️ Print the reference square or marker I'll provide, and keep it in every photo.
- [ ] 15 photos from directly overhead on a **plain** background (white paper, then a dark cloth), with 5–25 coins, both faces.
- [ ] 5 photos with **touching** coins and 3 with a few **overlapping** coins.
- [ ] 3 photos slightly tilted (about 15°) and 2 under different light (warm lamp, daylight).
- [ ] For every photo, write down the true count per denomination.

### P03 · Panorama Stitcher
- [ ] **At least 2 photo series**, each 5–8 photos with about 40% overlap. For example: the MSA campus courtyard and one Egyptian landmark or wide street scene.
- [ ] **Rotate in place.** Keep your feet planted and turn your body (this is the Lab 7 rule). Hold the phone at the same height. Lock exposure if the camera app allows it (long-press on the screen).
- [ ] 1 deliberately **bad** series, taken by walking sideways, to demonstrate the parallax failure.
- [ ] Avoid moving people and cars in the overlap regions if possible, or keep one example to show ghosting.

### P02 · Lane Detector
- [ ] Dashcam-style **video clips** recorded from a passenger seat. The phone must be fixed (a phone holder on the windscreen), never held by the driver. Safety first.
- [ ] Day: 2–3 clips of 1–2 minutes each, on a road with clear markings (e.g. the Ring Road or a desert road).
- [ ] Night: 1–2 clips.
- [ ] Hard cases: 1 clip with faded markings, 1 with a car changing lanes in front.
- [ ] Note the phone position (height, roughly centred or not).
- *If this isn't possible, tell me and we'll pick a public dashcam dataset instead, and say so in the README.*

### P06 · Court Tactical View
- Court type: **basketball** (decided).
- [ ] 📏 Measure the court length and width and the key line positions (three-point line, free-throw lane, centre circle), or confirm it follows FIBA standard dimensions (28 × 15 m).
- [ ] Photos from the stands at **3–4 different viewpoints**, with as many court lines visible as possible.
- [ ] Optional: a 20–30 s clip with players or a ball moving (no close-up faces).

### P11 · ISP Demo
- [ ] Check whether your phone can save **RAW (DNG)**. It's usually in Pro mode, Expert RAW or the camera settings. Tell me the phone model.
- [ ] 5–6 scenes, each saved as **DNG and JPEG together**: daylight outdoors, indoor warm light, a red-dominated scene (to break Gray World), a scene with a white or grey object, and a high-detail scene (text, a fence, fabric).

### P10 · HDR Fusion
- [ ] 4–5 high-contrast outdoor scenes (direct sun plus deep shade, e.g. a doorway, the shade under a tree, a bright window from inside).
- [ ] For each scene, a bracket of **3–5 exposures** (e.g. −2, −1, 0, +1, +2 EV) with the phone **resting on something stable**. Use Pro mode to set shutter speed, or the phone's AEB/bracket mode.
- [ ] 1 scene with **slight motion** (a person walking, leaves moving) to test ghost removal.
- [ ] Keep the original files with EXIF; exposure times are needed.

### P09 · Pilgrim ID & Luggage-Tag Rectifier
- [ ] 🖨️ Print the **mock** ID cards and luggage tags I'll generate (fake names and numbers, Arabic and English text).
- [ ] 20–30 photos **outdoors in harsh conditions**: midday sun, half in shadow, strong glare, angled views, behind a plastic sleeve.
- [ ] 5 photos in comfortable indoor light, as a reference.

### P08 · Fruit Sizer
- [ ] **Recalibration set:** 15–20 photos of the printed checkerboard, taped *completely flat*. Measure the real printed square size with a ruler, and keep **the same resolution and zoom for all photos**. This fixes the Lab 8 issue.
- [ ] 10–15 types or items of produce (tomatoes, dates, oranges, lemons, guava, potatoes…) placed on the board, photographed from about 40–60 cm at the **same resolution as calibration**.
- [ ] 📏 Measure each item's length and width with a caliper or ruler.
- [ ] Optional, for ripeness: the same fruit type at different ripeness (green, turning, ripe tomatoes).

### P12 · AR Campus Guide
- [ ] 🖨️ Print 3–5 ArUco markers (I'll generate them with ID labels), and measure the printed marker size.
- [ ] Choose 3–5 campus spots or exhibits and write 2–3 lines of information for each (you write the content; I won't invent facts about MSA).
- [ ] For each marker: a 10–20 s video moving around it (different angles and distances).
- [ ] 1 static 10 s video with the phone **resting still** (for the jitter measurement).
- [ ] Use the P08 calibration (same phone, same resolution).

### P07 · Parking Occupancy
- [ ] A fixed viewpoint over a car park (a window or roof), with the phone **fixed in place** and not moved during capture.
- [ ] Time-lapse: 1 photo per minute for 3–8 hours, or several short clips across the day (morning, noon, afternoon).
- [ ] Note the time of each capture if the time-lapse app doesn't store it.
- *Alternative: the public PKLot dataset, if capturing isn't possible.*

### P13 · Leaf Disease
- [ ] 20–40 phone photos of real leaves (tomato preferred, to match the dataset), both healthy and visibly diseased, in natural surroundings and on plain paper.
- [ ] Write down what each leaf is, if known (crop and, if possible, the disease as identified by someone who knows). Unknown is acceptable; label it "unknown".

### P14 · Arabic OCR
- [ ] 🖨️ Print the character-grid sheet I'll design. Fill in 2–3 sheets yourself, and if possible 2–3 by other people (all 28 letters, several times each).
- [ ] Write 10–20 short words with **separated letters** on a plain sheet, and 5 words in **normal joined** handwriting (to show the limitation).
- [ ] Photograph 3–5 **printed** Arabic text samples (book page, sign, handout).

### P16 · Vehicle Counter
- [ ] 10–20 minutes of video from a **fixed elevated point** (a footbridge or upper floor) looking down on a junction or road. The phone must be fixed.
- [ ] Note where you were (approximate location only) and the time of day.
- [ ] 📏 If possible, find one known road distance in view (e.g. the dashed lane-marking length) for the speed estimate.
- [ ] Later, I'll ask you to check a few hundred vehicle crops produced by the labelling helper (car, bus, truck, motorcycle, microbus, tuk-tuk).

### P17 · Crowd Density
- [ ] Optional: an elevated view of a crowded public place (e.g. a campus event, a busy market seen from a balcony), with no identifiable close-ups.
- *Training and evaluation use a public dataset; see the plan, §4.*

### P15 · Deepfake Detector and P18 · Medical Imaging
- No photos from you. Public datasets only (see the decisions in the plan, §4).
