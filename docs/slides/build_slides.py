"""Build the presentation and the demo-video script from the saved results.

    python docs/slides/build_slides.py

Writes docs/slides/presentation.pptx and docs/video/script.md (the speaker
notes plus the live-demo steps). Running it again overwrites both.
"""

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

NAVY = RGBColor(0x12, 0x2B, 0x46)
INK = RGBColor(0x19, 0x19, 0x19)
MUTED = RGBColor(0x5F, 0x66, 0x6E)
BLUE = RGBColor(0x2A, 0x78, 0xD6)
ORANGE = RGBColor(0x8A, 0x5C, 0xD0)  # violet: the emphasis colour, as in the web app and figures
GREY = RGBColor(0x7A, 0x7A, 0x7A)
TINT = RGBColor(0xEE, 0xF3, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def read(name):
    return json.loads((REPORTS / name).read_text())


class Deck:
    def __init__(self):
        self.pres = Presentation()
        self.pres.slide_width, self.pres.slide_height = Inches(13.333), Inches(7.5)
        self.script = []

    def slide(self, title: str, notes: str, dark: bool = False):
        slide = self.pres.slides.add_slide(self.pres.slide_layouts[5])  # "Title Only"
        if dark:
            slide.background.fill.solid()
            slide.background.fill.fore_color.rgb = NAVY
        shape = slide.shapes.title
        shape.left, shape.top, shape.width, shape.height = (
            Inches(0.6), Inches(0.35), Inches(12.1), Inches(1.0))
        shape.text = title
        paragraph = shape.text_frame.paragraphs[0]
        paragraph.alignment = 1  # left
        paragraph.font.size, paragraph.font.bold = Pt(34), True
        paragraph.font.color.rgb = WHITE if dark else NAVY
        slide.notes_slide.notes_text_frame.text = notes
        self.script.append((title, notes))
        return slide

    @staticmethod
    def text(slide, x, y, w, h, lines, size=18, colour=INK, bold=False, bullets=False):
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        frame = box.text_frame
        frame.word_wrap = True
        for index, line in enumerate([lines] if isinstance(lines, str) else lines):
            paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
            paragraph.text = ("•  " if bullets else "") + line
            paragraph.font.size, paragraph.font.bold = Pt(size), bold
            paragraph.font.color.rgb = colour
            paragraph.space_after = Pt(10)
        return box

    def card(self, slide, x, y, w, h, heading, body, heading_size=20, body_size=15):
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                       Inches(w), Inches(h))
        shape.adjustments[0] = 0.08
        shape.fill.solid()
        shape.fill.fore_color.rgb = TINT
        shape.line.fill.background()
        shape.shadow.inherit = False
        self.text(slide, x + 0.15, y + 0.12, w - 0.3, 0.6, heading, heading_size, NAVY, True)
        self.text(slide, x + 0.15, y + 0.75, w - 0.3, h - 0.85, body, body_size, INK)

    def stat(self, slide, x, y, w, value, label, colour=BLUE):
        self.text(slide, x, y, w, 0.9, value, 48, colour, True)
        self.text(slide, x, y + 0.95, w, 0.9, label, 15, MUTED)

    @staticmethod
    def picture(slide, path, x, y, w, h):
        """Place an image inside a box, keeping its proportions."""
        with Image.open(path) as image:
            ratio = image.width / image.height
        width, height = (w, w / ratio) if w / ratio <= h else (h * ratio, h)
        slide.shapes.add_picture(str(path), Inches(x + (w - width) / 2), Inches(y + (h - height) / 2),
                                 Emu(Inches(width)), Emu(Inches(height)))

    @staticmethod
    def bars(slide, x, y, w, h, labels, values, colours, size=14):
        """A native horizontal bar chart on a 0 to 1 axis."""
        data = CategoryChartData()
        data.categories = list(reversed(labels))
        data.add_series("Freshness macro-F1", [round(v, 3) for v in reversed(values)])
        chart = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x), Inches(y),
                                       Inches(w), Inches(h), data).chart
        chart.has_legend, chart.has_title = False, False
        chart.font.size, chart.font.color.rgb = Pt(size), INK
        axis = chart.value_axis
        axis.minimum_scale, axis.maximum_scale = 0.0, 1.1
        axis.has_major_gridlines, axis.visible = False, False
        chart.category_axis.format.line.color.rgb = RGBColor(0xC2, 0xC2, 0xC2)
        plot = chart.plots[0]
        plot.gap_width = 60
        plot.has_data_labels = True
        plot.data_labels.number_format, plot.data_labels.number_format_is_linked = "0.000", False
        plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
        for index, colour in enumerate(reversed(colours)):
            fill = plot.series[0].points[index].format.fill
            fill.solid()
            fill.fore_color.rgb = colour


def main() -> None:
    ev = read("metrics.json")
    backbones = read("metrics/backbones.json")
    ablations = read("metrics/ablations.json")
    tuning = read("metrics/tuning.json")
    test, cross = ev["splits"]["test"], ev["cross_dataset"]
    interval = test["macro_f1_interval"]
    score = test["freshness"]["macro_f1"]
    leaky = next(r for r in ablations if r["run"] == "abl_random_split")["freshness_macro_f1"]
    reference = next(r for r in ablations if r["run"] == "mobilenetv3")["freshness_macro_f1"]
    away = cross["seeds_macro_f1"]["mean"]
    at = test["at_threshold"]
    away_at = cross["primary"]["at_threshold"]

    deck = Deck()

    s = deck.slide("Does a clean test score carry over?", dark=True, notes=(
        "Hi, I'm Changhyun Kim. This project classifies how fresh fruit and vegetables are from a "
        "photo. The question behind it is whether a score measured on a clean test set still holds "
        "under other conditions."))
    deck.text(s, 0.6, 2.4, 12, 1.6, "Freshness and shelf-life classification of fruit and "
              "vegetables from a photo, built end to end with CRISP-DM", 26, WHITE)
    deck.text(s, 0.6, 5.6, 12, 0.5, "Changhyun Kim  •  Final project", 18, WHITE)

    s = deck.slide("One photo in, an explained answer out", notes=(
        "The input is one photo of one item. The output is the produce type, a freshness stage with "
        "a confidence, a shelf-life range, and a Grad-CAM heatmap. When the model is not confident "
        "it says uncertain. It supports eight kinds of produce and is not a food-safety tool."))
    deck.text(s, 0.6, 1.7, 5.2, 5, [
        "Produce type: 8 kinds",
        "Stage: fresh, semi-fresh or rotten, or 'uncertain'",
        "Shelf life: typical days since harvest and estimated days left",
        "Grad-CAM heatmap of what drove the answer",
        "Course project: not a food-safety tool",
    ], 20, bullets=True)
    deck.picture(s, ROOT / "docs" / "screenshots" / "predict.png", 6.2, 1.5, 6.6, 5.6)

    s = deck.slide("The process followed CRISP-DM", notes=(
        "I used CRISP-DM. Each phase has a document in the repository, and every design choice is in "
        "a decision log with the reason and the alternative. The process was not linear: the data "
        "audit sent me back to change the split and drop a planned model head."))
    phases = [
        ("1. Business", "Estimate freshness from a phone photo; report honestly how far it works."),
        ("2. Data understanding", "Augmented copies, burst photos, conflicting labels."),
        ("3. Data preparation", "Originals only; split by capture session."),
        ("4. Modeling", "Three models, ablations, hyperparameter runs."),
        ("5. Evaluation", "Fixed protocol, calibration, Grad-CAM, a second dataset."),
        ("6. Deployment", "Web app, model packages, retraining, cloud scripts."),
    ]
    for index, (heading, body) in enumerate(phases):
        deck.card(s, 0.6 + (index % 3) * 4.15, 1.7 + (index // 3) * 2.6, 3.85, 2.3, heading, body,
                  body_size=17)

    s = deck.slide("The dataset would have fooled a random split", notes=(
        "The dataset advertises about fourteen thousand images. Only about five thousand are original "
        "photos; the rest are augmented copies. Photos also come in bursts, seconds apart. With a "
        "random split by file, 82.6 percent of test files would share a source photo with training."))
    deck.stat(s, 0.6, 1.6, 3.6, "14,160", "files in 24 classes")
    deck.stat(s, 0.6, 3.5, 3.6, "5,217", "are original photos")
    deck.stat(s, 0.6, 5.4, 3.6, "82.6%", "of test files leak under a random split", ORANGE)
    deck.picture(s, FIGURES / "class_composition.png", 4.5, 1.6, 8.3, 5.4)

    s = deck.slide("Split by capture session, then augment", notes=(
        "I kept only original photos, removed conflicting and duplicate files, and grouped photos "
        "taken within thirty minutes into one session. Whole sessions go to one split. Augmentation "
        "happens only during training, and I never shift hue because colour is how freshness shows."))
    deck.card(s, 0.6, 1.7, 4.0, 4.9, "Cleaning", [
        "Originals only", "34 files with two labels removed", "9 exact repeats removed",
        "5,174 photos kept"], body_size=18)
    deck.card(s, 4.8, 1.7, 4.0, 4.9, "Split", [
        "234 capture sessions", "Train 3,383", "Validation 910", "Test 881",
        "No session in two splits"], body_size=18)
    deck.card(s, 9.0, 1.7, 3.75, 4.9, "Training augmentation", [
        "Random resized crop", "Horizontal and vertical flip", "Brightness and contrast 0.2",
        "Saturation 0.1", "No hue shift"], body_size=18)

    s = deck.slide("Transfer learning beats a scratch CNN", notes=(
        "I compared a small CNN trained from scratch with two pretrained backbones. Both pretrained "
        "models reach about 0.71 against 0.59. MobileNetV3 and EfficientNet-B0 are tied, so I chose "
        "MobileNetV3 because it is about twice as fast on a CPU."))
    deck.bars(s, 0.6, 1.7, 6.8, 3.6, [r["name"] for r in backbones],
              [r["freshness_macro_f1"] for r in backbones],
              [GREY, BLUE, BLUE], size=16)
    deck.text(s, 0.8, 5.6, 6.5, 1.4, "Validation freshness macro-F1. CPU time per image: 8, 34 and "
              "70 ms.", 15, MUTED)
    deck.card(s, 7.9, 1.8, 4.8, 4.3, "Why MobileNetV3-Large", [
        "Ties EfficientNet-B0 (0.711 vs 0.710)", "Half the CPU time per image",
        "Half the training memory", "Two heads: stage and produce type"], body_size=18)

    def study(rows, highlight=None):
        labels = [r["label"].replace(" (pretrained, basic aug, 224 px)", "")
                  .replace(" (lr 0.0003, wd 0.01, dropout 0.2, batch 32)", "") for r in rows]
        colours = [GREY if r["run"] == "mobilenetv3" else ORANGE if r["run"] == highlight else BLUE
                   for r in rows]
        return labels, [r["freshness_macro_f1"] for r in rows], colours

    s = deck.slide("Ablations: the split matters most", notes=(
        "Each bar changes one thing from the reference. The leaky random split looks almost perfect. "
        "Removing pretraining costs about ten points. Augmentation, image size, label smoothing and "
        "the second head all stay within the noise of about 0.05, so I do not claim they matter."))
    deck.bars(s, 0.6, 1.5, 8.6, 5.6, *study(ablations, "abl_random_split"), size=14)
    deck.text(s, 9.5, 1.9, 3.3, 4.8, [
        "One change at a time, one seed",
        "Differences under 0.05 are noise",
        "* learning rate 0.003",
        "Random split is scored on its own leaky validation set",
    ], 17, MUTED, bullets=True)

    tuned = [r for r in tuning if r["run"] != "mobilenetv3"]
    best = max(tuned, key=lambda r: r["freshness_macro_f1"])
    worst = min(tuned, key=lambda r: r["freshness_macro_f1"])
    small = all(abs(r["freshness_macro_f1"] - reference) < 0.05 for r in tuned)
    verdict = ("No setting moved the score beyond the noise" if small
               else "Some settings moved the score; one seed each")
    s = deck.slide("Hyperparameter runs", notes=(
        "I varied learning rate, weight decay, dropout, batch size and class weighting, one at a "
        f"time. Scores ran from {worst['freshness_macro_f1']:.3f} to "
        f"{best['freshness_macro_f1']:.3f}, against {reference:.3f} for the reference. "
        f"{verdict}. I had already looked at the test set, so I fixed in advance that these runs "
        "would not change the served model."))
    deck.bars(s, 0.6, 1.5, 8.6, 5.6, *study(tuning), size=14)
    deck.card(s, 9.5, 1.8, 3.3, 4.6, "Reading it", [
        verdict, "Validation only", "Rule set before the runs: the served model does not change"],
        body_size=17)

    s = deck.slide("The score depends on how you test", notes=(
        "This is the main result. The same recipe scores almost one under a random split, "
        f"{score:.2f} when whole sessions are held out, and {away:.2f} on a different dataset. The "
        "three use different images, so read them as direction and size."))
    deck.bars(s, 0.6, 1.6, 12.1, 4.4,
              ["Random file split (leaky, validation)", "Split by capture session (test)",
               "Another dataset: FruQ-DB (mean of 3 seeds)"],
              [leaky, score, away], [ORANGE, BLUE, BLUE], size=18)
    deck.text(s, 0.8, 6.2, 11.8, 0.8, f"Test 95% interval over capture sessions: "
              f"{interval['low']:.2f} to {interval['high']:.2f}.", 16, MUTED)

    s = deck.slide("Semi-fresh is the hard stage", notes=(
        "On test, rotten recall is high at 94 percent but semi-fresh recall is only 48 percent. "
        "Semi-fresh is a transition and its boundary is a labelling judgement. Produce type is almost "
        "always right, but freshness accuracy ranges from 40 percent for cucumber to 96 for "
        "bittermelon."))
    deck.picture(s, FIGURES / "confusion_freshness.png", 0.5, 1.6, 8.0, 4.6)
    recalls = test["freshness"]["per_class"]
    deck.stat(s, 9.2, 1.7, 3.5, f"{recalls['semi_fresh']['recall']:.0%}", "semi-fresh recall (test)", ORANGE)
    deck.stat(s, 9.2, 3.6, 3.5, f"{recalls['rotten']['recall']:.0%}", "rotten recall (test)")
    deck.stat(s, 9.2, 5.5, 3.5, "40–96%", "freshness accuracy by produce type")

    s = deck.slide("Calibrated confidence and 'uncertain'", notes=(
        "The raw model is overconfident. One temperature value, fitted on validation, cuts the "
        "calibration error on test by half. Below 57 percent confidence the app says uncertain. It "
        f"then answers {at['coverage']:.0%} of test photos and is right {at['accuracy']:.0%} of the "
        "time."))
    deck.picture(s, FIGURES / "coverage.png", 0.5, 1.6, 8.6, 5.2)
    deck.stat(s, 9.5, 1.7, 3.3, f"{test['calibration_after']['ece']:.3f}",
              f"test ECE, from {test['calibration_before']['ece']:.3f}")
    deck.stat(s, 9.5, 3.6, 3.3, f"{at['coverage']:.0%}", "of test photos answered")
    deck.stat(s, 9.5, 5.5, 3.3, f"{at['accuracy']:.0%}", "of those answers correct")

    s = deck.slide("Looking at the failures", notes=(
        "Grad-CAM, which I implemented from the paper, shows heat on the produce rather than the "
        "cloth, also in the failures. So the errors seem to come from judging the stage. This is a "
        "visual check of a few images, not a proof."))
    deck.picture(s, FIGURES / "gradcam_failures.png", 0.6, 1.4, 8.6, 5.9)
    deck.text(s, 9.5, 1.9, 3.3, 4.6, [
        "Heat sits on the produce in the examples shown",
        "Failures cluster around neighbouring stages",
        "A visual check, not a proof",
        "Photos: AgriFreshNET, CC BY 4.0",
    ], 17, bullets=True)

    s = deck.slide("On another dataset it breaks", notes=(
        "I applied the model unchanged to FruQ-DB, frames from time-lapse videos. Semi-fresh almost "
        "disappears and papaya is never recognised. The uncertain output does not save it: it answers "
        f"{away_at['coverage']:.0%} of frames and only {away_at['accuracy']:.0%} of those are right."))
    deck.picture(s, FIGURES / "fruq_comparison.png", 0.5, 1.5, 9.0, 5.2)
    deck.stat(s, 9.8, 1.9, 3.0, f"{away:.2f}", "macro-F1, mean of 3 seeds", ORANGE)
    deck.stat(s, 9.8, 4.2, 3.0, f"{away_at['accuracy']:.0%}", "of 'confident' answers correct", ORANGE)

    s = deck.slide("From training run to web app", notes=(
        "A trained run becomes a package with the weights, the temperature and the threshold, so a "
        "retrained model can never use old thresholds. FastAPI serves the predictions and a React "
        "interface. The app gave the same predictions as the evaluation on all 881 test photos."))
    deck.picture(s, ROOT / "docs" / "report" / "images" / "pipeline.png", 0.6, 1.4, 12.1, 4.5)
    deck.text(s, 0.8, 6.1, 11.8, 1.0, "Same stage and produce type as the evaluation on all 881 test "
              "photos. Median 125 ms per photo on a laptop CPU.", 17, MUTED)

    folder = sorted((ROOT / "docs" / "cloud").glob("run-*"))[-1]
    cloud_f1 = json.loads((folder / "val_metrics.json").read_text())["freshness_macro_f1"]
    epochs = len(json.loads((folder / "history.json").read_text()))
    s = deck.slide("Training and serving in the cloud", notes=(
        "Cloud Build makes the two container images. A Cloud Run job reads the data from Cloud "
        "Storage, retrains the two heads on CPU, evaluates, and stores metrics, TensorBoard logs and "
        f"a model package. It reached {cloud_f1:.3f} on validation, below full fine-tuning, so I did "
        "not promote it. The web app runs as a Cloud Run service."))
    deck.card(s, 0.6, 1.7, 4.0, 3.3, "Retraining job", [
        "Cloud Run Job, 4 vCPU, no GPU", "Frozen backbone, two heads",
        f"{epochs} epochs, about 7 minutes", f"Validation macro-F1 {cloud_f1:.3f}"], body_size=17)
    deck.card(s, 4.8, 1.7, 4.0, 3.3, "Web service", [
        "Cloud Run, 2 vCPU, at most 2 instances", "Same answers as the evaluation (60 photos)",
        "Median 97 ms per photo on the server"], body_size=17)
    deck.card(s, 9.0, 1.7, 3.75, 3.3, "Not promoted", [
        "The cloud model scores below the served one", "Promoting is a separate, manual step"],
        body_size=17)
    shot = ROOT / "docs" / "cloud" / "service.png"
    if shot.exists():
        deck.picture(s, shot, 0.6, 5.4, 12.1, 1.4)

    s = deck.slide("What I learned", dark=True, notes=(
        "The evaluation protocol changed the result far more than any model choice. A user should "
        "treat the app's answer as a hint only. Next I would collect photos from more sessions and "
        "backgrounds, and test on my own phone photos. Thank you."))
    deck.text(s, 0.6, 1.8, 12, 4.8, [
        "How you split and test changed the score more than any model choice",
        "Pretraining mattered; most other choices were within noise",
        "'Uncertain' works on similar data and fails on different data",
        "Not yet tested: own phone photos, more backgrounds and varieties",
    ], 24, WHITE, bullets=True)

    # Replace the library's placeholder file properties.
    properties = deck.pres.core_properties
    properties.author = properties.last_modified_by = "Changhyun Kim"
    properties.title, properties.comments = "Does a clean test score carry over?", ""
    properties.subject = properties.keywords = ""
    out = ROOT / "docs" / "slides" / "presentation.pptx"
    deck.pres.save(out)

    lines = ["# Demo video script", "",
             "Target length: about 10 minutes (allowed 5 to 15). Generated by "
             "`docs/slides/build_slides.py` from the speaker notes. Say it in your own words.", ""]
    for number, (title, notes) in enumerate(deck.script, 1):
        if title == "What I learned":
            notes = "That was the working system. To finish, here is what I learned. " + notes
        lines += [f"## Slide {number}: {title}", "", notes, ""]
        if title == "Training and serving in the cloud":
            lines += DEMO
    (ROOT / "docs" / "video" / "script.md").write_text("\n".join(lines))
    print(f"wrote {out.relative_to(ROOT)} ({len(deck.script)} slides) and docs/video/script.md")


DEMO = [
    "## Live demo (after this slide, about 4 to 5 minutes)", "",
    "Read top to bottom. DO is an action on screen. SAY is what to say while you do it. Use your own words.", "",
    '**Demo 1. GitHub repository (browser)**', "",
    "▶ DO: Open the README and scroll to the table 'Where each requirement is met'.", "",
    '💬 SAY: "Everything is in this public repository. This table maps each requirement to where it is met."', "",
    '▶ DO: Open `docs/crisp-dm/`.', "",
    '💬 SAY: "The CRISP-DM documents are here, one per phase."', "",
    '▶ DO: Open `docs/decisions.md`.', "",
    '💬 SAY: "Every design choice is in this decision log, with the reason and the alternative I rejected."', "",
    '**Demo 2. Retraining (terminal)**', "",
    '▶ DO: Press Enter on the command already typed: `python -m freshml.train configs/mobilenetv3.yaml --epochs 1 --run-dir runs/demo`. Nothing prints for about 40 seconds (it prints once per epoch). Keep talking while you wait.', "",
    '💬 SAY: "Anyone can retrain from the repository. This runs one epoch of the reference configuration: it trains the network on the training sessions and checks it on the validation sessions. It prints one line when the epoch ends."', "",
    '▶ DO: When the epoch line and the final line appear, point at the validation F1.', "",
    '💬 SAY: "After a single epoch, the validation freshness macro-F1 is already about 0.70. The full run trains for more epochs and stops early when validation stops improving."', "",
    '**Demo 3. TensorBoard (browser, http://localhost:6006)**', "",
    '▶ DO: Open the Scalars tab and show a training curve.', "",
    '💬 SAY: "These are the training curves of the runs."', "",
    '▶ DO: Open the Images tab and show the `eval` run.', "",
    '💬 SAY: "Here are the evaluation figures: confusion matrices, the calibration plot and the precision-recall curves."', "",
    '**Demo 4. Predict, a clear case (live web app)**', "",
    '▶ DO: Upload `1_banana_fresh_ok.jpg`.', "",
    '💬 SAY: "I upload a banana photo. The model says fresh, with about seventy percent confidence, and gives the days left."', "",
    '▶ DO: Drag the slider between the photo and the heatmap.', "",
    '💬 SAY: "The slider compares the photo with the Grad-CAM heatmap. The heat is on the banana, not on the cloth."', "",
    "▶ DO: Open 'How sure is it about each stage?'.", "",
    '💬 SAY: "Under the fold are the probabilities of the three stages."', "",
    '**Demo 5. Predict, an uncertain case**', "",
    '▶ DO: Upload `2_banana_uncertain.jpg`.', "",
    '💬 SAY: "Here the best guess is just under the 57 percent threshold, so the app does not answer."', "",
    '▶ DO: Point at the yellow notice.', "",
    '💬 SAY: "It says uncertain and shows the best guess. This is the abstention from the slides."', "",
    '▶ DO: Optional: upload `3_banana_wrong_but_confident.jpg`.', "",
    '💬 SAY: "The model can also be wrong and confident. That is why I call this a hint, not a verdict."', "",
    '**Demo 6. Predict, not produce**', "",
    '▶ DO: Upload `SomethingElse.jpeg` (the drink bottle).', "",
    '💬 SAY: "This is not produce. The three stages come out almost equal, 33, 34 and 33 percent, so the app says uncertain."', "",
    '💬 SAY: "This is one example. It does not prove that other objects are rejected; the About page says so."', "",
    '**Demo 7. Results page**', "",
    "▶ DO: Open Results. On the Overview tab, point at 'The score depends on how you test'.", "",
    '💬 SAY: "The same recipe scores 0.995 under a random split, 0.71 with whole sessions held out, and 0.41 on another dataset."', "",
    '▶ DO: Open the Uncertainty tab and drag the threshold slider.', "",
    '💬 SAY: "A higher threshold means the app answers fewer photos but is right more often."', "",
    '**Demo 8. About page**', "",
    "▶ DO: Open About and scroll to 'Why these parameters?'. Open one group, for example Augmentation.", "",
    '💬 SAY: "Every setting is marked tested, reasoned or default, with the reason. For example, I never shift hue, because colour is how freshness shows."', "",
    '**Demo 9. Google Cloud console**', "",
    '▶ DO: Open Cloud Run, Jobs, `freshness-train`, one execution and its logs.', "",
    '💬 SAY: "This job trained and evaluated the model in the cloud."', "",
    '▶ DO: Open Cloud Storage and the bucket.', "",
    '💬 SAY: "It wrote the metrics, the TensorBoard logs and a model package here."', "",
    '▶ DO: Open the Cloud Run service and its address https://freshness-web-500935390613.us-west1.run.app.', "",
    '💬 SAY: "The web app you just used runs as this Cloud Run service."', "",
]


if __name__ == "__main__":
    main()
