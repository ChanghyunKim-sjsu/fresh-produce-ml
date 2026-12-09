"""Build the report as docs/report/report.docx.

    python docs/report/build_report.py

Running it again overwrites the file, including edits made by hand in Word.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from common import FIGURES, ROOT, STAGES, Writer, by_run, cloud_run, results
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = ROOT / "docs" / "report"
SHOTS = ROOT / "docs" / "screenshots"


def pipeline_diagram() -> None:
    """Boxes and arrows: how data becomes a served model, locally and in the cloud."""
    figure, axis = plt.subplots(figsize=(10, 3.8))
    axis.set(xlim=(0, 10), ylim=(0, 3.8))
    axis.axis("off")

    def box(x, y, text, colour="#e8f0fb"):
        axis.add_patch(FancyBboxPatch((x, y), 1.6, 0.8, boxstyle="round,pad=0.04",
                                      facecolor=colour, edgecolor="#335577"))
        axis.text(x + 0.8, y + 0.4, text, ha="center", va="center", fontsize=9)

    def arrow(start, end):
        axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12,
                                       color="#335577"))

    top = ["Dataset\n(originals only)", "Session split\n(committed CSV)",
           "Train\n(TensorBoard)", "Evaluate\nmetrics.json", "Model package\nweights, T,\nthreshold"]
    for index, text in enumerate(top):
        box(0.1 + index * 2.0, 2.7, text)
        if index:
            arrow((index * 2.0 - 0.26, 3.1), (index * 2.0 + 0.06, 3.1))
    box(8.1, 1.4, "FastAPI\n/predict\n/metrics", "#e6f4ee")
    box(6.1, 1.4, "React pages\nPredict, Results,\nAbout", "#e6f4ee")
    arrow((8.9, 2.66), (8.9, 2.24))
    arrow((8.06, 1.8), (7.74, 1.8))
    axis.text(0.1, 1.05, "Cloud (Google Cloud, scripts in infra/)", fontsize=9, color="#555555")
    cloud = ["Cloud Storage\ndataset", "Cloud Run Job\nretrain + evaluate",
             "Cloud Storage\nruns and models", "Cloud Build\ncontainer images",
             "Cloud Run service\nweb app"]
    for index, text in enumerate(cloud):
        box(0.1 + index * 2.0, 0.1, text, "#f3f3f3")
        if index:
            arrow((index * 2.0 - 0.26, 0.5), (index * 2.0 + 0.06, 0.5))
    (HERE / "images").mkdir(exist_ok=True)
    figure.savefig(HERE / "images" / "pipeline.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    data = results()
    ev = data["eval"]
    test, val, cross = ev["splits"]["test"], ev["splits"]["val"], ev["cross_dataset"]
    seeds = ev["seeds"]["test"]["macro_f1"]
    backbones, ablations = by_run(data["backbones"]), by_run(data["ablations"])
    bench = data["benchmark"]["models"]
    reference = ablations["mobilenetv3"]["freshness_macro_f1"]
    leaky = ablations["abl_random_split"]["freshness_macro_f1"]
    pipeline_diagram()

    doc = Writer()
    doc.title("How Far Does a Clean Test Score Carry? Freshness Classification of Fruit and "
              "Vegetables from Photos", "Changhyun Kim\nFinal project report")

    doc.h1("Abstract")
    abstract = (
        "Photo-based freshness classifiers often report very high accuracy, but the score depends on "
        "how the test images were chosen. We build an end-to-end application that classifies eight "
        "kinds of produce as fresh, semi-fresh or rotten, looks up a shelf-life range and explains "
        "each answer with Grad-CAM, following CRISP-DM. The source dataset (AgriFreshNET) turned out "
        "to contain augmented copies and bursts of near-identical photos. A random file split scores "
        f"{leaky:.3f} freshness macro-F1 on validation. After keeping only original photos and "
        "splitting by capture session, a fine-tuned MobileNetV3-Large scores "
        f"{test['freshness']['macro_f1']:.3f} on the held-out test split (95% interval over sessions "
        f"{test['macro_f1_interval']['low']:.2f} to {test['macro_f1_interval']['high']:.2f}). On a "
        f"second dataset, FruQ-DB, the mean over three seeds falls to "
        f"{cross['seeds_macro_f1']['mean']:.3f}. Temperature scaling reduces test calibration error "
        f"from {test['calibration_before']['ece']:.3f} to {test['calibration_after']['ece']:.3f}, and "
        "an 'uncertain' output raises the accuracy of answered test images to "
        f"{test['at_threshold']['accuracy']:.0%}, but it does not protect against the second dataset. "
        "The model is served by a web application with scripted cloud retraining. The main lesson is "
        "that the evaluation protocol changed the reported result far more than any model or "
        "training choice we tested.")
    assert len(abstract.split()) <= 300, len(abstract.split())
    doc.p(abstract)

    # ---------------------------------------------------------------- introduction
    doc.h1("1. Introduction")
    doc.p("People judge whether fruit and vegetables are still good mostly by eye. A phone photo that "
          "returns a freshness stage and a rough shelf life could help households and small sellers "
          "decide what to use first and waste less. Image classifiers appear well suited to this, and "
          "published accuracies are often close to perfect.")
    doc.p("Such numbers are only useful if they predict behaviour on new photos. Two things can "
          "break that link: test images that are near-copies of training images, and deployment "
          "conditions that differ from the dataset. This project therefore asks one question: "
          "does a score measured on a cleanly split test set hold up under other conditions?")
    doc.p("The contributions are:")
    doc.bullets([
        "A data audit that finds augmented copies, burst photos and label conflicts, and a "
        "capture-session split that removes the resulting leakage.",
        "A comparison of three models and a set of one-factor ablations and hyperparameter runs, "
        "reported together with their noise level.",
        "A fixed evaluation protocol with calibration, an 'uncertain' output, intervals over capture "
        "sessions and a cross-dataset test.",
        "A working web application with explanations, model packaging, retraining by command and "
        "scripts for a cloud pipeline.",
    ])
    doc.p("The inputs are one RGB photo (JPEG, PNG or WebP). The outputs are the produce type, the "
          "freshness stage with a confidence (or 'uncertain'), typical days since harvest, an estimate "
          "of days remaining and a Grad-CAM heatmap. The system is a course project and must not be "
          "used to decide whether food is safe to eat.")

    # ---------------------------------------------------------------- related work
    doc.h1("2. Related Work")
    doc.h2("2.1 Freshness classification")
    doc.p("Deep networks are widely applied to produce freshness. Kazi and Panda [1] classified the "
          "freshness of three fruit types with convolutional and residual networks. Amin et al. [2] "
          "fine-tuned AlexNet and reported more than 99% accuracy. Mukhiddinov et al. [3] adapted the "
          "YOLOv4 detector to recognise produce type and fresh or rotten state on 12,000 images of 20 "
          "classes. Fahad et al. [4] collected about 60,000 images of 11 fruits and vegetables with "
          "three freshness levels and compared VGG-16 with YOLO. Abayomi-Alli et al. [5] built FruQ-DB "
          "from time-lapse videos, with fresh, mild and rotten classes for 11 fruits, and reported up "
          "to 99.8% accuracy with ResNet-18. We use their images as an outside test set.")
    doc.h2("2.2 Leakage and generalisation")
    doc.p("Kapoor and Narayanan [6] found data leakage in published results across many scientific "
          "fields and showed that correcting it can remove reported gains. Geirhos et al. [7] describe "
          "'shortcut learning', where networks use cues that work on the benchmark but not elsewhere. "
          "Recht et al. [8] rebuilt the ImageNet test set and saw accuracy fall although the "
          "collection process was imitated closely. These findings motivate our session split and "
          "cross-dataset test.")
    doc.h2("2.3 Methods used")
    doc.p("We use transfer learning from ImageNet [9] with MobileNetV3 [10] and EfficientNet [11] "
          "backbones from the timm library [12] in PyTorch. Training uses AdamW [13] with a one-cycle "
          "schedule [14]; RandAugment [15] is one augmentation variant. Confidence is calibrated by "
          "temperature scaling [16]. Explanations use Grad-CAM [17] and embeddings are viewed with "
          "t-SNE [18].")

    # ---------------------------------------------------------------- data
    doc.h1("3. Data")
    doc.h2("3.1 Sources")
    doc.p("The main dataset is AgriFreshNET [19] (version 1, CC BY 4.0), smartphone photos of eight "
          "produce types at three freshness stages. We used the published processed archive and "
          "verified its SHA-256 checksum. FruQ-DB [5] (CC BY 4.0) is used only for testing. Neither "
          "set of images is stored in the repository.")
    doc.h2("3.2 What the audit found")
    doc.bullets([
        "14,160 readable 512 x 512 files in 24 classes (8 types x 3 stages), exactly 590 per class.",
        "Only 5,217 files are original photos. The other 8,943 are augmented copies (names begin "
        "with 'aug_'). Originals per class range from 47 to 590.",
        "In a random 70/15/15 split by file, 82.6% of test files share a source photo with train.",
        "Photos come in bursts: the median gap between shots within a class is 7 seconds.",
        "17 images appear byte for byte in both Fresh Orange and Semi-fresh Orange.",
        "Each class has a fixed day range in its folder name. The ranges rise with decay, so we read "
        "them as days since harvest. This reading is our interpretation.",
        "In the samples viewed, backgrounds were almost always white or pale cloth.",
    ])
    doc.figure(FIGURES / "class_composition.png",
               "Original and augmented files per class. Class sizes are equal only after augmentation.")
    doc.h2("3.3 Preparation and split")
    doc.p("We kept original photos only and removed 34 images with conflicting labels and 9 exact "
          "repeats, leaving 5,174. Photos of one produce type taken less than 30 minutes apart were "
          "put in one group, as were numbered file series and identical perceptual hashes. Perceptual "
          "hashing alone was rejected: on plain cloth it matched different objects. Whole groups were "
          "assigned to one split with seed 42 (234 groups, the largest with 127 photos). We checked "
          "that no group, identical file or identical hash appears in two splits. The split files are "
          "committed so the experiment can be repeated exactly.")
    doc.table(["Split", "Photos", "Fresh", "Semi-fresh", "Rotten", "Sessions"],
              [["Train", "3,383", "1,219", "1,079", "1,085", "172"],
               ["Validation", "910", "349", "278", "283", "31"],
               ["Test", "881", "343", "283", "255", "31"]],
              "The capture-session split.")
    doc.p("Two limits remain. Many produce-stage cells have only one or two sessions in validation or "
          "test, so per-class scores are noisy. And one physical item photographed on different days "
          "could still fall in two splits.")

    # ---------------------------------------------------------------- methods
    doc.h1("4. Methods")
    doc.h2("4.1 Process")
    doc.p("The work follows CRISP-DM: business understanding (the question and success measures), "
          "data understanding (the audit above), data preparation (the split), modeling, evaluation "
          "and deployment. Each phase has a document in docs/crisp-dm/, and each design choice is "
          "recorded with its reason and alternative in docs/decisions.md. Findings moved the process "
          "backwards once: the audit replaced the planned grouping by image similarity with grouping "
          "by capture session and removed the planned shelf-life head.")
    doc.figure(HERE / "images" / "pipeline.png", "From data to served model.")

    doc.h2("4.2 Preprocessing and augmentation")
    doc.p("Images are resized to 224 x 224 and normalised with the ImageNet channel means "
          "(0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225), which the pretrained "
          "weights expect. Non-square photos are first padded with the median colour of their edges, "
          "because cropping would cut off produce that spans a wide frame. Training adds a random "
          "resized crop (70-100% of the area), horizontal and vertical flips, and brightness and "
          "contrast jitter of 0.2 with saturation 0.1. Hue is never shifted, since colour is the main "
          "sign of freshness.")

    doc.h2("4.3 Models")
    doc.p("All models share one design: a backbone produces an embedding, dropout (0.2) follows, and "
          "two linear heads predict the freshness stage (3 classes) and the produce type (8 classes).")
    doc.bullets([
        "Baseline: a small CNN trained from scratch, five blocks of 3x3 convolution, batch "
        "normalisation, ReLU and max pooling (32 to 256 channels), then global average pooling "
        f"({backbones['baseline']['parameters_millions']} M parameters).",
        "MobileNetV3-Large, pretrained: designed for low latency on small devices, with inverted "
        "residual blocks, squeeze-and-excitation and ReLU or hard-swish activations "
        f"({backbones['mobilenetv3']['parameters_millions']} M).",
        "EfficientNet-B0, pretrained: the base of a family that scales depth, width and resolution "
        f"together ({backbones['efficientnet_b0']['parameters_millions']} M).",
    ])
    doc.p("Alternatives considered: one head over all 24 classes (rejected, as it splits already small "
          "classes further), a learned shelf-life head (rejected, as the range is fixed by class), a "
          "detector such as YOLO (not needed for single-item photos), and larger backbones such as "
          "ConvNeXt-Tiny (not run in this project).")

    doc.h2("4.4 Training")
    doc.p("The loss is the sum of two cross-entropy terms, L = CE(freshness) + w CE(produce), with "
          "w = 1. Softmax is applied inside the loss, as the classes of each task exclude each other. "
          "The optimiser is AdamW (weight decay 0.01) with a one-cycle schedule that warms up for 10% "
          "of the steps. Pretrained models use a peak learning rate of 0.0003, ten times lower than "
          "the baseline, and are fine-tuned fully. Training runs for at most 30 epochs and stops after "
          "8 epochs without improvement in validation freshness macro-F1; the best epoch is kept. "
          "Seeds are fixed. Hardware was an Apple M3 laptop with 16 GB memory.")
    doc.table(["Setting", "Value", "Why"], [
        ["Batch size", "32 (baseline 64)", "EfficientNet-B0 at 64 ran out of memory; checked in Section 5.3"],
        ["Peak learning rate", "0.0003 (baseline 0.003)",
         "Keep pretrained weights from drifting fast; checked in Section 5.3"],
        ["Weight decay", "0.01", "Common default; checked in Section 5.3"],
        ["Dropout", "0.2", "Default of the design; checked in Section 5.3"],
        ["Label smoothing", "0", "Smoothing 0.1 gave no gain"],
        ["Input size", "224", "160 gave no clear difference"],
        ["Epochs / patience", "30 / 8", "Stop on the reported metric"],
    ], "Reference settings.", widths=[1.5, 1.8, 3.2])

    doc.h2("4.5 Calibration, abstention and shelf life")
    doc.p("A single temperature T divides the freshness logits, p = softmax(z / T). T is chosen to "
          f"minimise the negative log-likelihood on validation (T = {ev['temperature']:.2f}). The app "
          "answers only when the largest probability reaches a threshold: the lowest value at which "
          "answered validation images were at least 80% correct "
          f"(threshold {ev['uncertain_threshold']:.2f}). Shelf life is a table on (produce, stage). "
          "Days since harvest come from the dataset; days remaining is our estimate, the first rotten "
          "day minus the current range.")
    doc.h2("4.6 Explanations")
    doc.p("Grad-CAM is implemented directly. For the chosen stage, the gradients of its score with "
          "respect to the last convolutional feature maps are averaged per channel, used as weights "
          "for those maps, summed, clipped at zero and enlarged to the input size.")
    doc.h2("4.7 Evaluation protocol")
    doc.p("The main metric is freshness macro-F1, the unweighted mean of the three per-class F1 "
          "scores. We also report accuracy beside the score of always guessing the largest class, "
          "precision and recall, one-vs-rest ROC-AUC and PR-AUC, and expected calibration error (ECE, "
          "10 bins). Intervals come from 2,000 bootstrap rounds that resample whole capture sessions, "
          "because photos within a session are not independent. The protocol was written down before "
          "the test split was read: the final recipe is the reference model, seed 42 is the served "
          "model, temperature and threshold come from validation, and the test split is evaluated for "
          "this fixed recipe only.")

    # ---------------------------------------------------------------- experiments
    doc.h1("5. Experiments and Results")
    doc.p("Sections 5.1 to 5.3 use the validation split; Sections 5.4 onwards use the test split or "
          "FruQ-DB. Each comparison run was done once. Validation F1 of a single model moves by about "
          "0.05 between epochs, so we treat smaller differences as noise.")

    doc.h2("5.1 Model comparison")
    doc.table(["Model", "Macro-F1", "Accuracy", "Params (M)", "CPU ms"], [
        [row["name"], f"{row['freshness_macro_f1']:.3f}", f"{row['freshness_accuracy']:.3f}",
         row["parameters_millions"],
         f"{next(v for k, v in bench.items() if row['name'].startswith(k))['median_ms']:.0f}"]
        for row in data["backbones"]],
        "Validation results of the three models. CPU time is for the model alone, 2 threads.")
    doc.figure(FIGURES / "backbones.png", "Scores and learning curves of the three models.")
    doc.p("The pretrained models are far ahead of the baseline. MobileNetV3-Large and EfficientNet-B0 "
          "are tied; we chose MobileNetV3 because it takes about half the CPU time per image. Both "
          "overfit quickly, with train F1 well above validation F1.")

    doc.h2("5.2 Ablations")
    doc.table(["Variant", "Macro-F1", "Change"], [
        [row["label"], f"{row['freshness_macro_f1']:.3f}",
         "-" if row["run"] == "mobilenetv3" else f"{row['freshness_macro_f1'] - reference:+.3f}"]
        for row in data["ablations"]],
        "One change at a time from the reference (validation). * also uses learning rate 0.003.",
        widths=[4.0, 1.0, 1.0])
    doc.figure(FIGURES / "ablations.png", "Ablation scores.", width=6.0)
    doc.p(f"The split matters most: the random file split scores {leaky:.3f} against "
          f"{reference:.3f}. The two use different validation images, and the random split changes "
          "two things at once (augmented copies included and no session grouping), so we cannot say "
          "how much each contributes. Pretraining is the only model choice with an effect clearly "
          "above the noise. Removing augmentation, adding RandAugment, using 160 pixel inputs, label "
          "smoothing and dropping the produce head all stay within 0.013 of the reference. The frozen "
          "backbone is lower but still within the noise.")

    doc.h2("5.3 Hyperparameters")
    tuned = [row for row in data["tuning"] if row["run"] != "mobilenetv3"]
    doc.table(["Setting changed", "Macro-F1", "Change", "Recall fresh / semi / rotten"], [
        [row["label"], f"{row['freshness_macro_f1']:.3f}",
         "-" if row["run"] == "mobilenetv3" else f"{row['freshness_macro_f1'] - reference:+.3f}",
         " / ".join(f"{row['recall'][s]:.2f}" for s in STAGES)]
        for row in data["tuning"]],
        "Hyperparameter runs (validation).", widths=[2.9, 0.9, 0.8, 1.9])
    doc.figure(FIGURES / "tuning.png", "Hyperparameter runs.", width=6.0)
    best = max(tuned, key=lambda r: r["freshness_macro_f1"])
    worst = min(tuned, key=lambda r: r["freshness_macro_f1"])
    spread = (best["freshness_macro_f1"] - reference, worst["freshness_macro_f1"] - reference)
    within = all(abs(change) < 0.05 for change in spread)
    doc.p(f"The runs range from {worst['freshness_macro_f1']:.3f} ({worst['label']}) to "
          f"{best['freshness_macro_f1']:.3f} ({best['label']}). "
          + ("None differs from the reference by more than the noise level, so with one seed each "
             "these runs show no effect of the settings in the ranges tried. " if within else
             "At least one run differs from the reference by more than the noise level of one run; "
             "with one seed each this is a lead to repeat, not a finding. ")
          + "These runs were made after the test split had been read, so by a rule fixed beforehand "
            "the served model was not changed.")

    doc.h2("5.4 Test results")
    doc.table(["Measure", "Validation", "Test"], [
        ["Images", val["images"], test["images"]],
        ["Macro-F1, served model", f"{val['freshness']['macro_f1']:.3f}",
         f"{test['freshness']['macro_f1']:.3f}"],
        ["95% interval over sessions",
         f"{val['macro_f1_interval']['low']:.3f} to {val['macro_f1_interval']['high']:.3f}",
         f"{test['macro_f1_interval']['low']:.3f} to {test['macro_f1_interval']['high']:.3f}"],
        ["Macro-F1, mean of 3 seeds", f"{ev['seeds']['val']['macro_f1']['mean']:.3f}",
         f"{seeds['mean']:.3f}"],
        ["Accuracy", f"{val['freshness']['accuracy']:.3f}", f"{test['freshness']['accuracy']:.3f}"],
        ["Largest-class guess", f"{val['majority_class_accuracy']:.3f}",
         f"{test['majority_class_accuracy']:.3f}"],
    ], "Headline results of the final recipe.", widths=[2.6, 1.7, 1.7])
    doc.table(["Stage", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Images"], [
        [STAGES[stage], *(f"{row[key]:.3f}" for key in
                          ("precision", "recall", "f1", "roc_auc", "pr_auc")), row["support"]]
        for stage, row in test["freshness"]["per_class"].items()], "Test results per stage.")
    doc.figure(FIGURES / "confusion_freshness.png", "Freshness confusion matrices.")
    doc.figure(FIGURES / "roc_pr.png", "ROC and precision-recall curves on test.")
    doc.p("Test and validation agree closely, so choosing the recipe on validation did not visibly "
          "inflate it. The intervals are wide because there are only 31 test sessions. Semi-fresh is "
          "the hard class: it is a transition between two stages and its boundary is set by labelling "
          "judgement. The model leans towards 'rotten', finding most rotten items at the cost of "
          "precision. No rotten test image was called fresh.")
    doc.figure(FIGURES / "seeds.png", "Seed-to-seed variation against session uncertainty.", width=5.5)

    doc.h2("5.5 By produce type")
    doc.figure(FIGURES / "per_produce.png", "Test freshness accuracy and produce recall by type.")
    doc.p(f"Produce type is almost always right (macro-F1 {test['produce']['macro_f1']:.3f}), while "
          "freshness accuracy ranges from 40% (cucumber) and 41% (pineapple) to 96% (bittermelon). "
          "Both heads together are right, and so is the shelf-life lookup, for "
          f"{test['shelf_life_lookup_accuracy']:.1%} of test images. Each produce-stage cell has few "
          "sessions, so the per-type numbers are rough.")

    doc.h2("5.6 Calibration and abstention")
    doc.figure(FIGURES / "reliability.png", "Reliability before and after temperature scaling.", width=5.5)
    doc.figure(FIGURES / "coverage.png", "Answered share and accuracy against the threshold.")
    doc.p(f"The raw model is overconfident. Temperature scaling lowers test ECE from "
          f"{test['calibration_before']['ece']:.3f} to {test['calibration_after']['ece']:.3f}. At the "
          f"fixed threshold the app answers {test['at_threshold']['coverage']:.0%} of test images, with "
          f"{test['at_threshold']['accuracy']:.0%} accuracy, against "
          f"{test['freshness']['accuracy']:.0%} when it answers everything. Raising the threshold "
          "further gains little on validation: some errors are made with high confidence.")

    doc.h2("5.7 What the model looks at")
    doc.figure(FIGURES / "tsne.png", "t-SNE of test embeddings, one panel per produce type.")
    doc.figure(FIGURES / "gradcam_correct.png",
               "Grad-CAM on correct predictions (photos: AgriFreshNET, CC BY 4.0).", width=6.0)
    doc.figure(FIGURES / "gradcam_failures.png",
               "Grad-CAM on failures (photos: AgriFreshNET, CC BY 4.0).", width=6.0)
    doc.p("Embeddings separate mainly by produce type; within a type the stages come apart for some "
          "(banana, bittermelon) and overlap for others (eggplant). In the examples viewed the heat "
          "sits on the produce rather than the cloth, including in failures, which suggests the errors "
          "come from judging the stage and not from looking elsewhere. This is a visual check of a few "
          "images, not proof that the background is ignored.")

    doc.h2("5.8 A second dataset")
    primary = cross["primary"]
    doc.table(["Same four produce types", "Our test split", "FruQ-DB"], [
        ["Images", "457", f"{primary['images']:,}"],
        ["Macro-F1, served model", "0.706", f"{primary['freshness']['macro_f1']:.3f}"],
        ["Macro-F1, mean of 3 seeds", "-", f"{cross['seeds_macro_f1']['mean']:.3f}"],
        ["Accuracy, served model", "0.742", f"{primary['freshness']['accuracy']:.3f}"],
    ], "Banana, cucumber, papaya and tomato. 'Mild' is read as semi-fresh.", widths=[2.6, 1.7, 1.7])
    doc.figure(FIGURES / "fruq_comparison.png", "Per type: our test split against FruQ-DB.")
    doc.figure(FIGURES / "fruq_confusion.png", "FruQ-DB confusion matrix, served model.", width=4.5)
    doc.p("The trained models were applied unchanged. Semi-fresh almost disappears (recall "
          f"{primary['freshness']['per_class']['semi_fresh']['recall']:.3f}); most 'mild' frames are "
          "called fresh. Even produce type fails: papaya is never recognised. The served seed is the "
          "best of the three here, so the mean is the fairer figure. The 'uncertain' output does not "
          f"help: it answers {primary['at_threshold']['coverage']:.0%} of frames and only "
          f"{primary['at_threshold']['accuracy']:.0%} of those are right. Possible reasons, which this "
          "experiment does not separate, are other varieties, several or cut items in one frame, "
          "studio backgrounds and a different meaning of 'mild'. The frames come from a small number "
          "of time-lapse videos, so the numbers are a warning about transfer rather than a precise "
          "estimate.")

    doc.h2("5.9 Deployment")
    doc.p("A trained run is turned into a model package holding the weights, the temperature and the "
          "threshold, the last two fitted during packaging. A FastAPI server exposes /predict, "
          "/metrics, /models and /health and serves a React interface with three pages. Uploads are "
          "limited to 10 MB and 50 megapixels, phone rotation tags are applied and photos are not "
          "stored. There is no public retraining endpoint, as anyone could use it to spend compute; "
          "retraining is a command.")
    doc.figure(SHOTS / "predict.png", "The Predict page (photo: AgriFreshNET, CC BY 4.0).", width=5.2)
    doc.figure(SHOTS / "results.png", "The Results page.", width=5.2)
    doc.p("We checked that the application computes what was evaluated: all 881 test photos sent "
          "through its inference code gave the same stage and produce type as the evaluation, with "
          "confidences within 0.00005. One photo takes a median of 125 ms on the laptop CPU, from "
          "decoded image to finished heatmap.")
    cloud = cloud_run()
    doc.h2("5.10 Cloud pipeline")
    doc.p("The system was deployed on Google Cloud with the scripts in infra/. Cloud Build produced "
          "two container images. A Cloud Run job (4 vCPU, 8 GB, no GPU) read the dataset from a Cloud "
          "Storage bucket, checked its checksum, retrained the two heads on a frozen backbone, "
          "evaluated on validation, wrote metrics, figures and TensorBoard logs, and stored a model "
          f"package back in the bucket. It stopped after {cloud['epochs']} epochs of about "
          f"{cloud['seconds_per_epoch']:.0f} seconds and reached a validation macro-F1 of "
          f"{cloud['best']['freshness_macro_f1']:.3f}, in line with the frozen-backbone ablation "
          f"({ablations['abl_frozen']['freshness_macro_f1']:.3f}) and below full fine-tuning "
          f"({reference:.3f}). This package was therefore not promoted to the web service.")
    doc.p("The web app runs as a public Cloud Run service (2 vCPU, 2 GB, at most 2 instances) at "
          "https://freshness-web-500935390613.us-west1.run.app. For 60 randomly chosen test photos the "
          "deployed service returned the same stage, produce type and confidence as the evaluation, "
          "with a median server time of 97 ms per photo.")

    # ---------------------------------------------------------------- conclusion
    doc.h1("6. Conclusion")
    doc.p("A clean test score did not carry over. The same recipe appears almost perfect under a "
          f"random file split ({leaky:.3f}), reaches {test['freshness']['macro_f1']:.3f} when whole "
          f"capture sessions are held out, and about {cross['seeds_macro_f1']['mean']:.2f} on another "
          "dataset. Pretraining mattered; the other model and training choices we tried mostly did "
          "not, within the noise. Calibration and abstention helped on data like the training data and "
          "failed on data unlike it.")
    doc.p("Next steps would be photos from many more sessions, backgrounds and varieties; background "
          "replacement during training; repeated seeds for close comparisons; a check that rejects "
          "photos of unsupported objects; and a labelled set of the author's own phone photos, which "
          "this project has not yet tested.")

    doc.h1("Use of AI Tools")
    doc.p("The course permits AI tools. The code, the experiments and the draft of this report were "
          "produced with an AI assistant (Claude, Anthropic) working under the author's direction. "
          "The author chose the project, made the decisions recorded in the decision log, and "
          "reviewed the results.")

    doc.h1("References")
    for index, reference_text in enumerate(REFERENCES, 1):
        doc.p(f"[{index}] {reference_text}")
    doc.save(HERE / "report.docx")


REFERENCES = [
    "A. Kazi and S. P. Panda, \"Determining the freshness of fruits in the food industry by image "
    "classification using transfer learning,\" Multimedia Tools and Applications, 81(6), 7611-7624, "
    "2022. doi:10.1007/s11042-022-12150-5",
    "U. Amin, M. I. Shahzad, A. Shahzad, M. Shahzad, U. Khan and Z. Mahmood, \"Automatic fruits "
    "freshness classification using CNN and transfer learning,\" Applied Sciences, 13(14), 8087, "
    "2023. doi:10.3390/app13148087",
    "M. Mukhiddinov, A. Muminov and J. Cho, \"Improved classification approach for fruits and "
    "vegetables freshness based on deep learning,\" Sensors, 22(21), 8192, 2022. "
    "doi:10.3390/s22218192",
    "L. G. Fahad, S. F. Tahir, U. Rasheed, H. Saqib, M. Hassan and H. Alquhayz, \"Fruits and "
    "vegetables freshness categorization using deep learning,\" Computers, Materials & Continua, "
    "71(3), 5083-5098, 2022. doi:10.32604/cmc.2022.023357",
    "O. O. Abayomi-Alli, R. Damasevicius, S. Misra and A. Abayomi-Alli, \"FruitQ: a new dataset of "
    "multiple fruit images for freshness evaluation,\" Multimedia Tools and Applications, 83(4), "
    "11433-11460, 2023. doi:10.1007/s11042-023-16058-6. Data: https://zenodo.org/records/7224690",
    "S. Kapoor and A. Narayanan, \"Leakage and the reproducibility crisis in machine-learning-based "
    "science,\" Patterns, 4(9), 100804, 2023. doi:10.1016/j.patter.2023.100804",
    "R. Geirhos, J.-H. Jacobsen, C. Michaelis, R. Zemel, W. Brendel, M. Bethge and F. A. Wichmann, "
    "\"Shortcut learning in deep neural networks,\" Nature Machine Intelligence, 2(11), 665-673, 2020.",
    "B. Recht, R. Roelofs, L. Schmidt and V. Shankar, \"Do ImageNet classifiers generalize to "
    "ImageNet?\" Proc. ICML, PMLR 97, 5389-5400, 2019.",
    "J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li and L. Fei-Fei, \"ImageNet: a large-scale "
    "hierarchical image database,\" Proc. CVPR, 248-255, 2009.",
    "A. Howard et al., \"Searching for MobileNetV3,\" Proc. ICCV, 1314-1324, 2019.",
    "M. Tan and Q. V. Le, \"EfficientNet: rethinking model scaling for convolutional neural "
    "networks,\" Proc. ICML, 2019. arXiv:1905.11946",
    "R. Wightman, \"PyTorch Image Models,\" 2019. doi:10.5281/zenodo.4414861",
    "I. Loshchilov and F. Hutter, \"Decoupled weight decay regularization,\" Proc. ICLR, 2019. "
    "arXiv:1711.05101",
    "L. N. Smith and N. Topin, \"Super-convergence: very fast training of neural networks using "
    "large learning rates,\" arXiv:1708.07120.",
    "E. D. Cubuk, B. Zoph, J. Shlens and Q. V. Le, \"RandAugment: practical automated data "
    "augmentation with a reduced search space,\" arXiv:1909.13719.",
    "C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, \"On calibration of modern neural networks,\" "
    "Proc. ICML, PMLR 70, 1321-1330, 2017.",
    "R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh and D. Batra, \"Grad-CAM: visual "
    "explanations from deep networks via gradient-based localization,\" Proc. ICCV, 618-626, 2017.",
    "L. van der Maaten and G. Hinton, \"Visualizing data using t-SNE,\" Journal of Machine Learning "
    "Research, 9, 2579-2605, 2008.",
    "F. Risdin, H. Salauddin, T. A. Tufa and M. J. Hossain, \"AgriFreshNET freshness and shelf-life "
    "image dataset,\" Mendeley Data, v1, 2026. doi:10.17632/42m5tb7yv9.1",
]


if __name__ == "__main__":
    main()
