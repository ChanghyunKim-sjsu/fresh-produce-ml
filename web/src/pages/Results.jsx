import { useEffect, useState } from 'react';
import { Bars, BLUE, Confusion, Lines, Tile } from '../charts.jsx';
import { percent, score, STAGES, title } from '../labels.js';
import { More, Plain, Tabs } from '../ui.jsx';

const GREY = '#7a7a7a';
const VIOLET = '#8a5cd0';
const MODEL_COLORS = ['#2a78d6', VIOLET, '#555555'];
const SPLITS = { test: 'Test', val: 'Validation', fruq: 'FruQ-DB (another dataset)' };

const TABS = [
  { id: 'overview', label: 'Overview' },
  { id: 'stages', label: 'Stages & produce' },
  { id: 'uncertainty', label: 'Uncertainty' },
  { id: 'models', label: 'Models & tuning' },
  { id: 'figures', label: 'Figures' },
];

const FIGURES = [
  ['roc_pr', 'How well each stage is told apart from the others (ROC and precision-recall curves)'],
  ['reliability', 'Is “80% sure” right 80% of the time? Before and after correcting the confidence'],
  ['tsne', 'A map of what the model sees: similar photos sit close together (t-SNE)'],
  ['gradcam_correct', 'Where the model looked when it was right (Grad-CAM)'],
  ['gradcam_failures', 'Where the model looked when it was wrong (Grad-CAM)'],
  ['seeds', 'Repeating training three times: how much the score moves'],
  ['fruq_comparison', 'Same produce types: our test photos against another dataset (FruQ-DB)'],
  ['benchmark', 'How fast each model runs on a laptop CPU, and how big it is'],
  ['class_composition', 'The dataset: original photos and the augmented copies it ships with'],
];

const WORDS = [
  ['Accuracy', 'Out of 100 photos, how many the model got right.'],
  ['Macro-F1', 'Our main score, from 0 to 1. It scores Fresh, Semi-fresh and Rotten one by one and averages them, so no stage can be ignored. Random guessing scores around 0.3; 1 is perfect.'],
  ['Precision', 'When the model says “Rotten”, how often it is right.'],
  ['Recall', 'Of all the truly rotten photos, how many the model finds.'],
  ['ROC-AUC, PR-AUC', 'How well the model ranks a stage above the others. Closer to 1 is better.'],
  ['Confusion matrix', 'A table of what the model said against what was true. A strong diagonal means few mix-ups.'],
  ['Calibration (ECE)', 'Whether “80% sure” really means right 80% of the time. Lower is better; 0 is perfect.'],
  ['Capture session', 'Photos of one object taken in a row. They stay together in training or in testing, so the model is never tested on near-copies.'],
  ['Leaky split', 'A random split that puts near-copies of a photo on both sides. The score looks great and means little.'],
  ['Seed', 'The random starting point of a training run. Different seeds give slightly different scores.'],
  ['Grad-CAM', 'A heatmap of the parts of a photo that pushed the model towards its answer.'],
];

export default function Results() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetch('/metrics')
      .then((response) => {
        if (!response.ok) throw new Error('No evaluation results on the server.');
        return response.json();
      })
      .then(setData)
      .catch((problem) => setError(problem.message));
  }, []);

  if (error) return <p className="card error" role="alert">{error}</p>;
  if (!data) return <p className="card">Loading results…</p>;
  return <Dashboard {...data} />;
}

function Dashboard({ evaluation, backbones, ablations, tuning, benchmark }) {
  const available = Object.keys(SPLITS).filter((key) =>
    key === 'fruq' ? evaluation.cross_dataset : evaluation.splits[key]);
  const [choice, setChoice] = useState(available[0]);
  const result = choice === 'fruq' ? evaluation.cross_dataset.primary : evaluation.splits[choice];
  const picker = (
    <SplitPicker available={available} choice={choice} onChange={setChoice} result={result} />
  );

  return (
    <>
      <h1>How good is the model?</h1>
      <p className="lead">
        The short version comes first. Every section has a “details” button for the technical
        numbers.
      </p>
      <Tabs page="results" tabs={TABS} render={(tab) => {
        if (tab === 'overview') return <Overview evaluation={evaluation} ablations={ablations} />;
        if (tab === 'stages') return <Stages evaluation={evaluation} result={result} picker={picker} />;
        if (tab === 'uncertainty') {
          return <Threshold evaluation={evaluation} result={result} choice={choice} picker={picker} />;
        }
        if (tab === 'models') {
          return (
            <>
              {backbones && <Backbones rows={backbones} benchmark={benchmark} />}
              {ablations && <Ablations rows={ablations} />}
              {tuning && <Tuning rows={tuning} />}
            </>
          );
        }
        return <Figures />;
      }} />
    </>
  );
}

function Overview({ evaluation, ablations }) {
  const test = evaluation.splits.test;
  const cross = evaluation.cross_dataset;
  const leaky = ablations?.find((row) => row.run === 'abl_random_split');
  if (!test) return <p className="card">No test results on the server.</p>;

  const [weakest, weakRow] = Object.entries(test.freshness.per_class)
    .reduce((low, entry) => (entry[1].recall < low[1].recall ? entry : low));

  return (
    <>
      <Plain title="The short version">
        <ul>
          <li>
            On new photos from the same collection it names the freshness stage correctly{' '}
            <strong>{percent(test.freshness.accuracy)}</strong> of the time. Always guessing the
            most common stage would be right {percent(test.majority_class_accuracy)}.
          </li>
          {cross && (
            <li>
              On photos from <em>another</em> collection (FruQ-DB) it is right only{' '}
              <strong>{percent(cross.primary.freshness.accuracy)}</strong> of the time, and its
              “uncertain” answer does not protect against that. It works best on photos like the
              ones it learned from.
            </li>
          )}
          <li>
            {title(weakest)} is the hardest stage: the model finds{' '}
            {percent(weakRow.recall)} of the {title(weakest).toLowerCase()} photos.
          </li>
        </ul>
      </Plain>

      <div className="tiles">
        <Tile label="Main score on test photos" value={test.freshness.macro_f1}
          note={`Macro-F1 · 95% interval ${test.macro_f1_interval.low.toFixed(2)} to ${test.macro_f1_interval.high.toFixed(2)}`} />
        <Tile label="Average of 3 training runs" value={evaluation.seeds.test.macro_f1.mean}
          note={`Macro-F1 · ${test.images} photos, ${test.macro_f1_interval.groups} capture sessions`} />
        {cross && (
          <Tile label="Score on another dataset" value={cross.seeds_macro_f1.mean}
            note={`Macro-F1 · FruQ-DB, ${cross.produce.length} shared produce types`} />
        )}
        <Tile label="Confidence error (lower is better)" value={test.calibration_after.ece}
          note={`ECE · ${score(test.calibration_before.ece)} before the correction`} />
      </div>

      {leaky && cross && (
        <section className="card">
          <h2>The score depends on how you test</h2>
          <p>
            The same model looks near-perfect when it is tested on near-copies of its training
            photos, and much weaker on photos it has never seen. We report the honest middle bar.
          </p>
          <Bars wide rows={[
            { label: 'Random split (leaky: near-copies on both sides)', value: leaky.freshness_macro_f1, color: VIOLET },
            { label: 'Split by capture session (the honest test)', value: test.freshness.macro_f1 },
            { label: 'Another dataset, FruQ-DB (mean of 3 runs)', value: cross.seeds_macro_f1.mean },
          ]} />
          <More summary="Why the three bars are not an exact comparison">
            <p className="muted">
              The dataset holds augmented copies and burst photos, so a random split tests on
              near-copies of training images. The three bars use different images: read them for
              direction and size, not as an exact difference.
            </p>
          </More>
        </section>
      )}

      <More summary="What do these words mean?">
        <dl className="words">
          {WORDS.map(([word, meaning]) => (
            <div key={word}><dt>{word}</dt><dd>{meaning}</dd></div>
          ))}
        </dl>
      </More>
    </>
  );
}

function SplitPicker({ available, choice, onChange, result }) {
  return (
    <div className="filter">
      <label>
        Show results for{' '}
        <select value={choice} onChange={(event) => onChange(event.target.value)}>
          {available.map((key) => <option key={key} value={key}>{SPLITS[key]}</option>)}
        </select>
      </label>
      <span className="muted">
        {result.images} images
        {choice === 'fruq' && ' · served model only'}
      </span>
    </div>
  );
}

function Stages({ evaluation, result, picker }) {
  const { freshness, per_produce: perProduce } = result;
  const stages = evaluation.classes.freshness;

  return (
    <>
      {picker}
      <Plain>
        <p>
          The model is right about <strong>{percent(freshness.accuracy)}</strong> of the time here
          (always guessing the most common stage: {percent(result.majority_class_accuracy)}).
          Below, “found correctly” is the share of each true stage that it names right.
        </p>
      </Plain>

      <section className="card">
        <h2>Freshness stages</h2>
        <div className="scroll">
          <table>
            <thead>
              <tr><th>Stage</th><th>Found correctly</th><th>Right when it says so</th><th>Photos</th></tr>
            </thead>
            <tbody>
              {stages.map((stage) => {
                const row = freshness.per_class[stage];
                return (
                  <tr key={stage}>
                    <th scope="row">
                      <i className="dot" style={{ background: STAGES[stage].color }} aria-hidden="true" />
                      {title(stage)}
                    </th>
                    <td>{percent(row.recall)}</td>
                    <td>{percent(row.precision)}</td>
                    <td>{row.support}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <More summary="Show every metric (precision, recall, F1, ROC-AUC, PR-AUC)">
          <div className="scroll">
            <table>
              <thead>
                <tr><th>Stage</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th>
                  <th>PR-AUC</th><th>Photos</th></tr>
              </thead>
              <tbody>
                {stages.map((stage) => {
                  const row = freshness.per_class[stage];
                  return (
                    <tr key={stage}>
                      <th scope="row">{title(stage)}</th>
                      <td>{score(row.precision)}</td><td>{score(row.recall)}</td>
                      <td>{score(row.f1)}</td><td>{score(row.roc_auc)}</td>
                      <td>{score(row.pr_auc)}</td><td>{row.support}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </More>
      </section>

      <section className="card">
        <h2>Where it gets mixed up</h2>
        <p className="muted">
          Each row is the true stage. Read across to see what the model called it; darker means
          more photos. A strong diagonal means few mix-ups.
        </p>
        <Confusion counts={freshness.confusion} labels={stages} showCounts />
      </section>

      <section className="card">
        <h2>Which produce is easiest?</h2>
        <p className="muted">Share of photos whose freshness stage was right.</p>
        <Bars rows={Object.entries(perProduce).map(([name, row]) => ({
          id: name, label: `${title(name)} (${row.images})`, value: row.freshness_accuracy,
          text: percent(row.freshness_accuracy),
        }))} />
        <More summary="Can it tell which fruit or vegetable it is?">
          <p className="muted">Share of photos whose produce type was right.</p>
          <Bars rows={Object.entries(perProduce).map(([name, row]) => ({
            label: title(name), value: row.produce_recall, text: percent(row.produce_recall),
          }))} />
          {result.produce && (
            <>
              <h3>Produce confusion matrix</h3>
              <Confusion counts={result.produce.confusion} labels={evaluation.classes.produce} />
            </>
          )}
        </More>
      </section>
    </>
  );
}

function Threshold({ evaluation, result, choice, picker }) {
  const fixed = evaluation.uncertain_threshold;
  const [value, setValue] = useState(fixed);
  const curve = result.coverage_curve;

  if (!curve) {
    const at = result.at_threshold;
    return (
      <>
        {picker}
        <section className="card">
          <h2>When the model says “uncertain”</h2>
          <p>
            At the fixed threshold of {percent(fixed)}, it answers {percent(at.coverage)} of
            FruQ-DB photos and is right on {percent(at.accuracy)} of those. The rule that works on
            our own data does not protect against photos from elsewhere.
          </p>
        </section>
      </>
    );
  }

  const row = curve.reduce((best, r) =>
    (Math.abs(r.threshold - value) < Math.abs(best.threshold - value) ? r : best));

  return (
    <>
      {picker}
      <Plain>
        <p>
          When the model is not confident enough, it says “uncertain” instead of guessing. The more
          confidence we ask for, the fewer photos it answers, but the more of its answers are right.
          The app uses <strong>{percent(fixed)}</strong>.
        </p>
      </Plain>

      <section className="card">
        <h2>When the model says “uncertain”</h2>
        <Lines
          xLabel="Confidence needed to answer"
          ticks={[0, 0.2, 0.4, 0.6, 0.8]}
          formatX={percent}
          mark={fixed}
          markLabel="used by the app"
          series={[
            { name: 'Share of photos answered', color: VIOLET, points: curve.map((r) => [r.threshold, r.coverage]) },
            { name: 'Share of answers that are right', color: BLUE, points: curve.map((r) => [r.threshold, r.accuracy]) },
          ]}
        />
        <label className="slider">
          Try a different confidence level: {percent(value)}
          <input type="range" min="0" max="0.99" step="0.01" value={value}
            onChange={(event) => setValue(Number(event.target.value))} />
        </label>
        <p>
          At {percent(value)}, the model answers <strong>{percent(row.coverage)}</strong> of the{' '}
          {SPLITS[choice].toLowerCase()} photos and is right on{' '}
          <strong>{row.accuracy == null ? '–' : percent(row.accuracy)}</strong> of those answers.
        </p>
        <More summary="How the app's level was chosen">
          <p className="muted">
            {percent(fixed)} is the lowest confidence at which answered validation photos were 80%
            right, fixed on validation data before looking at the test split. This slider is for
            exploring and does not change the app.
          </p>
        </More>
      </section>
    </>
  );
}

function Backbones({ rows, benchmark }) {
  const timing = (name) => Object.entries(benchmark?.models ?? {})
    .find(([key]) => name.startsWith(key))?.[1];

  return (
    <section className="card">
      <h2>Three models compared</h2>
      <p>
        We trained a small network from scratch and two ready-made ones that had already learned
        from millions of everyday photos. The two ready-made ones scored about the same, so we
        used the faster one.
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr><th>Model</th><th>Score (macro-F1)</th><th>Accuracy</th><th>Size</th>
              <th>Time per photo</th></tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.run}>
                <th scope="row">{row.name}</th>
                <td>{score(row.freshness_macro_f1)}</td>
                <td>{score(row.freshness_accuracy)}</td>
                <td>{row.parameters_millions} M</td>
                <td>{timing(row.name) ? `${timing(row.name).median_ms.toFixed(0)} ms` : '–'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted">
        Validation split. Time is the model alone on an Apple M3 laptop with 2 threads. Size is
        the number of learned values, in millions.
      </p>
      <More summary="Show the score after every training round">
        <Lines
          xLabel="Training round (epoch)"
          ticks={[1, 5, 10, 15, 20, 25, 30]}
          series={rows.map((row, index) => ({
            name: row.name,
            color: MODEL_COLORS[index % MODEL_COLORS.length],
            points: row.val_f1_by_epoch.map((y, i) => [i + 1, y]),
          }))}
        />
        <p className="muted">
          Best round: {rows.map((row) => `${row.name} ${row.best_epoch} of ${row.epochs_run}`).join('; ')}.
        </p>
      </More>
    </section>
  );
}

/** One-change-at-a-time runs, each shown with its difference from the reference. */
function Study({ heading, lead, rows, children }) {
  const reference = rows.find((row) => row.run === 'mobilenetv3')?.freshness_macro_f1;
  return (
    <section className="card">
      <h2>{heading}</h2>
      <p>{lead}</p>
      <Bars wide rows={rows.map((row) => {
        const change = row.freshness_macro_f1 - reference;
        return {
          label: row.label ?? row.run,
          value: row.freshness_macro_f1,
          color: row.run === 'mobilenetv3' ? GREY : row.run === 'abl_random_split' ? VIOLET : BLUE,
          text: row.run === 'mobilenetv3'
            ? score(row.freshness_macro_f1)
            : `${score(row.freshness_macro_f1)} (${change >= 0 ? '+' : ''}${change.toFixed(3)})`,
        };
      })} />
      <More summary="Notes on this chart">
        <p className="muted">{children} One run each; differences under about 0.05 are within noise.</p>
      </More>
    </section>
  );
}

function Ablations({ rows }) {
  return (
    <Study
      heading="What matters? One change at a time"
      lead="We changed one thing at a time (no augmentation, smaller photos, no pretraining…) and compared with the grey reference. Gaps smaller than about 0.05 are just run-to-run noise. Pretraining is the one change that clearly matters."
      rows={rows}
    >
      Reference: MobileNetV3-Large with a freshness head and a produce head. * learning rate 0.003
      instead of 0.0003. The random split is scored on its own, leaky validation set (violet).
    </Study>
  );
}

function Tuning({ rows }) {
  return (
    <Study
      heading="Training settings"
      lead="The same idea for settings such as learning rate and dropout. None clearly beat the default, so the app keeps the default."
      rows={rows}
    >
      The served model is the reference. That was fixed before these runs, because the test split
      had already been read.
    </Study>
  );
}

function Figures() {
  return (
    <section className="card">
      <h2>The pictures behind the numbers</h2>
      <p className="muted">Click a figure to open it at full size.</p>
      <div className="gallery">
        {FIGURES.map(([name, caption]) => (
          <figure key={name}>
            <a href={`/figures/${name}.png`} target="_blank" rel="noreferrer">
              <img src={`/figures/${name}.png`} alt={caption} loading="lazy" />
            </a>
            <figcaption>{caption}</figcaption>
          </figure>
        ))}
      </div>
      <p className="muted">Photos in the Grad-CAM figures: AgriFreshNET, CC BY 4.0.</p>
    </section>
  );
}
