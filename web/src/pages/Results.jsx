import { useEffect, useState } from 'react';
import { Bars, BLUE, Confusion, Lines, Tile } from '../charts.jsx';
import { percent, score, title } from '../labels.js';

const GREY = '#7a7a7a';
const ORANGE = '#eb6834';
const MODEL_COLORS = ['#2a78d6', '#eb6834', '#1baf7a'];
const SPLITS = { test: 'Test', val: 'Validation', fruq: 'FruQ-DB (another dataset)' };

const FIGURES = [
  ['roc_pr', 'ROC and precision-recall curves, one stage against the rest'],
  ['reliability', 'Reliability before and after temperature scaling'],
  ['tsne', 't-SNE map of the test embeddings'],
  ['gradcam_correct', 'Grad-CAM on correct predictions'],
  ['gradcam_failures', 'Grad-CAM on failures'],
  ['seeds', 'Three seeds, with intervals over capture sessions'],
  ['fruq_comparison', 'Same produce types: our test split against FruQ-DB'],
  ['benchmark', 'CPU latency and model size'],
  ['class_composition', 'Original and augmented files in the dataset'],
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
  const test = evaluation.splits.test;
  const cross = evaluation.cross_dataset;
  const leaky = ablations?.find((row) => row.run === 'abl_random_split');

  return (
    <>
      <h1>How good is the model?</h1>
      <p className="lead">
        Freshness macro-F1 is the main score: the average over the three stages, from 0 to 1.
      </p>

      {test && (
        <div className="tiles">
          <Tile label="Test macro-F1 (served model)" value={score(test.freshness.macro_f1)}
            note={`95% interval ${test.macro_f1_interval.low.toFixed(2)} to ${test.macro_f1_interval.high.toFixed(2)}`} />
          <Tile label="Test macro-F1, mean of 3 seeds"
            value={score(evaluation.seeds.test.macro_f1.mean)}
            note={`${test.images} photos, ${test.macro_f1_interval.groups} capture sessions`} />
          {cross && (
            <Tile label="FruQ-DB macro-F1, mean of 3 seeds" value={score(cross.seeds_macro_f1.mean)}
              note={`${cross.produce.length} shared produce types`} />
          )}
          <Tile label="Calibration error on test (ECE)" value={score(test.calibration_after.ece)}
            note={`${score(test.calibration_before.ece)} before temperature scaling`} />
        </div>
      )}

      {test && leaky && cross && (
        <section className="card">
          <h2>The score depends on how you test</h2>
          <Bars wide rows={[
            { label: 'Random file split (leaky, validation)', value: leaky.freshness_macro_f1, color: ORANGE },
            { label: 'Split by capture session (test)', value: test.freshness.macro_f1 },
            { label: 'Another dataset, FruQ-DB (mean of 3 seeds)', value: cross.seeds_macro_f1.mean },
          ]} />
          <p className="muted">
            The dataset holds augmented copies and burst photos, so a random split tests on
            near-copies of training images. The three bars use different images: read them for
            direction and size, not as an exact difference.
          </p>
        </section>
      )}

      <BySplit evaluation={evaluation} />
      {backbones && <Backbones rows={backbones} benchmark={benchmark} />}
      {ablations && <Ablations rows={ablations} />}
      {tuning && <Tuning rows={tuning} />}

      <section className="card">
        <h2>More figures</h2>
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
    </>
  );
}

function BySplit({ evaluation }) {
  const available = Object.keys(SPLITS).filter((key) =>
    key === 'fruq' ? evaluation.cross_dataset : evaluation.splits[key]);
  const [choice, setChoice] = useState(available[0]);
  const result = choice === 'fruq' ? evaluation.cross_dataset.primary : evaluation.splits[choice];
  const { freshness, per_produce: perProduce } = result;
  const stages = evaluation.classes.freshness;

  return (
    <>
      <div className="filter">
        <label>
          Show results for{' '}
          <select value={choice} onChange={(event) => setChoice(event.target.value)}>
            {available.map((key) => <option key={key} value={key}>{SPLITS[key]}</option>)}
          </select>
        </label>
        <span className="muted">
          {result.images} images · accuracy {score(freshness.accuracy)} (always guessing the
          largest stage: {score(result.majority_class_accuracy)})
          {choice === 'fruq' && ' · served model only'}
        </span>
      </div>

      <section className="card">
        <h2>Freshness stages</h2>
        <div className="scroll">
          <table>
            <thead>
              <tr><th>Stage</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th>
                <th>PR-AUC</th><th>Images</th></tr>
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
        <h3>Confusion matrix (share of each true stage)</h3>
        <Confusion counts={freshness.confusion} labels={stages} showCounts />
      </section>

      <section className="card">
        <h2>By produce type</h2>
        <h3>Share of images with the right freshness stage</h3>
        <Bars rows={Object.entries(perProduce).map(([name, row]) => ({
          label: `${title(name)} (${row.images})`, value: row.freshness_accuracy,
          text: percent(row.freshness_accuracy),
        }))} />
        <h3>Share of images with the right produce type</h3>
        <Bars rows={Object.entries(perProduce).map(([name, row]) => ({
          label: title(name), value: row.produce_recall, text: percent(row.produce_recall),
        }))} />
        {result.produce && (
          <details>
            <summary>Produce confusion matrix</summary>
            <Confusion counts={result.produce.confusion} labels={evaluation.classes.produce} />
          </details>
        )}
      </section>

      <Threshold evaluation={evaluation} result={result} choice={choice} />
    </>
  );
}

function Threshold({ evaluation, result, choice }) {
  const fixed = evaluation.uncertain_threshold;
  const [value, setValue] = useState(fixed);
  const curve = result.coverage_curve;

  if (!curve) {
    const at = result.at_threshold;
    return (
      <section className="card">
        <h2>When the model says “uncertain”</h2>
        <p>
          At the fixed threshold of {percent(fixed)}, it answers {percent(at.coverage)} of FruQ-DB
          images and is right on {percent(at.accuracy)} of those. The rule that works on our own
          data does not protect against photos from elsewhere.
        </p>
      </section>
    );
  }

  const row = curve.reduce((best, r) =>
    (Math.abs(r.threshold - value) < Math.abs(best.threshold - value) ? r : best));

  return (
    <section className="card">
      <h2>When the model says “uncertain”</h2>
      <p>
        Below a confidence threshold the app gives no answer. The threshold is{' '}
        <strong>{percent(fixed)}</strong>, fixed on validation data.
      </p>
      <Lines
        xLabel="Threshold"
        ticks={[0, 0.2, 0.4, 0.6, 0.8]}
        formatX={percent}
        mark={fixed}
        markLabel="used by the app"
        series={[
          { name: 'Share answered', color: '#eb6834', points: curve.map((r) => [r.threshold, r.coverage]) },
          { name: 'Accuracy of answers', color: BLUE, points: curve.map((r) => [r.threshold, r.accuracy]) },
        ]}
      />
      <label className="slider">
        Try a threshold: {percent(value)}
        <input type="range" min="0" max="0.99" step="0.01" value={value}
          onChange={(event) => setValue(Number(event.target.value))} />
      </label>
      <p>
        At {percent(value)}, {SPLITS[choice].toLowerCase()} images answered:{' '}
        <strong>{percent(row.coverage)}</strong>; right among those:{' '}
        <strong>{row.accuracy == null ? '–' : percent(row.accuracy)}</strong>. This slider is for
        exploring and does not change the app.
      </p>
    </section>
  );
}

function Backbones({ rows, benchmark }) {
  const timing = (name) => Object.entries(benchmark?.models ?? {})
    .find(([key]) => name.startsWith(key))?.[1];

  return (
    <section className="card">
      <h2>Models compared (validation)</h2>
      <div className="scroll">
        <table>
          <thead>
            <tr><th>Model</th><th>Macro-F1</th><th>Accuracy</th><th>Parameters</th>
              <th>CPU time per image</th><th>Best epoch</th></tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.run}>
                <th scope="row">{row.name}</th>
                <td>{score(row.freshness_macro_f1)}</td>
                <td>{score(row.freshness_accuracy)}</td>
                <td>{row.parameters_millions} M</td>
                <td>{timing(row.name) ? `${timing(row.name).median_ms.toFixed(0)} ms` : '–'}</td>
                <td>{row.best_epoch} of {row.epochs_run}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted">CPU time: model only, on an Apple M3 laptop with 2 threads.</p>
      <h3>Validation macro-F1 while training</h3>
      <Lines
        xLabel="Epoch"
        ticks={[1, 5, 10, 15, 20, 25, 30]}
        series={rows.map((row, index) => ({
          name: row.name,
          color: MODEL_COLORS[index % MODEL_COLORS.length],
          points: row.val_f1_by_epoch.map((y, i) => [i + 1, y]),
        }))}
      />
    </section>
  );
}

/** One-change-at-a-time runs, each shown with its difference from the reference. */
function Study({ heading, rows, children }) {
  const reference = rows.find((row) => row.run === 'mobilenetv3')?.freshness_macro_f1;
  return (
    <section className="card">
      <h2>{heading}</h2>
      <Bars wide rows={rows.map((row) => {
        const change = row.freshness_macro_f1 - reference;
        return {
          label: row.label ?? row.run,
          value: row.freshness_macro_f1,
          color: row.run === 'mobilenetv3' ? GREY : row.run === 'abl_random_split' ? ORANGE : BLUE,
          text: row.run === 'mobilenetv3'
            ? score(row.freshness_macro_f1)
            : `${score(row.freshness_macro_f1)} (${change >= 0 ? '+' : ''}${change.toFixed(3)})`,
        };
      })} />
      <p className="muted">{children} One seed each; differences under about 0.05 are within noise.</p>
    </section>
  );
}

function Ablations({ rows }) {
  return (
    <Study heading="Ablations: one change at a time (validation)" rows={rows}>
      Reference: MobileNetV3-Large with a freshness head and a produce head. * learning rate 0.003
      instead of 0.0003. The random split is scored on its own, leaky validation set.
    </Study>
  );
}

function Tuning({ rows }) {
  return (
    <Study heading="Hyperparameters (validation)" rows={rows}>
      The served model is the reference. That was fixed before these runs, because the test split
      had already been read.
    </Study>
  );
}
