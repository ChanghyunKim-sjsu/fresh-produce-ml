import { marked } from 'marked';
// One source for the app, the repository and the report. The file is part of
// this project, so rendering it as HTML is safe.
import parameters from '../../../docs/why_these_parameters.md?raw';
import { Plain } from '../ui.jsx';

const DOCS = 'https://github.com/ChanghyunKim-sjsu/fresh-produce-ml/blob/main/docs/crisp-dm';

const PHASES = [
  ['Business understanding', '01_business_understanding.md', 'Estimate freshness from a phone photo, and report honestly how far it works.'],
  ['Data understanding', '02_data_understanding.md', 'Found shipped augmented copies, burst photos and label conflicts.'],
  ['Data preparation', '03_data_preparation.md', 'Kept 5,174 original photos and split them by capture session.'],
  ['Modeling', '04_modeling.md', 'Compared three models, then changed one factor at a time.'],
  ['Evaluation', '05_evaluation.md', 'Test split, calibration, Grad-CAM and a second dataset.'],
  ['Deployment', '06_deployment.md', 'This web app: a Python API serving the page you are reading.'],
];

// The parameters document is split at its "###" headings so each group can fold.
// Each group gets a one-line plain summary; a heading without one shows none.
const SUMMARY = {
  'Problem and metric': 'What the model predicts and how we score it.',
  Data: 'Which photos we used and how we prepared them.',
  'Augmentation (training only)': 'How training photos are randomly changed so the model sees more variety.',
  Model: 'Which network we used and how it is built.',
  Training: 'How the model learns: speed, batch size and when to stop.',
  Confidence: 'How sure the model must be before it answers.',
  'What was not tuned': 'What we did not try.',
};

const [head, ...parts] = parameters.split('\n### ');
const INTRO = marked.parse(head.replace(/^## .*\n/, ''));
const GROUPS = parts.map((text) => {
  const [heading, ...rest] = text.split('\n');
  return { heading: heading.trim(), html: marked.parse(rest.join('\n')) };
});

/** A fold-out row: a title, an optional one-line summary, and the details inside. */
function Group({ heading, summary, children }) {
  return (
    <details className="group">
      <summary>
        <span>{heading}</span>
        {summary && <small>{summary}</small>}
      </summary>
      {children}
    </details>
  );
}

export default function About() {
  return (
    <>
      <h1>About this project</h1>
      <p className="lead">
        A course project that classifies eight kinds of fruit and vegetable as fresh, semi-fresh or
        rotten, built from data preparation to a web app.
      </p>

      <Plain title="The short version">
        <ul>
          <li>You upload a photo of one fruit or vegetable. The model says how fresh it looks and
            roughly how many days it may have left.</li>
          <li>It also shows a heatmap of where it looked, so you can check whether it looked at the
            fruit or at something else.</li>
          <li>It learned from photos, not from a sense of smell or touch. It is a study project and
            can be wrong, so never use it to decide whether food is safe to eat.</li>
        </ul>
      </Plain>

      <section className="card">
        <h2>What you get</h2>
        <dl>
          <dt>Input</dt><dd>One colour photo of one fruit or vegetable.</dd>
          <dt>Produce type</dt><dd>One of the eight supported kinds.</dd>
          <dt>Freshness stage</dt><dd>Fresh, semi-fresh or rotten, with a confidence; or “uncertain”.</dd>
          <dt>Shelf life</dt><dd>Typical days since harvest (from the dataset) and our estimate of days left.</dd>
          <dt>Grad-CAM</dt><dd>A heatmap of the areas that raised the score of the chosen stage.</dd>
        </dl>
      </section>

      <section className="card">
        <h2>Limits</h2>
        <ul>
          <li>Trained mostly on photos against plain cloth; other settings are likely to do worse.</li>
          <li>On a second dataset the score fell sharply, and “uncertain” did not catch it.</li>
          <li>The page works in a phone browser, and one photo of something that is not produce gave “uncertain”. We have not measured accuracy on our own phone photos, so treat that as one example, not a guarantee.</li>
          <li>Never use it to decide whether food is safe to eat.</li>
        </ul>
      </section>

      <section className="card">
        <h2>More about the project</h2>
        <Group heading="How it was built" summary="CRISP-DM, a standard six-step recipe for data projects.">
          <ol className="timeline">
            {PHASES.map(([name, file, text], i) => (
              <li key={file} style={{ '--i': i }}>
                <a href={`${DOCS}/${file}`}>{name}</a>: {text}
              </li>
            ))}
          </ol>
        </Group>
        <Group heading="Data sources and credits" summary="Where the photos come from.">
          <ul className="doc">
            <li>
              <a href="https://data.mendeley.com/datasets/42m5tb7yv9/1">AgriFreshNET Freshness and
              Shelf-Life Image Dataset</a> by Fouzia Risdin, Hafsha Salauddin, Tasniya Aziza Tufa and
              Md Jakir Hossain (CC BY 4.0). Training and testing.
            </li>
            <li>
              <a href="https://zenodo.org/records/7224690">FruQ-DB</a> by Abayomi-Alli and Damaševičius
              (CC BY 4.0). Cross-dataset test only.
            </li>
          </ul>
        </Group>
      </section>

      <section className="card">
        <h2>Why these parameters?</h2>
        <p>
          Every setting we chose is marked <strong>tested</strong> (we compared it with an
          alternative), <strong>reasoned</strong> (chosen for a stated reason) or{' '}
          <strong>default</strong> (a common value we did not tune). Open a group to see each
          choice and why.
        </p>
        <Group heading="How to read the scores in these tables" summary="Macro-F1 and what counts as noise.">
          <div className="doc" dangerouslySetInnerHTML={{ __html: INTRO }} />
        </Group>
        {GROUPS.map(({ heading, html }) => (
          <Group key={heading} heading={heading} summary={SUMMARY[heading]}>
            <div className="doc scroll" dangerouslySetInnerHTML={{ __html: html }} />
          </Group>
        ))}
      </section>
    </>
  );
}
