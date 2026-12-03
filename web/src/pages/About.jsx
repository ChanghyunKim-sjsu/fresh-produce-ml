import { marked } from 'marked';
// One source for the app, the repository and the report. The file is part of
// this project, so rendering it as HTML is safe.
import parameters from '../../../docs/why_these_parameters.md?raw';

const DOCS = 'https://github.com/ChanghyunKim-sjsu/fresh-produce-ml/blob/main/docs/crisp-dm';

const PHASES = [
  ['Business understanding', '01_business_understanding.md', 'Estimate freshness from a phone photo, and report honestly how far it works.'],
  ['Data understanding', '02_data_understanding.md', 'Found shipped augmented copies, burst photos and label conflicts.'],
  ['Data preparation', '03_data_preparation.md', 'Kept 5,174 original photos and split them by capture session.'],
  ['Modeling', '04_modeling.md', 'Compared three models, then changed one factor at a time.'],
  ['Evaluation', '05_evaluation.md', 'Test split, calibration, Grad-CAM and a second dataset.'],
  ['Deployment', '06_deployment.md', 'This web app: a Python API serving the page you are reading.'],
];

export default function About() {
  return (
    <>
      <h1>About this project</h1>
      <p className="lead">
        A course project that classifies eight kinds of fruit and vegetable as fresh, semi-fresh or
        rotten, built from data preparation to a web app.
      </p>

      <section className="card">
        <h2>Inputs and outputs</h2>
        <dl>
          <dt>Input</dt><dd>One colour photo of one fruit or vegetable.</dd>
          <dt>Produce type</dt><dd>One of the eight supported kinds.</dd>
          <dt>Freshness stage</dt><dd>Fresh, semi-fresh or rotten, with a confidence; or “uncertain”.</dd>
          <dt>Shelf life</dt><dd>Typical days since harvest (from the dataset) and our estimate of days left.</dd>
          <dt>Grad-CAM</dt><dd>A heatmap of the areas that raised the score of the chosen stage.</dd>
        </dl>
      </section>

      <section className="card">
        <h2>Method: CRISP-DM</h2>
        <ol>
          {PHASES.map(([name, file, text]) => (
            <li key={file}><a href={`${DOCS}/${file}`}>{name}</a>: {text}</li>
          ))}
        </ol>
      </section>

      <section className="card">
        <h2>Limits</h2>
        <ul>
          <li>Trained mostly on photos against plain cloth; other settings are likely to do worse.</li>
          <li>On a second dataset the score fell sharply, and “uncertain” did not catch it.</li>
          <li>Not tested on our own phone photos or on things that are not produce.</li>
          <li>Never use it to decide whether food is safe to eat.</li>
        </ul>
      </section>

      <section className="card">
        <h2>Data</h2>
        <ul>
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
      </section>

      <section className="card scroll" dangerouslySetInnerHTML={{ __html: marked.parse(parameters) }} />
    </>
  );
}
