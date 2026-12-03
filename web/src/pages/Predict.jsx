import { useEffect, useRef, useState } from 'react';
import { PRODUCE, STAGES, percent, title } from '../labels.js';

const ACCEPTED = 'image/jpeg,image/png,image/webp';

async function requestPrediction(file) {
  const body = new FormData();
  body.append('file', file);
  const response = await fetch('/predict', { method: 'POST', body });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(data?.detail ?? `The server answered ${response.status}.`);
  }
  return data;
}

export default function Predict() {
  const [state, setState] = useState({ phase: 'idle' });
  const [dragging, setDragging] = useState(false);
  const latest = useRef(0);

  useEffect(() => () => state.preview && URL.revokeObjectURL(state.preview), [state.preview]);

  async function analyse(file) {
    if (!file) return;
    const request = ++latest.current; // an older, slower answer must not win
    const preview = URL.createObjectURL(file);
    setState({ phase: 'loading', preview });
    try {
      const result = await requestPrediction(file);
      if (request === latest.current) setState({ phase: 'done', preview, result });
    } catch (error) {
      if (request === latest.current) {
        const message = error instanceof TypeError ? 'Could not reach the server.' : error.message;
        setState({ phase: 'error', preview, message });
      }
    }
  }

  return (
    <>
      <h1>How fresh is it?</h1>
      <p className="lead">
        Upload a photo of one fruit or vegetable. The model estimates the freshness stage and the
        typical shelf life, and shows which part of the photo drove the answer.
      </p>
      <p>
        <strong>Supported:</strong> {PRODUCE.map(title).join(', ')}. Anything else still gets an
        answer, and that answer will be wrong.
      </p>

      <label
        className={`dropzone${dragging ? ' dragging' : ''}`}
        onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          analyse(event.dataTransfer.files[0]);
        }}
      >
        <input
          type="file"
          accept={ACCEPTED}
          onChange={(event) => { analyse(event.target.files[0]); event.target.value = ''; }}
        />
        <strong>Choose a photo</strong>
        <span>or drop it here (JPEG, PNG or WebP, up to 10 MB). It is not stored.</span>
      </label>

      <div aria-live="polite">
        {state.phase === 'loading' && <p className="card">Analysing the photo…</p>}
        {state.phase === 'error' && <p className="card error" role="alert">{state.message}</p>}
        {state.phase === 'done' && <Result result={state.result} />}
      </div>

      {state.preview && state.phase !== 'done' && (
        <img className="preview" src={state.preview} alt="Your upload" />
      )}
    </>
  );
}

function Result({ result }) {
  const { status, freshness, produce, shelf_life: shelf, track_record: record } = result;
  const sure = status === 'ok';
  const stage = STAGES[freshness.label];

  return (
    <section className="card result">
      <div>
        <h2 className="verdict">
          <span className="dot" style={{ background: sure ? stage.color : '#9a9a9a' }} />
          {sure ? `${stage.name} ${title(produce.label).toLowerCase()}` : 'Uncertain'}
        </h2>
        {sure ? (
          <p>Confidence {percent(freshness.confidence)}.</p>
        ) : (
          <p className="notice">
            {result.threshold == null
              ? 'This model has no confidence level at which it can be trusted.'
              : `The best guess has ${percent(freshness.confidence)} confidence; ` +
                `at least ${percent(result.threshold)} is needed to answer.`}{' '}
            Try a closer photo of a single item on a plain background.
          </p>
        )}

        <h3>Freshness stage</h3>
        <ul className="bars">
          {Object.entries(STAGES).map(([key, { name, color }]) => (
            <li key={key}>
              <span>{name}</span>
              <span className="track">
                <span style={{ width: percent(freshness.probabilities[key]), background: color }} />
              </span>
              <span className="number">{percent(freshness.probabilities[key])}</span>
            </li>
          ))}
        </ul>

        <h3>Produce type</h3>
        <p>{title(produce.label)} ({percent(produce.confidence)})</p>

        {shelf && (
          <>
            <h3>Shelf life (typical values for this type and stage)</h3>
            <dl>
              <dt>Days since harvest</dt>
              <dd>{shelf.days_since_harvest.join(' to ')}</dd>
              <dt>Days left (our estimate)</dt>
              <dd>
                {freshness.label === 'rotten' ? 'None' : shelf.days_remaining.join(' to ')}
              </dd>
            </dl>
          </>
        )}

        {sure && record && (
          <p className={record.freshness_accuracy < 0.6 ? 'notice' : 'muted'}>
            Track record: on our test photos of {title(produce.label).toLowerCase()}, the freshness
            stage was right {percent(record.freshness_accuracy)} of the time ({record.images} photos
            from the same dataset as training; expect worse on yours).
          </p>
        )}
      </div>

      <div>
        <div className="pair">
          <figure>
            <img src={result.images.input} alt="The photo as the model received it" />
            <figcaption>What the model saw</figcaption>
          </figure>
          <figure>
            <img src={result.images.gradcam} alt="Heatmap of the regions behind the stage" />
            <figcaption>
              Grad-CAM: warmer areas pushed towards “{stage.name}”{!sure && ' (the best guess)'}
            </figcaption>
          </figure>
        </div>
        <p className="muted">
          Model {result.model_version}, {Math.round(result.inference_ms)} ms on the server.
        </p>
      </div>
    </section>
  );
}
