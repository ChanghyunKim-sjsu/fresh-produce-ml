import { useEffect, useRef, useState } from 'react';
import { Bars } from '../charts.jsx';
import { PRODUCE, STAGES, percent, title } from '../labels.js';
import { reducedMotion, useCountUp } from '../motion.js';
import { More } from '../ui.jsx';

const ACCEPTED = 'image/jpeg,image/png,image/webp';
// A fast answer would only make the scan flicker, so it is shown at least this long.
const MIN_SCAN_MS = 700;
const GREY = '#9a9a9a';

const wait = (ms) => new Promise((done) => { setTimeout(done, ms); });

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
  const input = useRef(null);
  const output = useRef(null);

  useEffect(() => () => state.preview && URL.revokeObjectURL(state.preview), [state.preview]);

  // On a phone the answer appears below the fold, so bring it into view.
  useEffect(() => {
    if (state.phase !== 'idle') {
      output.current.scrollIntoView({
        behavior: reducedMotion() ? 'auto' : 'smooth',
        block: 'start',
      });
    }
  }, [state.phase]);

  async function analyse(file) {
    if (!file) return;
    const request = ++latest.current; // an older, slower answer must not win
    const preview = URL.createObjectURL(file);
    setState({ phase: 'loading', preview });
    try {
      const [result] = await Promise.all([
        requestPrediction(file),
        wait(reducedMotion() ? 0 : MIN_SCAN_MS),
      ]);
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
      <div className="hero">
        <h1>How <span>fresh</span> is it?</h1>
        <p className="lead">
          Upload a photo of one fruit or vegetable. You get a plain answer (fresh, semi-fresh or
          rotten), roughly how many days it may have left, and a heatmap of what the model looked at.
        </p>
        <ol className="steps" aria-label="How it works">
          <li><b>1</b> Take a photo on a plain background</li>
          <li><b>2</b> Upload it below</li>
          <li><b>3</b> Read the answer</li>
        </ol>
        <ul className="chips" aria-label="Supported produce">
          {PRODUCE.map((name, i) => <li key={name} style={{ '--i': i }}>{title(name)}</li>)}
        </ul>
        <p className="muted">
          Only these eight are supported. Anything else still gets an answer, and that answer will
          be wrong.
        </p>
      </div>

      <label
        className={`dropzone${dragging ? ' dragging' : ''}${state.phase === 'idle' ? '' : ' small'}`}
        onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          analyse(event.dataTransfer.files[0]);
        }}
      >
        <input
          ref={input}
          type="file"
          accept={ACCEPTED}
          onChange={(event) => { analyse(event.target.files[0]); event.target.value = ''; }}
        />
        <svg className="camera" viewBox="0 0 24 24" aria-hidden="true">
          <path d="M4 8h3l1.6-2.4h6.8L17 8h3a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z" />
          <circle cx="12" cy="13" r="3.6" />
        </svg>
        <strong>Choose a photo</strong>
        <span>or drop it here (JPEG, PNG or WebP, up to 10 MB). It is not stored.</span>
      </label>

      <div ref={output} className="output" aria-live="polite">
        {state.phase === 'loading' && (
          <div className="card scanning">
            <div className="scan"><img src={state.preview} alt="Your upload" /></div>
            <p>Looking at the photo…</p>
          </div>
        )}
        {state.phase === 'error' && <p className="card error" role="alert">{state.message}</p>}
        {state.phase === 'done' && <Result result={state.result} />}
      </div>

      {state.phase === 'error' && (
        <img className="preview" src={state.preview} alt="Your upload" />
      )}
      {(state.phase === 'done' || state.phase === 'error') && (
        <button type="button" className="again" onClick={() => input.current.click()}>
          Try another photo
        </button>
      )}
    </>
  );
}

/** The confidence as a ring that fills up. */
function Ring({ value, color, label }) {
  const shown = useCountUp(value);
  return (
    <div className="ring" role="img" aria-label={`${label} ${percent(value)}`}>
      <svg viewBox="0 0 36 36">
        {/* A radius of 15.9155 makes the circle 100 units long. */}
        <circle cx="18" cy="18" r="15.9155" className="rail" />
        <circle cx="18" cy="18" r="15.9155" stroke={color} strokeDasharray={`${shown * 100} 100`} />
      </svg>
      <strong>{percent(shown)}</strong>
      <span>{label}</span>
    </div>
  );
}

/** The photo and the heatmap on top of each other, with a divider to drag. */
function Compare({ photo, heat }) {
  const [chosen, setChosen] = useState(null);
  // Until it is touched, the divider sweeps in once to show that it moves.
  const sweep = useCountUp(50, true, 1400);
  const at = chosen ?? 100 - sweep;

  return (
    <div className="compare">
      <img src={photo} alt="The photo as the model received it" />
      <img
        className="heat"
        src={heat}
        alt="Heatmap of the regions behind the stage"
        style={{ clipPath: `inset(0 0 0 ${at}%)` }}
      />
      <span className="divider" style={{ left: `${at}%` }} aria-hidden="true" />
      <span className="tag left">Photo</span>
      <span className="tag right">Grad-CAM</span>
      <input
        type="range"
        min="0"
        max="100"
        value={Math.round(at)}
        aria-label="Compare the photo with the heatmap"
        onChange={(event) => setChosen(Number(event.target.value))}
      />
    </div>
  );
}

/** One sentence in everyday words for each outcome. */
function sayIt({ sure, label, produce, days }) {
  if (!sure) return 'The model is not sure about this one.';
  const name = title(produce).toLowerCase();
  const left = days ? `${days.join(' to ')} days` : null;
  if (label === 'fresh') return `This ${name} looks fresh${left ? `, with about ${left} left.` : '.'}`;
  if (label === 'semi_fresh') {
    return `This ${name} is starting to age${left ? `. Plan to use it within ${days[1]} days.` : '.'}`;
  }
  return `This ${name} looks spoiled.`;
}

function Result({ result }) {
  const { status, freshness, produce, shelf_life: shelf, track_record: record } = result;
  const sure = status === 'ok';
  const stage = STAGES[freshness.label];
  const color = sure ? stage.color : GREY;
  const rotten = freshness.label === 'rotten';
  const days = shelf && !rotten ? shelf.days_remaining : null;

  return (
    <section className="card result" style={{ '--stage': color }}>
      <figure className="result-photo">
        <Compare photo={result.images.input} heat={result.images.gradcam} />
        <figcaption>
          Drag to compare. Warmer areas pushed towards “{stage.name}”
          {!sure && ' (the best guess)'}.
        </figcaption>
      </figure>

      <div className="result-main">
        <div className="summary">
          <Ring
            value={freshness.confidence}
            color={color}
            label={sure ? 'confidence' : 'best guess'}
          />
          <div>
            <h2 className="verdict">
              {sure ? `${stage.name} ${title(produce.label).toLowerCase()}` : 'Uncertain'}
            </h2>
            <p className="said">
              {sayIt({ sure, label: freshness.label, produce: produce.label, days })}
            </p>
          </div>
        </div>

        {!sure && (
          <p className="notice">
            {result.threshold == null
              ? 'This model has no confidence level at which it can be trusted.'
              : `The best guess has ${percent(freshness.confidence)} confidence; ` +
                `at least ${percent(result.threshold)} is needed to answer.`}{' '}
            Try a closer photo of a single item on a plain background.
          </p>
        )}

        {shelf && (
          <div className="days">
            <div>
              <span className="muted">Days left (our estimate)</span>
              <strong>{rotten ? 'None' : shelf.days_remaining.join(' to ')}</strong>
            </div>
            <div>
              <span className="muted">Typical days since harvest</span>
              <strong>{shelf.days_since_harvest.join(' to ')}</strong>
            </div>
          </div>
        )}

        {sure && record && record.freshness_accuracy < 0.6 && (
          <p className="notice">
            Be careful: on our test photos of {title(produce.label).toLowerCase()}, the freshness
            stage was right only {percent(record.freshness_accuracy)} of the time.
          </p>
        )}

        <More summary="How sure is it about each stage?">
          <Bars rows={Object.entries(STAGES).map(([key, { name, color: bar }]) => ({
            label: name,
            value: freshness.probabilities[key],
            text: percent(freshness.probabilities[key]),
            color: bar,
          }))} />
          <p className="muted">
            Produce type: {title(produce.label)} ({percent(produce.confidence)} sure).
          </p>
        </More>

        <More summary="How reliable is this model?">
          {record ? (
            <p>
              On our test photos of {title(produce.label).toLowerCase()}, the freshness stage was
              right {percent(record.freshness_accuracy)} of the time ({record.images} photos from
              the same dataset as training; expect worse on yours).
            </p>
          ) : (
            <p>No track record is available for this produce type.</p>
          )}
          <p className="muted">
            Model {result.model_version}, {Math.round(result.inference_ms)} ms on the server. A
            study project: never use it to decide whether food is safe to eat.
          </p>
        </More>
      </div>
    </section>
  );
}
