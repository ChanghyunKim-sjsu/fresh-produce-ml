import { useEffect, useState } from 'react';
import About from './pages/About.jsx';
import Predict from './pages/Predict.jsx';
import Results from './pages/Results.jsx';

const PAGES = {
  predict: { title: 'Predict', component: Predict },
  results: { title: 'Results', component: Results },
  about: { title: 'About', component: About },
};

// Three pages do not need a routing library: the address after "#" picks one.
const pageFromAddress = () => {
  const name = window.location.hash.replace('#/', '');
  return name in PAGES ? name : 'predict';
};

export default function App() {
  const [page, setPage] = useState(pageFromAddress);

  useEffect(() => {
    const follow = () => setPage(pageFromAddress());
    window.addEventListener('hashchange', follow);
    return () => window.removeEventListener('hashchange', follow);
  }, []);

  return (
    <>
      <header>
        <a className="brand" href="#/predict">Fresh Produce Freshness</a>
        <nav>
          {Object.entries(PAGES).map(([name, { title }]) => (
            <a key={name} href={`#/${name}`} aria-current={name === page ? 'page' : undefined}>
              {title}
            </a>
          ))}
        </nav>
      </header>
      <main>
        {/* Predict stays mounted so a result survives a visit to another page. */}
        {Object.entries(PAGES).map(([name, { component: Page }]) =>
          name === page || name === 'predict' ? (
            <div key={name} hidden={name !== page}><Page /></div>
          ) : null,
        )}
      </main>
      <footer>
        Course project. Not for food-safety decisions. Trained on the AgriFreshNET dataset
        (Risdin et al., CC BY 4.0). <a href="https://github.com/ChanghyunKim-sjsu/fresh-produce-ml">Source code</a>
      </footer>
    </>
  );
}
