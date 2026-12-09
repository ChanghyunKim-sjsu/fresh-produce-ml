// Display names and the fixed colour of each freshness stage (same as the figures).
export const STAGES = {
  fresh: { name: 'Fresh', color: '#2f9e5b' },
  semi_fresh: { name: 'Semi-fresh', color: '#e8a317' },
  rotten: { name: 'Rotten', color: '#d64545' },
};

export const PRODUCE = [
  'banana', 'bittermelon', 'cucumber', 'eggplant', 'orange', 'papaya', 'pineapple', 'tomato',
];

export const title = (name) => STAGES[name]?.name ?? name.charAt(0).toUpperCase() + name.slice(1);

export const percent = (value) => `${Math.round(value * 100)}%`;

export const score = (value) => (value == null ? '–' : value.toFixed(3));
