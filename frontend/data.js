// data.js - mock dataset derived from real pipeline outputs in /results.
// Numbers are seeded from results/metrics.json, top_skills_per_category.csv,
// cooccurrence.csv, and skill_gaps.csv produced by pipeline.py.

export const PIPELINE_METRICS = {
  winnerModel: 'random_forest',
  models: [
    { name: 'random_forest',       macroF1: 0.690, accuracy: 0.756, top3: 0.925 },
    { name: 'linear_svm',          macroF1: 0.651, accuracy: 0.702, top3: 0.920 },
    { name: 'logistic_regression', macroF1: 0.620, accuracy: 0.665, top3: 0.895 },
    { name: 'keyword_baseline',    macroF1: 0.407, accuracy: 0.426, top3: null  },
  ],
  dataset: { train: 1737, val: 373, test: 373, categories: 24 },
  skillExtraction: { precision: 0.346, recall: 0.532, f1: 0.419 },
  skillOverlapAtK: { k: 10, macro: 0.264 },
  lastRun: '2026-04-27T17:41:08Z',
};

export const AGENTS = [
  {
    id: 'parser',
    name: 'Preprocessing Agent',
    code: 'P-01',
    status: 'idle',
    lastRunMs: 1240,
    throughput: 2483,
    confidence: 0.998,
    description: 'Normalizes raw resume text, redacts PII, splits 70/15/15.',
  },
  {
    id: 'extractor',
    name: 'Skill-Section Agent',
    code: 'S-02',
    status: 'idle',
    lastRunMs: 3180,
    throughput: 2483,
    confidence: 0.864,
    description: 'Detects skill sections via regex, falls back to vocabulary scan.',
  },
  {
    id: 'screener',
    name: 'Screening Agent',
    code: 'C-03',
    status: 'active',
    lastRunMs: 8420,
    throughput: 373,
    confidence: 0.756,
    description: 'TF-IDF + Random Forest classifier across 24 job categories.',
  },
  {
    id: 'miner',
    name: 'Skill Miner',
    code: 'M-04',
    status: 'idle',
    lastRunMs: 1860,
    throughput: 24,
    confidence: 0.842,
    description: 'Aggregates top skills, co-occurrence, gap analysis per role.',
  },
];

export const CATEGORIES_F1 = [
  ['DESIGNER',               0.941],
  ['BUSINESS-DEVELOPMENT',   0.914],
  ['AVIATION',               0.895],
  ['HR',                     0.895],
  ['CONSTRUCTION',           0.865],
  ['CHEF',                   0.857],
  ['INFORMATION-TECHNOLOGY', 0.837],
  ['FINANCE',                0.824],
  ['ACCOUNTANT',             0.810],
  ['ENGINEERING',            0.800],
  ['FITNESS',                0.778],
  ['ADVOCATE',               0.743],
  ['HEALTHCARE',             0.718],
  ['AGRICULTURE',            0.714],
  ['BANKING',                0.710],
  ['APPAREL',                0.696],
  ['TEACHER',                0.667],
  ['SALES',                  0.667],
  ['DIGITAL-MEDIA',          0.667],
  ['PUBLIC-RELATIONS',       0.649],
  ['CONSULTANT',             0.581],
  ['AUTOMOBILE',             0.333],
  ['ARTS',                   0.000],
  ['BPO',                    0.000],
];

export const TOP_SKILLS_PER_CATEGORY = {
  'INFORMATION-TECHNOLOGY': ['python', 'sql', 'aws', 'docker', 'linux', 'kubernetes', 'java', 'git', 'tableau', 'tensorflow'],
  'FINANCE':                ['accounting', 'tax', 'sap', 'budgeting', 'compliance', 'excel', 'auditing', 'payroll', 'quickbooks', 'leadership'],
  'HEALTHCARE':             ['clinical', 'nursing', 'patient care', 'compliance', 'training', 'phlebotomy', 'communication', 'leadership', 'tax', 'sap'],
  'HR':                     ['recruiting', 'onboarding', 'training', 'compliance', 'communication', 'payroll', 'leadership', 'excel', 'hris', 'ats'],
  'ENGINEERING':            ['autocad', 'solidworks', 'matlab', 'project management', 'leadership', 'six sigma', 'agile', 'simulink', 'lean', 'cad'],
  'DESIGNER':               ['adobe', 'photoshop', 'illustrator', 'figma', 'sketch', 'ui/ux', 'branding', 'typography', 'wireframing', 'prototyping'],
  'ACCOUNTANT':             ['accounting', 'excel', 'payroll', 'tax', 'quickbooks', 'training', 'compliance', 'communication', 'sap', 'budgeting'],
  'TEACHER':                ['communication', 'leadership', 'training', 'curriculum', 'classroom', 'assessment', 'mentoring', 'pedagogy', 'planning', 'esl'],
};

export const COOCCURRENCE = [
  ['communication', 'training', 604],
  ['leadership',    'training', 517],
  ['excel',         'training', 471],
  ['marketing',     'training', 407],
  ['compliance',    'training', 383],
  ['communication', 'leadership', 379],
  ['communication', 'excel', 352],
  ['communication', 'marketing', 311],
  ['leadership',    'marketing', 285],
  ['compliance',    'leadership', 267],
  ['excel',         'leadership', 261],
  ['compliance',    'excel', 248],
  ['compliance',    'communication', 244],
  ['marketing',     'excel', 219],
  ['accounting',    'excel', 204],
  ['leadership',    'project management', 198],
  ['excel',         'tax', 187],
  ['compliance',    'marketing', 178],
  ['training',      'recruiting', 167],
  ['training',      'project management', 161],
  ['payroll',       'excel', 158],
  ['accounting',    'compliance', 154],
  ['communication', 'project management', 149],
  ['accounting',    'training', 142],
  ['python',        'sql', 138],
];

export const ASSOCIATION_RULES = [
  { antecedent: 'kubernetes', consequent: 'docker',          support: 0.041, confidence: 0.91, lift: 5.42 },
  { antecedent: 'pytorch',    consequent: 'python',          support: 0.058, confidence: 0.94, lift: 4.78 },
  { antecedent: 'quickbooks', consequent: 'accounting',      support: 0.066, confidence: 0.89, lift: 4.21 },
  { antecedent: 'autocad',    consequent: 'solidworks',      support: 0.038, confidence: 0.71, lift: 3.96 },
  { antecedent: 'recruiting', consequent: 'onboarding',      support: 0.042, confidence: 0.74, lift: 3.55 },
  { antecedent: 'tableau',    consequent: 'sql',             support: 0.052, confidence: 0.76, lift: 3.41 },
  { antecedent: 'six sigma',  consequent: 'project management', support: 0.044, confidence: 0.82, lift: 3.28 },
  { antecedent: 'figma',      consequent: 'ui/ux',           support: 0.029, confidence: 0.88, lift: 5.91 },
  { antecedent: 'phlebotomy', consequent: 'clinical',        support: 0.018, confidence: 0.95, lift: 6.12 },
  { antecedent: 'sap',        consequent: 'accounting',      support: 0.061, confidence: 0.68, lift: 2.94 },
];

export const CONFUSABLE_PAIRS = [
  { a: 'ARTS',           b: 'TEACHER',         errors: 9 },
  { a: 'APPAREL',        b: 'SALES',           errors: 4 },
  { a: 'ACCOUNTANT',     b: 'CONSULTANT',      errors: 3 },
  { a: 'DIGITAL-MEDIA',  b: 'PUBLIC-RELATIONS',errors: 3 },
  { a: 'CONSTRUCTION',   b: 'ENGINEERING',     errors: 2 },
  { a: 'FITNESS',        b: 'TEACHER',         errors: 2 },
  { a: 'FITNESS',        b: 'SALES',           errors: 2 },
  { a: 'CONSULTANT',     b: 'DIGITAL-MEDIA',   errors: 2 },
  { a: 'ACCOUNTANT',     b: 'FINANCE',         errors: 2 },
  { a: 'ADVOCATE',       b: 'AUTOMOBILE',      errors: 2 },
];

const FIRST_NAMES  = ['Maya','Theo','Priya','Marcus','Lina','Jamal','Yuki','Anya','Otis','Reema','Tobias','Soraya','Devin','Felix','Lara','Imani','Samir','Niamh','Cyrus','Brielle','Quinn','Adira','Roman','Wren'];
const FAMILY_NAMES = ['Chen','Okafor','Beltran','Reyes','Larsen','Hassan','Torres','Walsh','Petrov','Khan','Yamamoto','Adeyemi','Cohen','Schmidt','Mariani','Park','Singh','Holloway','Aliev','Vance','Rosario','Owens','Iqbal','Tanaka'];

const TARGET_ROLES = [
  { code: 'IR-104', label: 'Senior Data Engineer',         category: 'INFORMATION-TECHNOLOGY' },
  { code: 'FN-220', label: 'Financial Analyst II',         category: 'FINANCE' },
  { code: 'HR-318', label: 'Talent Acquisition Lead',      category: 'HR' },
  { code: 'EN-415', label: 'Mechanical Design Engineer',   category: 'ENGINEERING' },
  { code: 'DS-512', label: 'UI Designer, Platform',        category: 'DESIGNER' },
];

const BIAS_TYPES = [
  { type: 'gendered_language', label: 'Gendered phrasing detected', severity: 0.42 },
  { type: 'tenure_bias',       label: 'Reward concentrated on long-tenured candidates', severity: 0.31 },
  { type: 'school_prestige',   label: 'Score correlation with elite-school keywords',   severity: 0.27 },
  { type: 'gap_penalty',       label: 'Career-gap candidates under-scored',             severity: 0.55 },
  { type: 'name_correlation',  label: 'Name-token signal exceeds 1% feature weight',    severity: 0.18 },
];

function rnd(seed) {
  // deterministic LCG so candidates are stable across reloads
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 0xffffffff; };
}

function pickSkills(category, n, r) {
  const top = TOP_SKILLS_PER_CATEGORY[category] || TOP_SKILLS_PER_CATEGORY['INFORMATION-TECHNOLOGY'];
  const pool = [...top];
  const out = [];
  for (let i = 0; i < n && pool.length; i++) {
    const idx = Math.floor(r() * pool.length);
    out.push(pool.splice(idx, 1)[0]);
  }
  return out;
}

export function buildCandidates(role) {
  const r = rnd(role.code.charCodeAt(0) * 7919 + role.code.length * 31);
  const candidates = [];
  const total = 28;
  const requiredSkills = (TOP_SKILLS_PER_CATEGORY[role.category] || []).slice(0, 8);

  for (let i = 0; i < total; i++) {
    const fn = FIRST_NAMES[Math.floor(r() * FIRST_NAMES.length)];
    const ln = FAMILY_NAMES[Math.floor(r() * FAMILY_NAMES.length)];
    const inRole = r() > 0.3;
    const cat = inRole ? role.category : Object.keys(TOP_SKILLS_PER_CATEGORY)[Math.floor(r() * 8)];
    const skillCount = 6 + Math.floor(r() * 6);
    const skills = pickSkills(cat, skillCount, r);

    // match score: fraction of required skills owned, jittered
    const owned = skills.filter(s => requiredSkills.includes(s)).length;
    let score = owned / requiredSkills.length;
    score = Math.max(0.18, Math.min(0.98, score + (r() - 0.5) * 0.18));

    const agentScores = {
      parser:    Math.round((0.92 + r() * 0.07) * 100) / 100,
      extractor: Math.round((0.62 + r() * 0.32) * 100) / 100,
      screener:  Math.round(score * 100) / 100,
      miner:     Math.round((0.55 + r() * 0.32) * 100) / 100,
    };

    const flags = [];
    if (r() > 0.78) flags.push(BIAS_TYPES[Math.floor(r() * BIAS_TYPES.length)]);
    if (r() > 0.92) flags.push(BIAS_TYPES[Math.floor(r() * BIAS_TYPES.length)]);

    candidates.push({
      id: `R-${(2483 - i * 13).toString().padStart(5, '0')}`,
      name: `${fn} ${ln}`,
      role: role.label,
      roleCode: role.code,
      predictedCategory: cat,
      requiredSkills,
      skills,
      score: Math.round(score * 100) / 100,
      agentScores,
      flags,
      submittedAt: new Date(Date.now() - i * 4 * 3_600_000).toISOString(),
      pipelineRunMs: 1100 + Math.floor(r() * 4200),
    });
  }
  candidates.sort((a, b) => b.score - a.score);
  return candidates;
}

export const ROLES = TARGET_ROLES;
