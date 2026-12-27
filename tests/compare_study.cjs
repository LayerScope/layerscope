'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const { engine: CompareEngine } = require(path.join(__dirname, '..', 'dist', 'compare.js'));
const Charts = require(path.join(__dirname, '..', 'dist', 'charts.js'));

const raw = JSON.parse(
  fs.readFileSync(path.join(__dirname, '..', 'dist', 'examples', 'digits-study.json'), 'utf8')
);
const study = CompareEngine.validateStudy(raw);

assert.equal(study.samples.length, 360);
assert.equal(study.sites.length, 7);
assert.deepEqual(study.conditions, ['pgd', 'random']);
assert.equal(study.samples[0].id, 203);
assert.equal(study.model.builtin_digits, true);

// 1. Full 360-sample paired cohort statistics must match the handoff reference table
const allSamples = CompareEngine.filterSamples(study, { condA: 'pgd', stratum: 'all', classFilter: 'all' });
assert.equal(allSamples.length, 360);
const stats = CompareEngine.computeCohortStats(study, allSamples, { metric: 'linf', condA: 'pgd', condB: 'random' });

const expected = [
  ['input', 0.125, 0.125, 0],
  ['conv1', 0.544, 0.531, 218],
  ['conv2', 0.930, 0.817, 287],
  ['maxpool', 0.901, 0.730, 299],
  ['conv3', 1.538, 1.114, 325],
  ['dense', 3.729, 1.811, 359],
  ['logits', 8.130, 3.058, 360],
];
for (let i = 0; i < expected.length; i++) {
  const [siteId, medA, medB, gt] = expected[i];
  const row = stats.paired[i];
  assert.equal(row.site_id, siteId);
  assert.equal(Number(row.median_a.toFixed(3)), medA);
  assert.equal(Number(row.median_b.toFixed(3)), medB);
  assert.equal(row.n_a_greater_b, gt);
}
assert.equal(Number(stats.paired[6].diff_median.toFixed(3)), 5.081);

// Separate denominators for flips vs clean-correct errors
assert.equal(stats.outcomes[0].n_pairs, 360);
assert.equal(stats.outcomes[0].n_flips, 239);
assert.equal(stats.outcomes[0].n_clean_correct, 354);
assert.equal(stats.outcomes[0].n_errors_among_clean_correct, 238);
assert.equal(stats.outcomes[0].n_stayed_correct_among_clean_correct, 116);
assert.equal(stats.outcomes[1].n_errors_among_clean_correct, 3);

// 2. Outcome stratum filter: clean-correct & stayed correct (116 images)
const stayed = CompareEngine.filterSamples(study, {
  condA: 'pgd',
  stratum: 'clean_correct_stayed_correct',
  classFilter: 'all',
});
assert.equal(stayed.length, 116);
const stayedStats = CompareEngine.computeCohortStats(study, stayed, { metric: 'linf', condA: 'pgd', condB: 'random' });
assert.equal(stayedStats.paired[6].n_pairs, 116);
assert.equal(stayedStats.paired[6].n_a_greater_b, 116);
assert.equal(Number(stayedStats.paired[6].diff_median.toFixed(3)), 4.742);

// 3. Class filter + ranking
const class9 = CompareEngine.filterSamples(study, { condA: 'pgd', stratum: 'all', classFilter: '9' });
assert(class9.length > 0 && class9.every((s) => s.truth === 9));
const rankedDesc = CompareEngine.rankSamples(study, stayed, {
  metric: 'linf',
  condA: 'pgd',
  condB: 'random',
  siteIdx: 6,
  sortBy: 'diff_desc',
});
assert(rankedDesc[0].diff >= rankedDesc[rankedDesc.length - 1].diff);

// 4. Shared charts render cleanly from CompareEngine output
const layersSvg = Charts.renderLayerPlot({
  metric: 'linf',
  sites: study.sites,
  series: stats.series,
  paired_counts: stats.paired.map((p) => `${p.n_a_greater_b}/${p.n_pairs}`),
});
assert(layersSvg.startsWith('<svg ') && layersSvg.includes('360/360'));
const diffSvg = Charts.renderPairedDiffPlot({
  metric: 'linf',
  condition_a: 'pgd',
  condition_b: 'random',
  points: stats.paired,
});
assert(diffSvg.startsWith('<svg ') && diffSvg.includes('218/360'));

// 5. Study validation rejects non-study single-pair JSON cleanly
assert.throws(
  () => CompareEngine.validateStudy({ version: 1, model: 'X', method: 'Y', layers: [] }),
  /version 1 LayerScope study/
);

console.log('CompareEngine checks passed:', {
  samples: study.samples.length,
  stayedCorrect: stayed.length,
  logitsMedianDiff: Number(stats.paired[6].diff_median.toFixed(3)),
});
