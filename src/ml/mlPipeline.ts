import * as tf from '@tensorflow/tfjs';
import { isEligibleHorizon } from '../data/csvLoader';
import type {
  EmployeeRecord,
  FeatureDriver,
  ForecastSummary,
  HorizonMetrics,
  HypotheticalProfile,
  MLBundle,
  ParsedDataset,
  PreprocessorState,
  ProfileContribution,
  SimulationResult,
  TrainedHorizonModel,
  WhatIfScenario,
  WorkforcePrediction,
} from '../types/workforce';

const NUMERIC_FEATURES: Array<{ key: keyof EmployeeRecord; label: string }> = [
  { key: 'Tenure_Months', label: 'Tenure (Months)' },
  { key: 'Annual_Salary_CAD', label: 'Annual Salary (CAD)' },
  { key: 'Overtime_Hours_Last_30_Days', label: 'Monthly Overtime (Hrs)' },
  { key: 'Workload_Score', label: 'Workload Score' },
  { key: 'Job_Satisfaction_Score', label: 'Job Satisfaction' },
  { key: 'Work_Life_Balance_Score', label: 'Work-Life Balance' },
  { key: 'Manager_Support_Score', label: 'Manager Support' },
  { key: 'Engagement_Score', label: 'Engagement Score' },
  { key: 'Performance_Rating', label: 'Performance Rating' },
  { key: 'Training_Hours_Last_90_Days', label: 'Training Hours (90d)' },
  { key: 'Absence_Days_Last_90_Days', label: 'Absence Days (90d)' },
  { key: 'Months_Since_Last_Promotion', label: 'Months Since Promotion' },
];

const CATEGORICAL_FEATURES: Array<{ key: keyof EmployeeRecord; label: string }> = [
  { key: 'Department', label: 'Department' },
  { key: 'Job_Role', label: 'Job Role' },
  { key: 'Work_Location', label: 'Work Location' },
  { key: 'Work_Arrangement', label: 'Work Arrangement' },
  { key: 'Shift_Pattern', label: 'Shift Pattern' },
  { key: 'Employment_Type', label: 'Employment Type' },
];

function computeMedian(nums: number[]): number {
  if (nums.length === 0) return 0;
  const sorted = [...nums].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 !== 0
    ? sorted[mid]
    : (sorted[mid - 1] + sorted[mid]) / 2;
}

function computeMode(vals: string[]): string {
  const counts = new Map<string, number>();
  for (const v of vals) {
    if (!v) continue;
    counts.set(v, (counts.get(v) ?? 0) + 1);
  }
  let best = '';
  let bestCount = -1;
  for (const [k, c] of counts.entries()) {
    if (c > bestCount) {
      best = k;
      bestCount = c;
    }
  }
  return best;
}

function fitPreprocessor(trainRows: EmployeeRecord[]): PreprocessorState {
  const numericMedians: Record<string, number> = {};
  const numericMeans: Record<string, number> = {};
  const numericStds: Record<string, number> = {};
  const categoricalModes: Record<string, string> = {};
  const categoricalVocab: Record<string, string[]> = {};
  const featureNames: string[] = [];
  const featureLabels: string[] = [];

  for (const nf of NUMERIC_FEATURES) {
    const key = String(nf.key);
    const valid = trainRows
      .map((r) => r[nf.key])
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    const med = computeMedian(valid);
    numericMedians[key] = med;

    const imputed = trainRows.map((r) => {
      const val = r[nf.key];
      return typeof val === 'number' && Number.isFinite(val) ? val : med;
    });
    const m = imputed.reduce((a, b) => a + b, 0) / Math.max(1, imputed.length);
    const variance =
      imputed.reduce((acc, v) => acc + (v - m) ** 2, 0) / Math.max(1, imputed.length);
    const sd = Math.sqrt(variance);
    numericMeans[key] = m;
    numericStds[key] = sd > 1e-8 ? sd : 1;

    featureNames.push(key);
    featureLabels.push(nf.label);
  }

  for (const cf of CATEGORICAL_FEATURES) {
    const key = String(cf.key);
    const rawVals = trainRows.map((r) => String(r[cf.key] ?? '').trim());
    const mode = computeMode(rawVals);
    categoricalModes[key] = mode;

    const vocab = Array.from(new Set(rawVals.filter((v) => v.length > 0))).sort((a, b) =>
      a.localeCompare(b),
    );
    // Exclude single-value constant categorical fields (e.g. Employment_Type when all are Permanent)
    if (vocab.length > 1) {
      categoricalVocab[key] = vocab;
      for (const cat of vocab) {
        featureNames.push(`${key}=${cat}`);
        featureLabels.push(`${cf.label}: ${cat}`);
      }
    } else {
      categoricalVocab[key] = [];
    }
  }

  return {
    numericFeatures: NUMERIC_FEATURES.map((f) => String(f.key)),
    categoricalFeatures: CATEGORICAL_FEATURES.map((f) => String(f.key)),
    numericMedians,
    numericMeans,
    numericStds,
    categoricalModes,
    categoricalVocab,
    featureNames,
    featureLabels,
  };
}

function transformRecord(
  record: EmployeeRecord | HypotheticalProfile,
  prep: PreprocessorState,
): number[] {
  const vec: number[] = [];

  for (const nf of NUMERIC_FEATURES) {
    const key = String(nf.key);
    const raw = (record as unknown as Record<string, unknown>)[key];
    const val =
      typeof raw === 'number' && Number.isFinite(raw) ? raw : prep.numericMedians[key];
    vec.push((val - prep.numericMeans[key]) / prep.numericStds[key]);
  }

  for (const cf of CATEGORICAL_FEATURES) {
    const key = String(cf.key);
    const vocab = prep.categoricalVocab[key] ?? [];
    if (vocab.length <= 1) continue;
    const raw = String((record as unknown as Record<string, unknown>)[key] ?? '').trim();
    const val = raw.length > 0 ? raw : prep.categoricalModes[key];
    for (const cat of vocab) {
      vec.push(val === cat ? 1 : 0);
    }
  }

  return vec;
}

function sigmoid(z: number): number {
  if (z >= 35) return 1 - 1e-15;
  if (z <= -35) return 1e-15;
  return 1 / (1 + Math.exp(-z));
}

export function predictProbabilityFromVec(
  vec: number[],
  model: TrainedHorizonModel,
): number {
  let z = model.bias;
  for (let i = 0; i < vec.length; i++) {
    z += vec[i] * model.weights[i];
  }
  return sigmoid(z);
}

function computeRocAuc(yTrue: number[], yProb: number[]): number {
  const positives = yTrue.filter((y) => y === 1).length;
  const negatives = yTrue.length - positives;
  if (positives === 0 || negatives === 0) return 0.5;

  const pairs = yProb
    .map((p, i) => ({ p, y: yTrue[i] }))
    .sort((a, b) => b.p - a.p);

  let tp = 0;
  let fp = 0;
  let prevTp = 0;
  let prevFp = 0;
  let auc = 0;

  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i].y === 1) tp++;
    else fp++;

    const isLast = i === pairs.length - 1 || pairs[i + 1].p !== pairs[i].p;
    if (isLast) {
      auc += ((fp - prevFp) * (tp + prevTp)) / 2;
      prevTp = tp;
      prevFp = fp;
    }
  }

  return auc / (positives * negatives);
}

function evaluateBinaryClassifier(
  yTrue: number[],
  yProb: number[],
  threshold = 0.5,
): { accuracy: number; precision: number; recall: number; f1: number; rocAuc: number } {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;

  for (let i = 0; i < yTrue.length; i++) {
    const pred = yProb[i] >= threshold ? 1 : 0;
    const actual = yTrue[i];
    if (pred === 1 && actual === 1) tp++;
    else if (pred === 1 && actual === 0) fp++;
    else if (pred === 0 && actual === 0) tn++;
    else fn++;
  }

  const total = Math.max(1, yTrue.length);
  const accuracy = (tp + tn) / total;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const rocAuc = computeRocAuc(yTrue, yProb);

  return { accuracy, precision, recall, f1, rocAuc };
}

async function trainLogisticRegressionTFJS(
  trainX: number[][],
  trainY: number[],
): Promise<{ weights: number[]; bias: number }> {
  const numFeatures = trainX[0]?.length ?? 0;
  const posRate = Math.min(
    0.95,
    Math.max(0.05, trainY.reduce((a, b) => a + b, 0) / Math.max(1, trainY.length)),
  );
  const initBias = Math.log(posRate / (1 - posRate));

  const model = tf.sequential();
  model.add(
    tf.layers.dense({
      inputShape: [numFeatures],
      units: 1,
      activation: 'sigmoid',
      kernelRegularizer: tf.regularizers.l2({ l2: 0.008 }),
      kernelInitializer: tf.initializers.zeros(),
      biasInitializer: tf.initializers.constant({ value: initBias }),
    }),
  );

  model.compile({
    optimizer: tf.train.adam(0.04),
    loss: 'binaryCrossentropy',
  });

  const xTensor = tf.tensor2d(trainX);
  const yTensor = tf.tensor2d(trainY, [trainY.length, 1]);

  try {
    await model.fit(xTensor, yTensor, {
      epochs: 140,
      batchSize: Math.min(128, Math.max(16, trainX.length)),
      shuffle: true,
      verbose: 0,
    });

    const layer = model.layers[0];
    const [kernelTensor, biasTensor] = layer.getWeights();
    const weights = Array.from(kernelTensor.dataSync());
    const bias = biasTensor.dataSync()[0] ?? 0;
    return { weights, bias };
  } finally {
    xTensor.dispose();
    yTensor.dispose();
    model.dispose();
  }
}

async function trainHorizon(
  historical: EmployeeRecord[],
  horizonDays: 30 | 60 | 90,
  sharedPrep: PreprocessorState | null,
): Promise<{
  model: TrainedHorizonModel | null;
  metrics: HorizonMetrics;
  prep: PreprocessorState | null;
}> {
  const eligible: Array<{ record: EmployeeRecord; outcome: 0 | 1 }> = [];
  for (const r of historical) {
    const check = isEligibleHorizon(r, horizonDays);
    if (check.eligible && check.outcome !== null) {
      eligible.push({ record: r, outcome: check.outcome });
    }
  }

  eligible.sort((a, b) => {
    const dateCmp = a.record.Snapshot_Date.localeCompare(b.record.Snapshot_Date);
    if (dateCmp !== 0) return dateCmp;
    return a.record.Employee_ID.localeCompare(b.record.Employee_ID);
  });

  const positiveTotal = eligible.filter((e) => e.outcome === 1).length;
  const baseRate = eligible.length > 0 ? positiveTotal / eligible.length : 0;

  if (eligible.length < 40 || positiveTotal < 5 || positiveTotal === eligible.length) {
    return {
      model: null,
      prep: sharedPrep,
      metrics: {
        horizonDays,
        supported: false,
        unsupportedReason:
          eligible.length < 40
            ? `Insufficient eligible historical follow-up records (${eligible.length}) for a ${horizonDays}-day model.`
            : `Insufficient class diversity (${positiveTotal} positive exits) for a reliable ${horizonDays}-day model.`,
        eligibleTotal: eligible.length,
        positiveTotal,
        baseRate,
        trainCount: 0,
        testCount: 0,
        trainDateRange: 'N/A',
        testDateRange: 'N/A',
        accuracy: 0,
        precision: 0,
        recall: 0,
        f1: 0,
        rocAuc: 0,
      },
    };
  }

  const splitIdx = Math.floor(eligible.length * 0.8);
  const trainSlice = eligible.slice(0, splitIdx);
  const testSlice = eligible.slice(splitIdx);

  const trainPos = trainSlice.filter((e) => e.outcome === 1).length;
  const testPos = testSlice.filter((e) => e.outcome === 1).length;
  if (trainPos < 3 || testPos < 1) {
    return {
      model: null,
      prep: sharedPrep,
      metrics: {
        horizonDays,
        supported: false,
        unsupportedReason: `Chronological split produced too few positive exits in train (${trainPos}) or test (${testPos}) for ${horizonDays}-day modeling.`,
        eligibleTotal: eligible.length,
        positiveTotal,
        baseRate,
        trainCount: trainSlice.length,
        testCount: testSlice.length,
        trainDateRange: `${trainSlice[0].record.Snapshot_Date} to ${trainSlice[trainSlice.length - 1].record.Snapshot_Date}`,
        testDateRange: `${testSlice[0].record.Snapshot_Date} to ${testSlice[testSlice.length - 1].record.Snapshot_Date}`,
        accuracy: 0,
        precision: 0,
        recall: 0,
        f1: 0,
        rocAuc: 0,
      },
    };
  }

  // Fit preprocessing strictly on training split only
  const prep = sharedPrep ?? fitPreprocessor(trainSlice.map((e) => e.record));

  const trainX = trainSlice.map((e) => transformRecord(e.record, prep));
  const trainY = trainSlice.map((e) => e.outcome);
  const testX = testSlice.map((e) => transformRecord(e.record, prep));
  const testY = testSlice.map((e) => e.outcome);

  const { weights, bias } = await trainLogisticRegressionTFJS(trainX, trainY);

  const trainedModel: TrainedHorizonModel = {
    horizonDays,
    weights,
    bias,
    featureNames: prep.featureNames,
    featureLabels: prep.featureLabels,
    metrics: {
      horizonDays,
      supported: true,
      eligibleTotal: eligible.length,
      positiveTotal,
      baseRate,
      trainCount: trainSlice.length,
      testCount: testSlice.length,
      trainDateRange: `${trainSlice[0].record.Snapshot_Date} to ${trainSlice[trainSlice.length - 1].record.Snapshot_Date}`,
      testDateRange: `${testSlice[0].record.Snapshot_Date} to ${testSlice[testSlice.length - 1].record.Snapshot_Date}`,
      accuracy: 0,
      precision: 0,
      recall: 0,
      f1: 0,
      rocAuc: 0,
    },
  };

  const testProbs = testX.map((x) => predictProbabilityFromVec(x, trainedModel));
  const evalResult = evaluateBinaryClassifier(testY, testProbs, 0.5);
  trainedModel.metrics = {
    ...trainedModel.metrics,
    ...evalResult,
  };

  return {
    model: trainedModel,
    metrics: trainedModel.metrics,
    prep,
  };
}

function buildRepresentativeProfile(
  current: EmployeeRecord[],
  prep: PreprocessorState,
): HypotheticalProfile {
  const modeOf = (key: keyof EmployeeRecord, fallback: string) => {
    const counts = new Map<string, number>();
    for (const r of current) {
      const v = String(r[key] ?? '').trim();
      if (!v) continue;
      counts.set(v, (counts.get(v) ?? 0) + 1);
    }
    let best = fallback;
    let bestC = -1;
    for (const [k, c] of counts.entries()) {
      if (c > bestC) {
        best = k;
        bestC = c;
      }
    }
    return best;
  };

  const medianOf = (key: keyof EmployeeRecord) => {
    const vals = current
      .map((r) => r[key])
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    if (vals.length > 0) return Math.round(computeMedian(vals));
    return Math.round(prep.numericMedians[String(key)] ?? 0);
  };

  return {
    Department: modeOf('Department', 'Engineering'),
    Job_Role: modeOf('Job_Role', 'Project Engineer'),
    Work_Location: modeOf('Work_Location', 'Calgary'),
    Work_Arrangement: modeOf('Work_Arrangement', 'Office'),
    Shift_Pattern: modeOf('Shift_Pattern', 'Day'),
    Employment_Type: modeOf('Employment_Type', 'Permanent'),
    Tenure_Months: medianOf('Tenure_Months'),
    Annual_Salary_CAD: medianOf('Annual_Salary_CAD'),
    Overtime_Hours_Last_30_Days: medianOf('Overtime_Hours_Last_30_Days'),
    Workload_Score: medianOf('Workload_Score'),
    Job_Satisfaction_Score: medianOf('Job_Satisfaction_Score'),
    Work_Life_Balance_Score: medianOf('Work_Life_Balance_Score'),
    Manager_Support_Score: medianOf('Manager_Support_Score'),
    Engagement_Score: medianOf('Engagement_Score'),
    Performance_Rating: medianOf('Performance_Rating'),
    Training_Hours_Last_90_Days: medianOf('Training_Hours_Last_90_Days'),
    Absence_Days_Last_90_Days: medianOf('Absence_Days_Last_90_Days'),
    Months_Since_Last_Promotion: medianOf('Months_Since_Last_Promotion'),
  };
}

export async function trainWorkforceModels(dataset: ParsedDataset): Promise<MLBundle> {
  await tf.ready();

  // Train 90-day primary model first and establish training preprocessor
  const res90 = await trainHorizon(dataset.historical, 90, null);
  if (!res90.model || !res90.prep) {
    throw new Error(
      res90.metrics.unsupportedReason ??
        'Unable to train 90-day attrition model on historical records.',
    );
  }

  const prep = res90.prep;
  const model90 = res90.model;

  // Train separate 60-day and 30-day models using the exact training preprocessor
  const res60 = await trainHorizon(dataset.historical, 60, prep);
  const res30 = await trainHorizon(dataset.historical, 30, prep);

  const topDrivers90: FeatureDriver[] = model90.featureNames
    .map((key, idx) => ({
      featureKey: key,
      label: model90.featureLabels[idx],
      weight: model90.weights[idx],
      direction: (model90.weights[idx] >= 0 ? 'increases_risk' : 'reduces_risk') as
        | 'increases_risk'
        | 'reduces_risk',
    }))
    .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));

  const currentPredictions: WorkforcePrediction[] = dataset.current.map((emp) => {
    const vec = transformRecord(emp, prep);
    const prob90 = predictProbabilityFromVec(vec, model90);
    const prob60 = res60.model ? predictProbabilityFromVec(vec, res60.model) : null;
    const prob30 = res30.model ? predictProbabilityFromVec(vec, res30.model) : null;
    const cost =
      emp.Estimated_Replacement_Cost_CAD ??
      (emp.Annual_Salary_CAD ? emp.Annual_Salary_CAD * 0.45 : 50000);
    return {
      employee: emp,
      prob90,
      prob60,
      prob30,
      replacementCostCAD: cost,
    };
  });

  const warnings: string[] = [];
  if (!res60.metrics.supported && res60.metrics.unsupportedReason) {
    warnings.push(res60.metrics.unsupportedReason);
  }
  if (!res30.metrics.supported && res30.metrics.unsupportedReason) {
    warnings.push(res30.metrics.unsupportedReason);
  }

  return {
    trainedAt: new Date().toISOString(),
    preprocessor: prep,
    model90,
    model60: res60.model,
    model30: res30.model,
    metrics60: res60.metrics,
    metrics30: res30.metrics,
    topDrivers90,
    currentPredictions,
    representativeProfile: buildRepresentativeProfile(dataset.current, prep),
    warnings,
  };
}

export function summarizeForecasts(
  predictions: WorkforcePrediction[],
  horizonDays: 30 | 60 | 90,
  supported: boolean,
  unsupportedReason?: string,
): ForecastSummary {
  if (!supported || predictions.length === 0) {
    return {
      horizonDays,
      supported,
      unsupportedReason,
      expectedDepartures: 0,
      ciLow: 0,
      ciHigh: 0,
      expectedCostCAD: 0,
      costCiLow: 0,
      costCiHigh: 0,
      workforceRate: 0,
    };
  }

  let expectedDepartures = 0;
  let depVariance = 0;
  let expectedCostCAD = 0;
  let costVariance = 0;

  for (const item of predictions) {
    const p =
      horizonDays === 90
        ? item.prob90
        : horizonDays === 60
          ? item.prob60
          : item.prob30;
    if (p === null) continue;
    expectedDepartures += p;
    depVariance += p * (1 - p);
    expectedCostCAD += p * item.replacementCostCAD;
    costVariance += p * (1 - p) * item.replacementCostCAD ** 2;
  }

  const depSd = Math.sqrt(depVariance);
  const costSd = Math.sqrt(costVariance);

  return {
    horizonDays,
    supported: true,
    expectedDepartures,
    ciLow: Math.max(0, expectedDepartures - 1.96 * depSd),
    ciHigh: Math.min(predictions.length, expectedDepartures + 1.96 * depSd),
    expectedCostCAD,
    costCiLow: Math.max(0, expectedCostCAD - 1.96 * costSd),
    costCiHigh: expectedCostCAD + 1.96 * costSd,
    workforceRate: expectedDepartures / predictions.length,
  };
}

export function simulateWhatIf(
  current: EmployeeRecord[],
  bundle: MLBundle,
  scenario: WhatIfScenario,
): WorkforcePrediction[] {
  return current.map((emp) => {
    const baseSalary =
      emp.Annual_Salary_CAD ?? bundle.preprocessor.numericMedians.Annual_Salary_CAD;
    const baseOvertime =
      emp.Overtime_Hours_Last_30_Days ??
      bundle.preprocessor.numericMedians.Overtime_Hours_Last_30_Days;
    const baseSat =
      emp.Job_Satisfaction_Score ??
      bundle.preprocessor.numericMedians.Job_Satisfaction_Score;
    const baseWork =
      emp.Workload_Score ?? bundle.preprocessor.numericMedians.Workload_Score;
    const baseMgr =
      emp.Manager_Support_Score ??
      bundle.preprocessor.numericMedians.Manager_Support_Score;

    const adjSalary = baseSalary * (1 + scenario.salaryIncreasePct / 100);
    const adjOvertime = Math.max(0, baseOvertime * (1 - scenario.overtimeReductionPct / 100));
    const adjSat = Math.min(5, Math.max(1, baseSat + scenario.satisfactionDelta));
    const adjWork = Math.min(5, Math.max(1, baseWork - scenario.workloadReduction));
    const adjMgr = Math.min(5, Math.max(1, baseMgr + scenario.managerSupportDelta));

    const modified: EmployeeRecord = {
      ...emp,
      Annual_Salary_CAD: adjSalary,
      Overtime_Hours_Last_30_Days: adjOvertime,
      Job_Satisfaction_Score: adjSat,
      Workload_Score: adjWork,
      Manager_Support_Score: adjMgr,
    };

    const vec = transformRecord(modified, bundle.preprocessor);
    const prob90 = predictProbabilityFromVec(vec, bundle.model90);
    const prob60 = bundle.model60 ? predictProbabilityFromVec(vec, bundle.model60) : null;
    const prob30 = bundle.model30 ? predictProbabilityFromVec(vec, bundle.model30) : null;
    const cost =
      emp.Estimated_Replacement_Cost_CAD ??
      (emp.Annual_Salary_CAD ? emp.Annual_Salary_CAD * 0.45 : 50000);

    return {
      employee: modified,
      prob90,
      prob60,
      prob30,
      replacementCostCAD: cost,
    };
  });
}

export function compute3DSurfaceGrid(
  baseProfile: HypotheticalProfile,
  bundle: MLBundle,
  overtimeGrid: number[],
  satisfactionGrid: number[],
): number[][] {
  // Z[yIdx][xIdx] for Plotly surface
  return satisfactionGrid.map((sat) =>
    overtimeGrid.map((ot) => {
      const profile: HypotheticalProfile = {
        ...baseProfile,
        Overtime_Hours_Last_30_Days: ot,
        Job_Satisfaction_Score: sat,
      };
      const vec = transformRecord(profile, bundle.preprocessor);
      return Number((predictProbabilityFromVec(vec, bundle.model90) * 100).toFixed(2));
    }),
  );
}

export function simulateSingleProfile(
  profile: HypotheticalProfile,
  bundle: MLBundle,
): SimulationResult {
  const vec = transformRecord(profile, bundle.preprocessor);
  const prob90 = predictProbabilityFromVec(vec, bundle.model90);
  const prob60 = bundle.model60 ? predictProbabilityFromVec(vec, bundle.model60) : null;
  const prob30 = bundle.model30 ? predictProbabilityFromVec(vec, bundle.model30) : null;

  const riskBand: SimulationResult['riskBand'] =
    prob90 >= 0.6
      ? 'High'
      : prob90 >= 0.4
        ? 'Elevated'
        : prob90 >= 0.22
          ? 'Moderate'
          : 'Low';

  let windowBreakdown: SimulationResult['windowBreakdown'] = [];
  let mostLikelyWindowLabel: string | null = null;
  let consistencyNote: string | null = null;

  if (prob30 !== null && prob60 !== null) {
    // Reconcile independent cumulative models via isotonic monotone projection if minor inversion occurs
    const rawOrdered = prob30 <= prob60 && prob60 <= prob90;
    const c90 = prob90;
    const c60 = Math.min(prob60, c90);
    const c30 = Math.min(prob30, c60);

    if (!rawOrdered) {
      consistencyNote =
        'Separate 30/60/90-day logistic models were reconciled monotonically to derive non-negative cumulative interval differences.';
    }

    const p0_30 = c30;
    const p31_60 = Math.max(0, c60 - c30);
    const p61_90 = Math.max(0, c90 - c60);
    const pBeyond90 = Math.max(0, 1 - c90);

    const exitWindows = [
      { label: '0–30 Days', probability: p0_30 },
      { label: '31–60 Days', probability: p31_60 },
      { label: '61–90 Days', probability: p61_90 },
    ];
    const maxExit = exitWindows.reduce((best, cur) =>
      cur.probability > best.probability ? cur : best,
    );

    // Only highlight a modal resignation window if 90-day attrition risk is notable (>= 25%) and interval > 4%
    const showModal = prob90 >= 0.25 && maxExit.probability >= 0.04;
    if (showModal) {
      mostLikelyWindowLabel = maxExit.label;
    }

    windowBreakdown = [
      {
        label: '0–30 Days',
        probability: p0_30,
        isModalWindow: showModal && maxExit.label === '0–30 Days',
      },
      {
        label: '31–60 Days',
        probability: p31_60,
        isModalWindow: showModal && maxExit.label === '31–60 Days',
      },
      {
        label: '61–90 Days',
        probability: p61_90,
        isModalWindow: showModal && maxExit.label === '61–90 Days',
      },
      {
        label: 'Retained (>90 Days)',
        probability: pBeyond90,
        isModalWindow: false,
      },
    ];
  } else {
    windowBreakdown = [
      { label: '0–90 Days (Resignation Risk)', probability: prob90, isModalWindow: prob90 >= 0.35 },
      { label: 'Retained (>90 Days)', probability: 1 - prob90, isModalWindow: false },
    ];
  }

  // Local log-odds contribution (w_j * x_scaled_j)
  const contributions: ProfileContribution[] = bundle.model90.featureNames
    .map((key, idx) => {
      const contrib = bundle.model90.weights[idx] * vec[idx];
      return {
        featureKey: key,
        label: bundle.model90.featureLabels[idx],
        contribution: contrib,
        direction: (contrib >= 0 ? 'risk' : 'retention') as 'risk' | 'retention',
      };
    })
    .filter((c) => Math.abs(c.contribution) > 0.02)
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
    .slice(0, 8);

  const interventions: SimulationResult['interventions'] = [];
  if (profile.Overtime_Hours_Last_30_Days >= 18) {
    interventions.push({
      title: 'Overtime Load Balancing & Shift Relief',
      rationale: `Monthly overtime is ${profile.Overtime_Hours_Last_30_Days} hrs. Redistributing peak workload or adding rotational relief reduces fatigue-associated attrition pressure.`,
    });
  }
  if (profile.Job_Satisfaction_Score <= 2.5 || profile.Engagement_Score < 55) {
    interventions.push({
      title: 'Stay Interview & Role Alignment Review',
      rationale: `Job satisfaction (${profile.Job_Satisfaction_Score}/5) and engagement (${profile.Engagement_Score}/100) sit below healthy benchmarks. Conduct a supportive stay conversation to address day-to-day friction.`,
    });
  }
  if (profile.Manager_Support_Score <= 3) {
    interventions.push({
      title: 'Structured Manager Coaching & Check-Ins',
      rationale: `Manager support is rated ${profile.Manager_Support_Score}/5. Establishing bi-weekly developmental 1:1s strengthens team psychological safety and clarity.`,
    });
  }
  if (profile.Workload_Score >= 4) {
    interventions.push({
      title: 'Workload Reprioritization',
      rationale: `Workload pressure (${profile.Workload_Score}/5) is elevated. Defer non-critical deliverables or reassign secondary administrative duties.`,
    });
  }
  if (profile.Months_Since_Last_Promotion >= 36) {
    interventions.push({
      title: 'Career Progression & Compensation Benchmark',
      rationale: `${profile.Months_Since_Last_Promotion} months since last promotion. Review progression pathways, skill certifications, or market compensation alignment.`,
    });
  }
  if (profile.Work_Life_Balance_Score <= 2.5) {
    interventions.push({
      title: 'Schedule Flexibility & Recovery Time',
      rationale: `Work-life balance is rated ${profile.Work_Life_Balance_Score}/5. Evaluate predictable shift handoffs or hybrid office flexibility where operationally feasible.`,
    });
  }
  if (interventions.length === 0) {
    interventions.push({
      title: 'Maintain Supportive Retention Cadence',
      rationale:
        'Current workplace indicators are favorable. Continue periodic recognition, training investment, and workload monitoring.',
    });
  }

  return {
    prob90,
    prob60,
    prob30,
    retention90: 1 - prob90,
    retention60: prob60 !== null ? 1 - prob60 : null,
    retention30: prob30 !== null ? 1 - prob30 : null,
    riskBand,
    windowBreakdown,
    mostLikelyWindowLabel,
    consistencyNote,
    topFactors: contributions,
    interventions: interventions.slice(0, 4),
  };
}
